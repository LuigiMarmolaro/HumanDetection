package com.example.lighthouse

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp

/**
 * Learned gait classifier (Option B). Tiny temporal CNN over a window of
 * body-normalised COCO-17 keypoints.
 *
 * The feature vector is computed *identically* to the training pipeline
 * (walk_model/train.py) so train == serve:
 *
 *     nx = (kp.x - box.cx) / box.h
 *     ny = (kp.y - box.cy) / box.h
 *     c  = kp.visibility
 *
 * 17 keypoints × (nx,ny,c) = 51 features/frame, COCO order, interleaved per
 * keypoint. Body-relative normalisation cancels camera translation by
 * construction; the net learns the limb-swing phase — the frontal-walking cue
 * the geometric Option-A guardrail is weak at.
 *
 * Output is a *probability* of walking, EMA-smoothed per track. It is never
 * authoritative on its own — the fusion (see MainActivity) only lets B confirm
 * A, never override it toward the dangerous "walking" verdict.
 */
class WalkNet(context: Context, private val assetName: String) {

    companion object {
        private const val W     = 20      // must match train.py W
        private const val FAST_W = 8
        private const val KP    = 17
        private const val FEAT  = KP * 3  // 51
        private const val EMA   = 0.4f
        const val GAIT_MOTION_THRESH = 0.11f
        const val FAST_GAIT_MOTION_THRESH = 0.13f
        private const val MIN_LOWER_BODY_CONF = 0.35f
    }

    val model: String get() = assetName

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    private class Buf {
        val frames = ArrayDeque<FloatArray>(W)
        var ema = 0f          // starts at "standing" — the safe default
        var seeded = false
        var gaitMotion = 0f
        var lowerBodyConf = 0f
        var fastGaitMotion = 0f
        var fastLowerBodyConf = 0f
    }

    private val bufs = mutableMapOf<Int, Buf>()

    init {
        val bytes = context.assets.open(assetName).readBytes()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(bytes, opts)
        inputName = session.inputNames.iterator().next()
    }

    /** @return EMA-smoothed P(walking) in 0..1 for this track (0 until the
     *  window fills — i.e. "standing", the safe default). */
    fun pWalk(trackId: Int, person: PoseDetector.Person): Float {
        val b = bufs.getOrPut(trackId) { Buf() }

        val box = person.box
        val h = box.height().coerceAtLeast(1e-3f)
        val cx = box.centerX()
        val cy = box.centerY()
        val f = FloatArray(FEAT)
        val kps = person.keypoints
        for (k in 0 until KP) {
            val o = k * 3
            val kp = kps.getOrNull(k)
            if (kp != null) {
                f[o] = (kp.x - cx) / h
                f[o + 1] = (kp.y - cy) / h
                f[o + 2] = kp.v
            }
        }
        b.frames.addLast(f)
        if (b.frames.size > W) b.frames.removeFirst()
        updateFastGaitMotion(b)
        if (b.frames.size < W) return b.ema

        updateGaitMotion(b, b.frames.size, fast = false)

        // Safety guard: a sparse / occluded window is out-of-distribution for
        // the net (all-zero input maps to "walking" — the DANGEROUS direction).
        // If too few keypoints are confident, do not run B; force the safe
        // default (standing) so the fusion can never suppress an alert here.
        var valid = 0
        for (fr in b.frames) for (k in 0 until KP) if (fr[k * 3 + 2] >= 0.2f) valid++
        if (valid < (W * KP * 0.45f)) { b.ema = 0f; b.seeded = true; return 0f }

        val buf = FloatBuffer.allocate(W * FEAT)
        for (fr in b.frames) buf.put(fr)   // oldest → newest, matches training
        buf.rewind()
        val tensor = OnnxTensor.createTensor(
            env, buf, longArrayOf(1, W.toLong(), FEAT.toLong())
        )
        val out = session.run(mapOf(inputName to tensor))
        @Suppress("UNCHECKED_CAST")
        val logits = (out[0].value as Array<FloatArray>)[0]
        tensor.close(); out.close()

        val m = maxOf(logits[0], logits[1])
        val e0 = exp((logits[0] - m).toDouble())
        val e1 = exp((logits[1] - m).toDouble())
        val p = (e1 / (e0 + e1)).toFloat()

        b.ema = if (!b.seeded) { b.seeded = true; p } else EMA * p + (1f - EMA) * b.ema
        return b.ema
    }

    /**
     * Extra safety guard around the learned probability.
     *
     * Field clips showed the dangerous failure direction: a static person can
     * sometimes get a high pWalk. Before B is allowed to confirm "walking", the
     * lower-body keypoints must also show temporal leg motion. This is not a
     * second neural model; it is a small, transparent sanity check on hips,
     * knees, and ankles in the same body-normalised coordinates used by B.
     */
    fun gaitMotionScore(trackId: Int): Float = bufs[trackId]?.gaitMotion ?: 0f

    fun lowerBodyConfidence(trackId: Int): Float = bufs[trackId]?.lowerBodyConf ?: 0f

    fun fastGaitMotionScore(trackId: Int): Float = bufs[trackId]?.fastGaitMotion ?: 0f

    fun fastLowerBodyConfidence(trackId: Int): Float = bufs[trackId]?.fastLowerBodyConf ?: 0f

    fun hasGaitMotion(trackId: Int): Boolean {
        val b = bufs[trackId] ?: return false
        return b.lowerBodyConf >= MIN_LOWER_BODY_CONF &&
            b.gaitMotion >= GAIT_MOTION_THRESH
    }

    fun hasFastGaitMotion(trackId: Int): Boolean {
        val b = bufs[trackId] ?: return false
        return b.frames.size >= FAST_W &&
            b.fastLowerBodyConf >= MIN_LOWER_BODY_CONF &&
            b.fastGaitMotion >= FAST_GAIT_MOTION_THRESH
    }

    private fun updateFastGaitMotion(b: Buf) {
        if (b.frames.size >= FAST_W) updateGaitMotion(b, FAST_W, fast = true)
    }

    private fun updateGaitMotion(b: Buf, window: Int, fast: Boolean) {
        val frames = b.frames.takeLast(window)
        val lower = intArrayOf(11, 12, 13, 14, 15, 16)
        var confSum = 0f
        for (k in lower) {
            var c = 0f
            for (fr in frames) c += fr[k * 3 + 2]
            confSum += c / frames.size
        }
        val lowerBodyConf = confSum / lower.size

        val leftAnkleX = series(frames, 15, 0, 11)
        val leftAnkleY = series(frames, 15, 1, 11)
        val rightAnkleX = series(frames, 16, 0, 12)
        val rightAnkleY = series(frames, 16, 1, 12)
        val leftKneeY = series(frames, 13, 1, 11)
        val rightKneeY = series(frames, 14, 1, 12)
        val ankleSepY = FloatArray(frames.size)
        val ankleSepX = FloatArray(frames.size)
        var i = 0
        for (fr in frames) {
            ankleSepY[i] = fr[15 * 3 + 1] - fr[16 * 3 + 1]
            ankleSepX[i] = fr[15 * 3] - fr[16 * 3]
            i++
        }

        val limbSeries = arrayOf(leftAnkleX, leftAnkleY, rightAnkleX, rightAnkleY, leftKneeY, rightKneeY)
        var diff = 0f
        var range = 0f
        for (s in limbSeries) {
            diff += meanAbsDiff(s)
            range += percentileRange(s)
        }
        diff /= limbSeries.size
        range /= limbSeries.size

        val motion =
            diff +
            0.35f * range +
            0.35f * percentileRange(ankleSepY) +
            0.20f * percentileRange(ankleSepX)

        if (fast) {
            b.fastGaitMotion = motion
            b.fastLowerBodyConf = lowerBodyConf
        } else {
            b.gaitMotion = motion
            b.lowerBodyConf = lowerBodyConf
        }
    }

    /**
     * Joint position relative to its matching hip. This removes most camera
     * translation/box growth, leaving the leg phase rather than global motion.
     */
    private fun series(frames: List<FloatArray>, joint: Int, axis: Int, hip: Int): FloatArray {
        val out = FloatArray(frames.size)
        var i = 0
        for (fr in frames) {
            out[i++] = fr[joint * 3 + axis] - fr[hip * 3 + axis]
        }
        return out
    }

    private fun meanAbsDiff(values: FloatArray): Float {
        if (values.size < 2) return 0f
        var sum = 0f
        for (i in 1 until values.size) sum += abs(values[i] - values[i - 1])
        return sum / (values.size - 1)
    }

    private fun percentileRange(values: FloatArray): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.copyOf().also { it.sort() }
        val lo = sorted[(sorted.size * 0.10f).toInt().coerceIn(0, sorted.lastIndex)]
        val hi = sorted[(sorted.size * 0.90f).toInt().coerceIn(0, sorted.lastIndex)]
        return hi - lo
    }

    fun prune(active: Set<Int>) = bufs.keys.retainAll(active)

    fun close() { session.close() }
}
