package com.example.lighthouse

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import java.nio.FloatBuffer

/**
 * YOLOv8n-pose person+keypoint detector.
 *
 * The input resolution is selectable at runtime (see Settings.Detector). Each
 * resolution is backed by its own fixed-shape ONNX export:
 *
 *   640×640  → output [1, 56, 8400]  — detects people to ≈10 m, ~4× heavier.
 *   320×320  → output [1, 56, 2100]  — short-range (~4–5 m), much faster.
 *
 * A fixed-shape graph (not a dynamic-axis one) is required so the NNAPI
 * accelerator can compile it; the anchor count is read back from the model
 * output rather than hard-coded, so this class works for either export.
 */
class PoseDetector(
    context: Context,
    private val size: Int,
    asset: String,
) {

    data class Keypoint(val x: Float, val y: Float, val v: Float)
    data class Person(val box: RectF, val confidence: Float, val keypoints: List<Keypoint>)

    companion object {
        private const val CONF       = 0.30f   // lowered for small/distant subjects
        private const val IOU        = 0.45f
        private const val NUM_KP     = 17
        const val KP_CONF = 0.3f

        val SKELETON = arrayOf(
            intArrayOf(0,1), intArrayOf(0,2), intArrayOf(1,3), intArrayOf(2,4),
            intArrayOf(5,6),
            intArrayOf(5,7), intArrayOf(7,9),
            intArrayOf(6,8), intArrayOf(8,10),
            intArrayOf(5,11), intArrayOf(6,12), intArrayOf(11,12),
            intArrayOf(11,13), intArrayOf(13,15),
            intArrayOf(12,14), intArrayOf(14,16)
        )
    }

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val bytes = context.assets.open(asset).readBytes()
        session = buildSession(bytes)
    }

    /**
     * Try the device neural accelerator first (NNAPI → GPU/DSP/NPU). This is
     * what lets us keep the 640×640 input (≈10 m detection range) while cutting
     * inference latency, which is what gates how fast the overlay boxes follow
     * a moving person. If NNAPI can't compile the graph on this device we fall
     * back to optimised multi-thread CPU — same result, just slower.
     */
    private fun buildSession(bytes: ByteArray): OrtSession {
        try {
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                addNnapi()
            }
            val s = env.createSession(bytes, opts)
            Log.i("BlindAssist", "PoseDetector: NNAPI execution provider active (size=$size)")
            return s
        } catch (t: Throwable) {
            Log.w("BlindAssist", "PoseDetector: NNAPI unavailable, CPU fallback (size=$size)", t)
        }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        return env.createSession(bytes, opts)
    }

    fun detect(bitmap: Bitmap): List<Person> {
        val scaled = Bitmap.createScaledBitmap(bitmap, size, size, true)
        val buf    = toFloatBuffer(scaled)
        if (scaled != bitmap) scaled.recycle()

        val name   = session.inputNames.iterator().next()
        val tensor = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, size.toLong(), size.toLong()))
        val out    = session.run(mapOf(name to tensor))
        // output: [1, 56, A]   56 = 4 box + 1 conf + 17 kp × 3
        // A = (size/8)² + (size/16)² + (size/32)²   → 8400 @640, 2100 @320
        val raw    = (out[0].value as Array<Array<FloatArray>>)[0]
        tensor.close(); out.close()

        return nms(parse(raw))
    }

    private fun toFloatBuffer(bmp: Bitmap): FloatBuffer {
        val n   = size * size
        val px  = IntArray(n)
        bmp.getPixels(px, 0, size, 0, 0, size, size)
        // single pass: decode each pixel once into the planar RRR…GGG…BBB layout
        val arr = FloatArray(3 * n)
        for (i in 0 until n) {
            val c = px[i]
            arr[i]         = ((c shr 16) and 0xFF) / 255f
            arr[n + i]     = ((c shr 8)  and 0xFF) / 255f
            arr[2 * n + i] = (c          and 0xFF) / 255f
        }
        return FloatBuffer.wrap(arr)
    }

    private fun parse(raw: Array<FloatArray>): List<Person> {
        val nAnchors = raw[0].size          // 8400 @640, 2100 @320 — read from model
        val result = mutableListOf<Person>()
        for (i in 0 until nAnchors) {
            val conf = raw[4][i]
            if (conf < CONF) continue
            val cx = raw[0][i] / size; val cy = raw[1][i] / size
            val w  = raw[2][i] / size; val h  = raw[3][i] / size
            val kps = (0 until NUM_KP).map { k ->
                val b = 5 + k * 3
                Keypoint(raw[b][i] / size, raw[b+1][i] / size, raw[b+2][i])
            }
            result.add(Person(RectF(cx-w/2, cy-h/2, cx+w/2, cy+h/2), conf, kps))
        }
        return result
    }

    private fun nms(persons: List<Person>): List<Person> {
        val sorted     = persons.sortedByDescending { it.confidence }
        val suppressed = BooleanArray(sorted.size)
        val keep       = mutableListOf<Person>()
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            keep.add(sorted[i])
            for (j in i+1 until sorted.size)
                if (!suppressed[j] && iou(sorted[i].box, sorted[j].box) >= IOU)
                    suppressed[j] = true
        }
        return keep
    }

    private fun iou(a: RectF, b: RectF): Float {
        val ix = maxOf(0f, minOf(a.right,b.right) - maxOf(a.left,b.left))
        val iy = maxOf(0f, minOf(a.bottom,b.bottom) - maxOf(a.top,b.top))
        val inter = ix * iy
        val union = (a.right-a.left)*(a.bottom-a.top) + (b.right-b.left)*(b.bottom-b.top) - inter
        return if (union > 0f) inter/union else 0f
    }

    // Only close the session. OrtEnvironment is a process-wide singleton shared
    // with WalkNet, so closing it here would invalidate the other model when the
    // detector is rebuilt on a resolution switch.
    fun close() { session.close() }
}
