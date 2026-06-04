package com.example.lighthouse

import android.util.Log
import kotlin.math.hypot

/**
 * Walking / standing classifier for an observed person, from a head-mounted
 * (moving) camera.
 *
 * The old approach — variance / raw box-centroid speed — fails because when the
 * *user* walks, every box drifts by perspective, so a perfectly still person
 * reads as "walking". In this safety device that is the catastrophic direction:
 * `isStationary = !stronglyWalking && …`, so a stationary obstacle wrongly
 * labelled "walking" gets no alert → collision.
 *
 * Fix (option A): don't ask "does the skeleton jiggle". Ask "does this person
 * translate across the scene *more than my own motion explains*". Each frame we
 * predict where a **stationary** person's anchor would land under [EgoMotion]
 * and accumulate only the residual. Net residual (a vector sum) cancels the
 * zero-mean detector jitter that broke the old classifier, while a real stride
 * adds up.
 *
 * Asymmetric by design: "walking" must be positively proven (enough reliable
 * frames, sustained net residual, directionally consistent). Anything else —
 * too few frames, ego fit untrustworthy, ambiguous — returns NOT walking, so
 * the fusion treats the person as an obstacle. Uncertainty favours safety.
 *
 * **Loom compensation (field clips 2026-05-25).** The global ego fit is blind to
 * the *radial* expansion when one large person box crowds the LK grid (person
 * pixels are excluded from it): the fit collapses to scale≈1 even as the user
 * walks straight at the subject. A stander's box then balloons and its centroid
 * slides toward the frame edge — uncompensated, that fakes a stride (standers
 * measured net≈0.3, straight≈0.6 with ego.scale≈1.0: the catastrophic,
 * alert-suppressing direction). We add a *local* scale estimate from each
 * person's OWN box-height growth and predict the centroid radially about the
 * image centre. It needs neither a working IMU nor a valid ego fit — the two
 * signals that fail in exactly this case — and reduces to "expect-stationary"
 * when the box is stable (ls≈1), so a static camera is unaffected. Offline
 * replay on the field clips: false-WALK on a walked-toward stander 44%→31%,
 * with both_standing held at 0% and walking recall off by ≤2pt (nuisance side).
 */
class WalkClassifier {

    companion object {
        private const val TAG          = "WalkClf"
        private const val WINDOW       = 20
        private const val MIN_FRAMES   = 12
        private const val MIN_EGO_CONF = 0.35f   // below this, ego comp is untrusted
        private const val MIN_RELIABLE = 0.60f   // fraction of window that must be reliable
        private const val CLIP_IMG     = 0.08f   // per-frame residual cap (image units) — kills pops
        // Calibrated from field logcat 2026-05-18: standers plateau at
        // net≈0.05–0.12, a walker sustained net≈0.30 straight≈0.5–0.6.
        // Old 0.55 was above BOTH classes ⇒ everyone read "standing".
        private const val WALK_RES     = 0.22f   // net residual over window, in box-heights
        private const val EXIT_RES     = 0.12f   // hysteresis: stay "walking" until below this
        private const val MIN_STRAIGHT = 0.40f   // net / pathLength — rejects biased jitter
        private const val STILL_N      = 6       // recent frames for the fast-stop check
        private const val STILL_RES    = 0.05f   // recent net below this ⇒ snap to Standing
        // Per-person local scale from box-height growth (loom compensation).
        // Clamped: a single-frame box pop must not invent (or erase) a stride.
        private const val LSCALE_MIN   = 0.8f
        private const val LSCALE_MAX   = 1.5f
    }

    private class State {
        val rx = ArrayDeque<Float>(WINDOW)       // per-frame residual, box-height units
        val ry = ArrayDeque<Float>(WINDOW)
        val ok = ArrayDeque<Boolean>(WINDOW)     // was ego compensation reliable that frame
        var prevCx = Float.NaN
        var prevCy = Float.NaN
        var prevBoxH = Float.NaN                 // for the per-person loom scale
        var walking = false                      // hysteresis latch
    }

    private val states = mutableMapOf<Int, State>()

    /** Diagnostic view of A's decision. */
    data class Verdict(
        val label: String,        // "Walking" / "Standing" / "…"
        val netMag: Float,        // window net residual (box-height units)
        val straight: Float,      // |net| / pathLength
        val relFrac: Float        // fraction of window frames considered reliable
    ) {
        val walking: Boolean get() = label == "Walking"
    }

    /**
     * @param ego         current ego-motion estimate. Supplies the pan/translation
     *                      term when its fit is trustworthy; the radial loom is now
     *                      handled per-person (see [LSCALE_MIN]/[LSCALE_MAX]).
     * @param userWalking  IMU: is the phone-wearer walking. Diagnostic only now —
     *                      the compensation no longer branches on it, because the
     *                      box-height local scale works whether or not the (often
     *                      unreliable) IMU says the user is moving.
     * @param headTurning  gyro: is the wearer's head rotating fast right now. A
     *                      head turn slides every box across the frame with box
     *                      height unchanged, which neither the per-person loom
     *                      scale nor (usually) the dropped-out global ego fit can
     *                      explain. We mark such frames UNRELIABLE so the window
     *                      skips them; a turn can then no longer fabricate a WALK
     *                      on a stander (the safe direction). (Lever 1.)
     */
    fun classify(
        trackId: Int, person: PoseDetector.Person,
        ego: EgoMotion.State, userWalking: Boolean, headTurning: Boolean
    ): Verdict {
        val box  = person.box
        val boxH = box.height().coerceAtLeast(0.02f)
        val cx   = box.centerX()
        val cy   = box.centerY()

        val s = states.getOrPut(trackId) { State() }

        if (!s.prevCx.isNaN()) {
            // Where a *stationary* anchor would be now. The radial loom (the ego
            // model's blind spot when a big box crowds its grid) is compensated
            // with this person's OWN box-height growth as a local scale; the ego
            // adds the pan/translation it can see when its fit is trustworthy.
            // ls is clamped so a box pop can't fake a stride, and ls≈1 (stable
            // box) makes this collapse back to "expect-stationary".
            val ls = (boxH / s.prevBoxH.coerceAtLeast(0.02f)).coerceIn(LSCALE_MIN, LSCALE_MAX)
            var predX = 0.5f + ls * (s.prevCx - 0.5f)
            var predY = 0.5f + ls * (s.prevCy - 0.5f)
            if (ego.valid && ego.confidence >= MIN_EGO_CONF) {
                predX += ego.tx; predY += ego.ty
            }
            // The per-person scale makes the forward (loom) residual always
            // interpretable, but it cannot explain a ROTATIONAL sweep: a head
            // turn slides every box sideways with box height unchanged, and the
            // global ego fit usually drops out (motion blur / flow cap) exactly
            // then, so there is no pan term to subtract either. A turn frame's
            // residual is therefore untrustworthy — mark it unreliable and let
            // the window aggregation skip it. A needs a MIN_RELIABLE fraction of
            // reliable frames to say "walking", so a sustained turn can neither
            // accumulate a fake net nor clear the reliability bar: it cannot
            // manufacture a WALK on a stander. Sub-threshold slow pans (below the
            // gyro flag) are left to Lever 2's gyro-predicted shift.
            val reliable = !headTurning

            var dx = cx - predX
            var dy = cy - predY
            // clip per-frame residual so a single keypoint/box pop can't fake a stride
            val m = hypot(dx, dy)
            if (m > CLIP_IMG) { val k = CLIP_IMG / m; dx *= k; dy *= k }

            s.rx.addLast(dx / boxH); s.ry.addLast(dy / boxH); s.ok.addLast(reliable)
            if (s.rx.size > WINDOW) { s.rx.removeFirst(); s.ry.removeFirst(); s.ok.removeFirst() }
        }
        s.prevCx = cx; s.prevCy = cy; s.prevBoxH = boxH

        val n = s.rx.size
        if (n < MIN_FRAMES) return Verdict("…", 0f, 0f, 0f)

        var sumX = 0f; var sumY = 0f; var pathLen = 0f; var reliableCount = 0
        for (i in 0 until n) {
            if (s.ok[i]) {
                sumX += s.rx[i]; sumY += s.ry[i]
                pathLen += hypot(s.rx[i], s.ry[i])
                reliableCount++
            }
        }
        val reliableFrac = reliableCount / n.toFloat()
        val netMag = hypot(sumX, sumY)
        val straight = if (pathLen > 1e-4f) netMag / pathLen else 0f

        // fast-stop: recent residual ~zero ⇒ snap to Standing (don't linger "walking")
        var rX = 0f; var rY = 0f; var rc = 0
        for (i in maxOf(0, n - STILL_N) until n) if (s.ok[i]) { rX += s.rx[i]; rY += s.ry[i]; rc++ }
        val recentStill = rc > 0 && hypot(rX, rY) < STILL_RES

        val walking = when {
            reliableFrac < MIN_RELIABLE -> false           // not enough trustworthy evidence
            recentStill                 -> false
            s.walking                   -> netMag >= EXIT_RES          // latched: leave slowly
            else -> netMag >= WALK_RES && straight >= MIN_STRAIGHT      // enter: strong + consistent
        }
        s.walking = walking

        Log.v(TAG, "id=$trackId net=${"%.3f".format(netMag)} straight=${"%.2f".format(straight)} " +
                "relFrac=${"%.2f".format(reliableFrac)} userWalk=$userWalking → ${if (walking) "WALK" else "STAND"}")

        return Verdict(if (walking) "Walking" else "Standing", netMag, straight, reliableFrac)
    }

    fun pruneStale(activeIds: Set<Int>) = states.keys.retainAll(activeIds)
}
