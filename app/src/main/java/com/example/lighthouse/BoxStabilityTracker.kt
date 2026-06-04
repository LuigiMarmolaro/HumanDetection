package com.example.lighthouse

import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Decides whether a tracked person is *clearly moving* — the positive-evidence
 * half of the stationary test.
 *
 * Naive box-displacement fails on a head-worn camera: when the user walks
 * forward every box drifts outward and downward by perspective, so a perfectly
 * still person looks like they're moving. We remove that by asking
 * [EgoMotion.State] where a *static* object at this position would have gone,
 * and only counting the **residual** — motion the ego-model can't explain.
 *
 * Asymmetric on purpose (safety-critical): we only assert `clearlyMoving` on
 * strong, sustained, mostly-lateral residual. Lateral, because a person walking
 * across the path produces sideways residual the radial ego-model never
 * predicts, whereas longitudinal ambiguity (someone walking straight at/away
 * from the user) should fall through to "treat as obstacle".
 */
class BoxStabilityTracker {

    companion object {
        private const val WINDOW       = 24      // ~1.2 s at 20 fps
        private const val RES_THRESH   = 0.055f  // residual lateral travel over window
        private const val STILL_USER_K = 0.45f   // tighter when user isn't walking
        private const val LOWCONF_K    = 1.6f    // looser when ego fit is weak
        // Fast-stop. resX/resY is a *leaky* accumulator (bled by (WINDOW-1)/WINDOW
        // ≈ 0.958 per frame), so after a strong lateral crosser stops it can take
        // several seconds to decay below threshold — the box keeps reading
        // "moving" long after the person is still, delaying their re-classification
        // as a stationary obstacle (verified ≈5 s on a real field clip). When the
        // *recent* residual collapses we therefore snap straight to "not moving".
        // This is the safe direction — a stopped person becomes alertable sooner —
        // and mirrors WalkClassifier's recentStill latch.
        private const val STILL_N      = 6       // recent frames for the fast-stop check
        private const val STILL_RES    = 0.012f  // recent net residual below this ⇒ not moving
    }

    private data class Hist(
        val cx: ArrayDeque<Float> = ArrayDeque(),
        val cy: ArrayDeque<Float> = ArrayDeque(),
        // residual accumulated against the ego prediction, reset with the window
        var resX: Float = 0f,
        var resY: Float = 0f,
        // last STILL_N per-frame residuals, for the fast-stop check
        val rdx: ArrayDeque<Float> = ArrayDeque(),
        val rdy: ArrayDeque<Float> = ArrayDeque(),
        var prevCx: Float = Float.NaN,
        var prevCy: Float = Float.NaN,
        var n: Int = 0
    )

    private val hist = mutableMapOf<Int, Hist>()

    /**
     * @return true only when there is positive evidence the person is moving on
     *         their own. Uncertainty → false (caller then defaults to obstacle).
     */
    fun clearlyMoving(
        id: Int, box: RectF, ego: EgoMotion.State,
        userWalking: Boolean, headTurning: Boolean
    ): Boolean {
        val h = hist.getOrPut(id) { Hist() }
        val cx = box.centerX(); val cy = box.centerY()

        // A fast head turn makes the ego fit unreliable for a frame or two —
        // freeze the accumulator rather than poison it.
        if (headTurning) { h.prevCx = cx; h.prevCy = cy; return false }

        if (!h.prevCx.isNaN()) {
            // where a static object at the previous centre should be now
            val (pxp, pyp) = if (ego.valid) ego.predict(h.prevCx, h.prevCy)
                             else h.prevCx to h.prevCy
            val drx = cx - pxp
            val dry = cy - pyp
            h.resX += drx
            h.resY += dry
            h.rdx.addLast(drx); h.rdy.addLast(dry)
            if (h.rdx.size > STILL_N) { h.rdx.removeFirst(); h.rdy.removeFirst() }
        }
        h.prevCx = cx; h.prevCy = cy

        h.cx.addLast(cx); h.cy.addLast(cy)
        h.n++
        if (h.cx.size > WINDOW) {
            h.cx.removeFirst(); h.cy.removeFirst()
            // bleed the accumulator so it reflects roughly the last WINDOW frames
            h.resX *= (WINDOW - 1f) / WINDOW
            h.resY *= (WINDOW - 1f) / WINDOW
        }
        if (h.n < WINDOW / 2) return false

        var thresh = RES_THRESH
        if (!userWalking) thresh *= STILL_USER_K          // any motion is real motion
        if (ego.valid && ego.confidence < 0.4f) thresh *= LOWCONF_K  // don't trust a weak fit

        // fast-stop: recent residual collapsed ⇒ snap to "not moving" instead of
        // waiting for the leaky accumulator to bleed off (can be seconds). Safe
        // direction: a person who has stopped becomes an alertable obstacle now.
        if (h.rdx.size >= STILL_N &&
            hypot(h.rdx.sum(), h.rdy.sum()) < STILL_RES
        ) return false

        // lateral residual dominates the decision; require it to also exceed the
        // vertical residual so pure looming (longitudinal) never trips it
        val lat = abs(h.resX)
        return lat >= thresh && lat >= abs(h.resY) * 0.8f
    }

    fun prune(active: Set<Int>) = hist.keys.retainAll(active)
}
