package com.example.lighthouse

import android.graphics.RectF
import kotlin.math.abs

/**
 * Tracks per-person bounding-box size dynamics and answers two questions:
 *
 *   1. **approaching** — the user is walking AND closing distance on this
 *      person (box grows ≳ ego scale).
 *
 *   2. **movingWhileUserStill** — the user is *still* AND this person's box is
 *      changing size monotonically. This is the symmetric inverse used to
 *      *suppress* alerts: someone walking toward (or away from) a stationary
 *      user is not a collision risk per the brief — only stationary people
 *      should trigger alerts. boxH grows for an approaching walker and shrinks
 *      for one walking away; either way ⇒ moving ⇒ no alert.
 *
 * State (box-height EMA + per-frame ratio EMA) is updated once per frame via
 * [update]; the queries are read-only so call ordering can't double-update.
 */
class LoomTracker {

    companion object {
        private const val EMA_ALPHA  = 0.3f
        private const val REL_GAIN   = 0.9f    // fraction of ego scale that counts as "closing"
        private const val RAW_LOOM   = 1.012f  // fallback per-frame growth when ego invalid
        // Per-frame |ratio − 1| above this for a still user ⇒ moving. Detector
        // box jitter on a stander sits well under 0.005; a real approaching
        // walker plateaus around 0.02–0.04 (field log 2026-05-18). 0.015 gives
        // a comfortable safety margin both ways. This is the (deliberately slow)
        // ENTRY threshold for the moving latch.
        private const val MOVING_RATIO = 0.015f
        // Fast-stop EXIT (asymmetric: slow double-EMA entry, snappy exit). The
        // smoothed ratioEma lags a few frames behind a real stop, so once the
        // latch is set we drop it as soon as the RAW per-frame height holds
        // near-unity for EXIT_STILL_N frames — growth/shrink has genuinely
        // stopped. Exiting "moving" early is the safe direction: the person is
        // re-treated as a possible stationary obstacle sooner. Validated on a
        // real field clip to exit in 5 frames vs 6, with no premature drop during
        // a genuine approach. Mirrors WalkClassifier / BoxStability fast-stops.
        private const val EXIT_STILL_N = 3       // consecutive near-still raw frames to exit
        private const val EXIT_BAND    = 0.008f  // |rawH ratio − 1| under this ⇒ a "still" frame
    }

    private data class Hist(
        var hEma: Float = Float.NaN,
        var ratioEma: Float = 1f,
        var seeded: Boolean = false,
        var prevBh: Float = Float.NaN,   // raw previous box height, for the fast-stop ratio
        var stillRun: Int = 0,           // consecutive near-still raw frames
        var moving: Boolean = false      // latch: slow ENTRY (ratioEma), fast EXIT (raw stillness)
    )

    private val hist = mutableMapOf<Int, Hist>()

    /** Update per-id box-height EMA and per-frame ratio EMA. Call once per frame. */
    fun update(id: Int, box: RectF) {
        val h = hist.getOrPut(id) { Hist() }
        val bh = box.height().coerceAtLeast(1e-4f)
        val prev = h.hEma
        h.hEma = if (prev.isNaN()) bh else EMA_ALPHA * bh + (1f - EMA_ALPHA) * prev
        if (!prev.isNaN() && prev > 1e-4f) {
            val ratio = h.hEma / prev
            h.ratioEma = EMA_ALPHA * ratio + (1f - EMA_ALPHA) * h.ratioEma
            h.seeded = true
        }
        // RAW per-frame height ratio drives the fast-stop (no EMA lag).
        if (!h.prevBh.isNaN() && h.prevBh > 1e-4f) {
            if (abs(bh / h.prevBh - 1f) < EXIT_BAND) h.stillRun++ else h.stillRun = 0
        }
        h.prevBh = bh
        // Moving latch: conservative ENTRY on the smoothed ratio (slow in),
        // snappy EXIT once raw height has held still for EXIT_STILL_N frames.
        if (!h.moving) {
            if (h.seeded && abs(h.ratioEma - 1f) >= MOVING_RATIO) {
                h.moving = true; h.stillRun = 0
            }
        } else if (h.stillRun >= EXIT_STILL_N) {
            h.moving = false
        }
    }

    /** The user is walking and genuinely closing on this person (box grows ≳ ego). */
    fun approaching(id: Int, ego: EgoMotion.State, userWalking: Boolean): Boolean {
        if (!userWalking) return false
        val h = hist[id] ?: return false
        if (!h.seeded) return false
        val gate = if (ego.valid && ego.scale > 1f)
            1f + (ego.scale - 1f) * REL_GAIN
        else
            RAW_LOOM
        return h.ratioEma >= gate
    }

    /**
     * The *other* person is moving while the user is still: box growing
     * (walking toward you) or shrinking (walking away). Used to suppress
     * alerts — these are not stationary obstacles.
     *
     * Asymmetric latch: enters "moving" conservatively (smoothed ratioEma must
     * exceed MOVING_RATIO) but leaves it fast (raw height still for a few
     * frames), so a person who stops is re-treated as an obstacle promptly.
     */
    fun movingWhileUserStill(id: Int, userWalking: Boolean): Boolean {
        if (userWalking) return false
        val h = hist[id] ?: return false
        if (!h.seeded) return false
        return h.moving
    }

    /** Current smoothed per-frame box-height ratio (debug/telemetry). */
    fun ratioEma(id: Int): Float = hist[id]?.ratioEma ?: 1f

    fun prune(active: Set<Int>) = hist.keys.retainAll(active)
}
