package com.example.lighthouse

import android.graphics.RectF

/**
 * Pure geometry: is a person inside the forward collision path?
 *
 * Boxes are in normalised coords (0..1). The corridor is a vertical band
 * centred on the image; it widens for nearby people (tall boxes) because at
 * close range a small lateral offset still means a collision, and narrows for
 * distant ones to avoid flagging people the user will naturally pass.
 *
 * Membership is by horizontal overlap, not centre-in-band: a person whose body
 * intrudes into the corridor is in the path even if their centroid is just
 * outside it.
 */
object CollisionCorridor {

    private const val BASE_HALF_W = 0.25f   // central 50%
    private const val NEAR_HALF_W = 0.30f   // central 60% when close
    private const val NEAR_BOX_H  = 0.40f   // box taller than this ⇒ "near"
    private const val MIN_OVERLAP = 0.15f   // fraction of box width inside band

    fun inCorridor(box: RectF): Boolean {
        val halfW = if (box.height() > NEAR_BOX_H) NEAR_HALF_W else BASE_HALF_W
        val left = 0.5f - halfW
        val right = 0.5f + halfW
        val ix = minOf(box.right, right) - maxOf(box.left, left)
        if (ix <= 0f) return false
        val bw = (box.right - box.left).coerceAtLeast(1e-4f)
        return ix / bw >= MIN_OVERLAP
    }
}
