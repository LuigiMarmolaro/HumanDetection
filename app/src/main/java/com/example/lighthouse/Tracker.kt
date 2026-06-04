package com.example.lighthouse

import android.graphics.RectF

/**
 * Lightweight IoU tracker that assigns stable integer IDs to detections
 * across frames using a greedy Hungarian-style match.
 *
 * Tracks are kept alive for [maxMisses] frames after last match so brief
 * occlusions don't reset the walking-classifier history.
 */
class Tracker(private val maxMisses: Int = 8, private val iouThresh: Float = 0.25f) {

    data class Track(
        val id: Int,
        var box: RectF,
        var misses: Int = 0
    )

    private val tracks = mutableListOf<Track>()
    private var nextId = 0

    /** Returns list of (trackId, Person) in the same order as [detections]. */
    fun update(detections: List<PoseDetector.Person>): List<Pair<Int, PoseDetector.Person>> {
        val matched   = mutableSetOf<Int>()
        val result    = mutableListOf<Pair<Int, PoseDetector.Person>>()

        for (det in detections) {
            var bestIou = iouThresh
            var bestIdx = -1
            tracks.forEachIndexed { i, t ->
                if (i !in matched) {
                    val v = iou(t.box, det.box)
                    if (v > bestIou) { bestIou = v; bestIdx = i }
                }
            }
            if (bestIdx >= 0) {
                matched.add(bestIdx)
                tracks[bestIdx].box   = det.box
                tracks[bestIdx].misses = 0
                result.add(tracks[bestIdx].id to det)
            } else {
                val t = Track(nextId++, det.box)
                tracks.add(t)
                result.add(t.id to det)
            }
        }

        // age unmatched tracks; remove stale ones
        val toRemove = mutableListOf<Track>()
        tracks.forEachIndexed { i, t ->
            if (i !in matched) {
                t.misses++
                if (t.misses > maxMisses) toRemove.add(t)
            }
        }
        tracks.removeAll(toRemove)

        return result
    }

    fun activeIds(): Set<Int> = tracks.map { it.id }.toSet()

    private fun iou(a: RectF, b: RectF): Float {
        val ix = maxOf(0f, minOf(a.right,b.right) - maxOf(a.left,b.left))
        val iy = maxOf(0f, minOf(a.bottom,b.bottom) - maxOf(a.top,b.top))
        val inter = ix * iy
        val union = (a.right-a.left)*(a.bottom-a.top) + (b.right-b.left)*(b.bottom-b.top) - inter
        return if (union > 0f) inter/union else 0f
    }
}
