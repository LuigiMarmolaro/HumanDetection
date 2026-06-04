package com.example.lighthouse

import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Estimates the user's own camera motion from a downscaled grayscale frame and
 * condenses it into a single global model: the background, under forward
 * walking, behaves like a uniform expansion about the image centre plus a
 * translation (head pan / tilt).
 *
 *     x' = cx + scale·(x − cx) + tx
 *     y' = cy + scale·(y − cy) + ty            (coords normalised to 0..1)
 *
 * `scale > 1` ⇒ the user is translating forward (the whole scene looms);
 * `tx, ty`    ⇒ the user is panning.
 *
 * Keystone of the design: every "is that person moving?" cue is polluted by
 * the user's own motion. We model it once here so the per-person trackers can
 * ask *does this person move differently from a static object would?*
 *
 * **Pyramidal** Lucas–Kanade on a sparse grid (field logcat 2026-05-18 showed
 * single-level LK losing every point while the user walked → ego dead exactly
 * when needed). Coarse-to-fine multiplies the convergence radius by ~2^levels,
 * so fast walking motion is trackable. Person boxes are excluded; a robust
 * (IRLS) least-squares solve fits the global model. If a trustworthy fit can't
 * be recovered we return invalid (NOT a low-quality guess — a wrong scale
 * makes a stationary person look moving, the dangerous direction).
 */
class EgoMotion {

    data class State(
        val valid: Boolean,
        val scale: Float,
        val tx: Float,
        val ty: Float,
        val confidence: Float,
        val flowMag: Float
    ) {
        fun predict(x: Float, y: Float): Pair<Float, Float> =
            (0.5f + scale * (x - 0.5f) + tx) to (0.5f + scale * (y - 0.5f) + ty)

        companion object {
            val IDENTITY = State(false, 1f, 0f, 0f, 0f, 0f)
        }
    }

    companion object {
        private const val GRID_STEP   = 10
        private const val WIN         = 5      // LK half-window per level (11×11)
        private const val ITERS       = 4
        private const val LEVELS      = 3      // pyramid levels (e.g. 160→80→40)
        private const val MIN_EIG     = 0.8f
        private const val MAX_FLOW_FR = 0.30f  // reject flow > this fraction of max(w,h)
        private const val MIN_INLIERS = 8
        private const val BOX_PAD     = 0.03f
    }

    // pyramids: index 0 = full resolution
    private var prevPyr: Array<FloatArray>? = null
    private var pwArr = IntArray(0)
    private var phArr = IntArray(0)
    private var pw = 0
    private var ph = 0

    fun update(gray: FloatArray, w: Int, h: Int, boxes: List<RectF>): State {
        val curPyr = buildPyramid(gray, w, h)
        val prev = prevPyr
        prevPyr = curPyr
        if (prev == null || pw != w || ph != h) {
            pw = w; ph = h
            return State.IDENTITY
        }
        pw = w; ph = h

        val maxFlow = MAX_FLOW_FR * max(w, h)
        val xs = ArrayList<Float>(); val ys = ArrayList<Float>()
        val nx = ArrayList<Float>(); val ny = ArrayList<Float>()

        var gy = WIN + 1
        while (gy < h - WIN - 1) {
            var gx = WIN + 1
            while (gx < w - WIN - 1) {
                val fx = gx / w.toFloat(); val fy = gy / h.toFloat()
                if (!inAnyBox(fx, fy, boxes)) {
                    val flow = lkPyr(prev, curPyr, gx.toFloat(), gy.toFloat(), maxFlow)
                    if (flow != null) {
                        xs.add(gx.toFloat()); ys.add(gy.toFloat())
                        nx.add(gx + flow.first); ny.add(gy + flow.second)
                    }
                }
                gx += GRID_STEP
            }
            gy += GRID_STEP
        }
        if (xs.size < MIN_INLIERS) return State.IDENTITY

        val cx = w / 2f; val cy = h / 2f
        val weights = FloatArray(xs.size) { 1f }
        var s = 1f; var tpx = 0f; var tpy = 0f

        repeat(2) {
            var sXX = 0.0; var sX = 0.0; var sW = 0.0
            var sXdx = 0.0; var sdx = 0.0
            var sYdy = 0.0; var sY = 0.0; var sdy = 0.0
            for (i in xs.indices) {
                val wgt = weights[i].toDouble()
                val X = (xs[i] - cx).toDouble(); val Y = (ys[i] - cy).toDouble()
                val Xp = (nx[i] - cx).toDouble(); val Yp = (ny[i] - cy).toDouble()
                sXX += wgt * (X * X + Y * Y)
                sX  += wgt * X;  sY += wgt * Y
                sW  += wgt
                sXdx += wgt * X * Xp; sdx += wgt * Xp
                sYdy += wgt * Y * Yp; sdy += wgt * Yp
            }
            val a12 = sX; val a13 = sY
            val a22 = sW; val a33 = sW
            val b1 = sXdx + sYdy; val b2 = sdx; val b3 = sdy
            val denom = sXX - a12 * a12 / a22 - a13 * a13 / a33
            if (abs(denom) < 1e-6) return State.IDENTITY
            val sNum = b1 - a12 * b2 / a22 - a13 * b3 / a33
            s   = (sNum / denom).toFloat()
            tpx = ((b2 - a12 * s) / a22).toFloat()
            tpy = ((b3 - a13 * s) / a33).toFloat()

            val res = FloatArray(xs.size)
            for (i in xs.indices) {
                val px = cx + s * (xs[i] - cx) + tpx
                val py = cy + s * (ys[i] - cy) + tpy
                res[i] = abs(px - nx[i]) + abs(py - ny[i])
            }
            val med = res.sorted()[res.size / 2].coerceAtLeast(0.5f)
            for (i in xs.indices) {
                val r = res[i] / (2.5f * med)
                weights[i] = if (r >= 1f) 0f else (1f - r * r) * (1f - r * r)
            }
        }

        // implausible global scale ⇒ degenerate solve; fail safe (invalid)
        if (s < 0.5f || s > 2.0f) return State.IDENTITY

        var inliers = 0; var flowAcc = 0f
        for (i in xs.indices) if (weights[i] > 0f) {
            inliers++
            val dx = nx[i] - xs[i]; val dy = ny[i] - ys[i]
            flowAcc += kotlin.math.sqrt(dx * dx + dy * dy)
        }
        if (inliers < MIN_INLIERS) return State.IDENTITY

        val conf = inliers / xs.size.toFloat()
        val flowMag = (flowAcc / inliers) / max(w, h)
        return State(true, s, tpx / w, tpy / h, conf, flowMag)
    }

    fun reset() { prevPyr = null }

    // ── pyramid ──────────────────────────────────────────────────────────────
    private fun buildPyramid(l0: FloatArray, w: Int, h: Int): Array<FloatArray> {
        val pyr = arrayOfNulls<FloatArray>(LEVELS)
        val ws = IntArray(LEVELS); val hs = IntArray(LEVELS)
        pyr[0] = l0; ws[0] = w; hs[0] = h
        for (l in 1 until LEVELS) {
            val pwi = ws[l - 1]; val phi = hs[l - 1]
            val nwi = max(1, pwi / 2); val nhi = max(1, phi / 2)
            val src = pyr[l - 1]!!
            val dst = FloatArray(nwi * nhi)
            for (y in 0 until nhi) {
                val sy = y * 2
                for (x in 0 until nwi) {
                    val sx = x * 2
                    val i = sy * pwi + sx
                    dst[y * nwi + x] = 0.25f * (
                        src[i] + src[i + 1] + src[i + pwi] + src[i + pwi + 1])
                }
            }
            pyr[l] = dst; ws[l] = nwi; hs[l] = nhi
        }
        pwArr = ws; phArr = hs
        @Suppress("UNCHECKED_CAST")
        return pyr as Array<FloatArray>
    }

    /** Coarse-to-fine LK. Returns full-res (u,v) px or null. */
    private fun lkPyr(
        prev: Array<FloatArray>, cur: Array<FloatArray>,
        px: Float, py: Float, maxFlow: Float
    ): Pair<Float, Float>? {
        // u,v are expressed in the CURRENT level's pixels; ×2 when descending.
        var u = 0f; var v = 0f
        for (l in LEVELS - 1 downTo 0) {
            val sc = 1f / (1 shl l)
            val lw = pwArr[l]; val lh = phArr[l]
            val lx = px * sc; val ly = py * sc
            if (lx >= WIN + 1 && ly >= WIN + 1 &&
                lx <= lw - WIN - 2 && ly <= lh - WIN - 2
            ) {
                val r = lkLevel(prev[l], cur[l], lw, lh, lx, ly, u, v)
                if (r != null) { u = r.first; v = r.second }
            }
            if (l > 0) { u *= 2f; v *= 2f }   // propagate guess to finer level
        }
        if (abs(u) > maxFlow || abs(v) > maxFlow) return null
        return u to v
    }

    /** Single-level LK refinement starting from guess (u0,v0). */
    private fun lkLevel(
        prev: FloatArray, cur: FloatArray, w: Int, h: Int,
        px: Float, py: Float, u0: Float, v0: Float
    ): Pair<Float, Float>? {
        var gxx = 0f; var gxy = 0f; var gyy = 0f
        val n = (2 * WIN + 1) * (2 * WIN + 1)
        val ix = FloatArray(n); val iy = FloatArray(n)
        var k = 0
        for (dy in -WIN..WIN) for (dx in -WIN..WIN) {
            val x = px + dx; val y = py + dy
            val gX = (bil(prev, w, h, x + 1, y) - bil(prev, w, h, x - 1, y)) * 0.5f
            val gY = (bil(prev, w, h, x, y + 1) - bil(prev, w, h, x, y - 1)) * 0.5f
            ix[k] = gX; iy[k] = gY
            gxx += gX * gX; gxy += gX * gY; gyy += gY * gY
            k++
        }
        val det = gxx * gyy - gxy * gxy
        if (det < 1e-6f) return null
        val tr = gxx + gyy
        val eig = (tr - kotlin.math.sqrt(max(0f, tr * tr - 4f * det))) * 0.5f
        if (eig < MIN_EIG) return null

        var u = u0; var v = v0
        repeat(ITERS) {
            var bx = 0f; var by = 0f
            var kk = 0
            for (dy in -WIN..WIN) for (dx in -WIN..WIN) {
                val tx = px + dx; val ty = py + dy
                val diff = bil(cur, w, h, tx + u, ty + v) - bil(prev, w, h, tx, ty)
                bx += ix[kk] * diff; by += iy[kk] * diff
                kk++
            }
            val du = (-(gyy * bx - gxy * by)) / det
            val dv = (-(-gxy * bx + gxx * by)) / det
            u += du; v += dv
            if (abs(du) + abs(dv) < 0.01f) return@repeat
        }
        return u to v
    }

    private fun inAnyBox(fx: Float, fy: Float, boxes: List<RectF>): Boolean {
        for (b in boxes) {
            if (fx >= b.left - BOX_PAD && fx <= b.right + BOX_PAD &&
                fy >= b.top - BOX_PAD && fy <= b.bottom + BOX_PAD
            ) return true
        }
        return false
    }

    private fun bil(img: FloatArray, w: Int, h: Int, x: Float, y: Float): Float {
        val xc = min(w - 1.001f, max(0f, x))
        val yc = min(h - 1.001f, max(0f, y))
        val x0 = xc.toInt(); val y0 = yc.toInt()
        val fx = xc - x0; val fy = yc - y0
        val i = y0 * w + x0
        val a = img[i]; val b = img[i + 1]
        val c = img[i + w]; val d = img[i + w + 1]
        return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) +
               c * (1 - fx) * fy + d * fx * fy
    }
}
