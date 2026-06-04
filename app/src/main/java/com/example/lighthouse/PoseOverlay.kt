package com.example.lighthouse

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

/**
 * Debug overlay. Draws the collision corridor, per-person boxes coloured by
 * risk, the COCO skeleton, and a HUD with the fused pipeline state. Purely
 * diagnostic — the product output is the vibration, not the screen.
 */
class PoseOverlay @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null, defStyle: Int = 0
) : View(context, attrs, defStyle) {

    data class Result(
        val person: PoseDetector.Person,
        val walkLabel: String,        // "Walking" / "Standing" — the OTHER person
        val stationary: Boolean,
        val inCorridor: Boolean,
        val level: RiskScorer.Level
    )

    data class Hud(
        val state: String,
        val userWalking: Boolean,
        val egoScale: Float,
        val egoConf: Float,
        val alert: String
    )

    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE; strokeWidth = 4f; isAntiAlias = true
    }
    private val bonePaint = Paint().apply {
        color = Color.CYAN; style = Paint.Style.STROKE; strokeWidth = 4f
        strokeCap = Paint.Cap.ROUND; isAntiAlias = true
    }
    private val kpPaint   = Paint().apply { color = Color.YELLOW; style = Paint.Style.FILL; isAntiAlias = true }
    private val labelBg   = Paint().apply { color = Color.argb(180, 0, 0, 0) }
    private val labelText = Paint().apply { textSize = 40f; isFakeBoldText = true; isAntiAlias = true }
    private val corridorPaint = Paint().apply {
        color = Color.argb(40, 255, 255, 255); style = Paint.Style.FILL
    }
    private val corridorLine = Paint().apply {
        color = Color.argb(120, 255, 255, 0); style = Paint.Style.STROKE; strokeWidth = 2f
    }
    private val hudText = Paint().apply { textSize = 38f; isFakeBoldText = true; isAntiAlias = true; color = Color.WHITE }
    private val hudBg = Paint().apply { color = Color.argb(160, 0, 0, 0) }

    private var results: List<Result> = emptyList()
    private var hud: Hud? = null
    private var imgW = 1; private var imgH = 1

    fun update(results: List<Result>, hud: Hud, imgW: Int, imgH: Int) {
        this.results = results; this.hud = hud; this.imgW = imgW; this.imgH = imgH
        postInvalidate()
    }

    private fun riskColor(r: Result): Int = when {
        r.level == RiskScorer.Level.IMMINENT -> Color.rgb(255, 40, 40)
        r.level == RiskScorer.Level.CAUTION  -> Color.rgb(255, 170, 0)
        r.stationary && r.inCorridor         -> Color.rgb(255, 235, 120)
        else                                 -> Color.rgb(120, 200, 120)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val scale = minOf(width.toFloat() / imgW, height.toFloat() / imgH)
        val ox = (width  - imgW * scale) / 2f
        val oy = (height - imgH * scale) / 2f
        fun sx(n: Float) = n * imgW * scale + ox
        fun sy(n: Float) = n * imgH * scale + oy

        // collision corridor band (central 50%)
        canvas.drawRect(sx(0.25f), sy(0f), sx(0.75f), sy(1f), corridorPaint)
        canvas.drawLine(sx(0.25f), sy(0f), sx(0.25f), sy(1f), corridorLine)
        canvas.drawLine(sx(0.75f), sy(0f), sx(0.75f), sy(1f), corridorLine)

        for (r in results) {
            val p = r.person
            boxPaint.color = riskColor(r)
            canvas.drawRect(sx(p.box.left), sy(p.box.top), sx(p.box.right), sy(p.box.bottom), boxPaint)

            val tag = buildString {
                append(if (r.stationary) "STAT" else "MOV")
                append(" ")
                append(r.walkLabel)
                if (r.level != RiskScorer.Level.NONE) append(" • ${r.level}")
            }
            labelText.color = boxPaint.color
            val tw = labelText.measureText(tag)
            val th = labelText.descent() - labelText.ascent()
            val lx = sx(p.box.left); val ly = sy(p.box.top)
            canvas.drawRect(lx, ly - th - 6f, lx + tw + 12f, ly, labelBg)
            canvas.drawText(tag, lx + 6f, ly - labelText.descent() - 3f, labelText)

            for ((a, b) in PoseDetector.SKELETON) {
                val ka = p.keypoints[a]; val kb = p.keypoints[b]
                if (ka.v < PoseDetector.KP_CONF || kb.v < PoseDetector.KP_CONF) continue
                canvas.drawLine(sx(ka.x), sy(ka.y), sx(kb.x), sy(kb.y), bonePaint)
            }
            for (kp in p.keypoints) {
                if (kp.v < PoseDetector.KP_CONF) continue
                canvas.drawCircle(sx(kp.x), sy(kp.y), 5f, kpPaint)
            }
        }

        hud?.let { hd ->
            val lines = listOf(
                "STATE: ${hd.state}",
                "USER:  ${if (hd.userWalking) "WALKING" else "still"}",
                "EGO:   x${"%.3f".format(hd.egoScale)}  conf ${"%.2f".format(hd.egoConf)}",
                "ALERT: ${hd.alert}"
            )
            val pad = 14f
            val lh = hudText.descent() - hudText.ascent()
            val boxH = lh * lines.size + pad * 2
            var maxW = 0f
            lines.forEach { maxW = maxOf(maxW, hudText.measureText(it)) }
            canvas.drawRect(0f, 0f, maxW + pad * 2, boxH, hudBg)
            var ty = pad - hudText.ascent()
            for (l in lines) { canvas.drawText(l, pad, ty, hudText); ty += lh }
        }
    }
}
