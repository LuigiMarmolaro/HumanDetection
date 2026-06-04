package com.example.lighthouse

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * Turns an alert decision into a vibration. The pattern encodes urgency and,
 * for CAUTION, which side the obstacle is on:
 *
 *   CAUTION LEFT   short–long   (obstacle to the left)
 *   CAUTION RIGHT  long–short   (obstacle to the right)
 *   IMMINENT       rapid triple (direction omitted — just move)
 *
 * A global minimum gap is enforced here (the caller never has to think about
 * it); per-person spacing is handled upstream in RiskScorer.
 */
class HapticController(context: Context) {

    companion object {
        private const val GLOBAL_GAP_MS = 900L
    }

    private val vibrator: Vibrator? = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
            vm?.defaultVibrator
        }
        else -> @Suppress("DEPRECATION")
            (context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator)
    }

    private var lastFireMs = 0L

    fun fire(level: RiskScorer.Level, side: RiskScorer.Side, nowMs: Long) {
        if (level == RiskScorer.Level.NONE) return
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        if (nowMs - lastFireMs < GLOBAL_GAP_MS) return
        lastFireMs = nowMs

        // timings: index 0 is initial wait, then on/off pairs
        val timings: LongArray = when (level) {
            RiskScorer.Level.IMMINENT ->
                longArrayOf(0, 60, 80, 60, 80, 60)            // rapid triple
            RiskScorer.Level.CAUTION ->
                if (side == RiskScorer.Side.LEFT)
                    longArrayOf(0, 40, 60, 120)               // short–long
                else
                    longArrayOf(0, 120, 60, 40)               // long–short
            RiskScorer.Level.NONE -> return
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            v.vibrate(VibrationEffect.createWaveform(timings, -1))
        } else {
            @Suppress("DEPRECATION") v.vibrate(timings, -1)
        }
    }
}
