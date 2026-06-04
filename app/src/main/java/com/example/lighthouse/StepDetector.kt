package com.example.lighthouse

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.sqrt

/**
 * Detects whether the *user* (not the camera subject) is walking, from the
 * phone's accelerometer.
 *
 * The phone is head-mounted, so the signal is contaminated by head nods and
 * scanning. We reduce that by:
 *   - working on signal magnitude (orientation-independent),
 *   - a low-pass filter to kill high-frequency jitter,
 *   - a band-limited peak detector (refractory gap rejects double-counting
 *     head bobs; a max gap rejects slow sway),
 *   - requiring a sustained cadence over a rolling window before declaring
 *     "walking", and hysteresis so the state doesn't chatter.
 *
 * [stepEnergy] is the mean peak prominence over the window — a coarse proxy
 * for gait intensity used elsewhere only as a tie-breaker.
 *
 * **Sensor robustness (field-critical).** Earlier field sessions recorded
 * stepEnergy *identically 0.0* for entire multi-minute clips: the device had no
 * TYPE_LINEAR_ACCELERATION (a *composite/virtual* sensor that budget and some
 * AOSP devices simply don't expose), so the listener never fired and the user
 * was reported "still" while walking straight at a stationary person — the
 * catastrophic, alert-suppressing failure. We now fall back to the *universal*
 * TYPE_ACCELEROMETER and remove gravity ourselves (slow per-axis low-pass), so
 * a walking signal is always available. Both paths yield the same gravity-free
 * magnitude in m/s², so one set of gait thresholds covers both.
 */
class StepDetector(context: Context) : SensorEventListener {

    companion object {
        // Gentler low-pass than before (was 0.18): an 0.18 one-pole at ~50 Hz
        // (SENSOR_DELAY_GAME) crushes the 1.5–2.5 Hz gait band along with the
        // jitter, which is one reason head-mounted walking read as "still".
        private const val LP_ALPHA         = 0.35f
        // Peak prominence (m/s², gravity-free) above the filtered baseline.
        // Lowered from 1.4: head-mounted vertical bob is gentler than a waist/
        // pocket carry, so 1.4 rarely tripped. NOTE: 0.9 is a field-tunable
        // starting point — validate against a fresh clip that logs raw IMU
        // (SessionRecorder now records user.accelMag / user.stepPps for exactly
        // this) before trusting it as final.
        private const val PEAK_THRESH      = 0.9f
        private const val MIN_STEP_MS      = 240L     // refractory: ~max 4 steps/s
        private const val MAX_STEP_MS      = 1100L    // gaps longer than this aren't gait
        private const val WINDOW_MS        = 2500L    // cadence integration window
        private const val WALK_ON_PPS      = 1.0f     // peaks/s to enter walking
        private const val WALK_OFF_PPS     = 0.6f     // peaks/s to leave walking (hysteresis)
        // Per-axis gravity low-pass for the fallback path. ~0.02 at 50 Hz ≈
        // 0.16 Hz cutoff: tracks gravity + slow tilt, leaves the gait band in
        // the residual.
        private const val GRAV_ALPHA       = 0.02f
    }

    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager

    // Prefer the gravity-free composite sensor; fall back to the raw one.
    private val linear   = manager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private val rawAccel = manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val sensor   = linear ?: rawAccel
    private val usingFallback = linear == null && rawAccel != null

    /** "linear" | "accel(fallback)" | "none" — surfaced into the session meta. */
    val sensorLabel: String = when {
        linear != null   -> "linear"
        rawAccel != null  -> "accel(fallback)"
        else              -> "none"
    }

    // gravity estimate for the fallback (raw-accelerometer) path
    private var gx = 0f; private var gy = 0f; private var gz = 0f
    private var gravitySeeded = false

    private var smoothed     = 0f
    private var prevSmoothed = 0f
    private var lastPeakMs   = 0L
    private val peaks        = ArrayDeque<Peak>()

    private data class Peak(val t: Long, val height: Float)

    val isAvailable get() = sensor != null

    @Volatile var isWalking = false
        private set
    @Volatile var stepEnergy = 0f
        private set
    /** Latest gravity-free acceleration magnitude (m/s²) — logged for tuning. */
    @Volatile var accelMag = 0f
        private set
    /** Current cadence estimate (peaks/s over the window) — logged for tuning. */
    @Volatile var pps = 0f
        private set

    fun start() {
        sensor?.let { manager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    fun stop() = manager.unregisterListener(this)

    override fun onSensorChanged(event: SensorEvent) {
        val ax = event.values[0]; val ay = event.values[1]; val az = event.values[2]

        // Gravity-free magnitude. The composite sensor is already gravity-free;
        // for the raw fallback we subtract a slow per-axis gravity estimate.
        val mag = if (usingFallback) {
            if (!gravitySeeded) { gx = ax; gy = ay; gz = az; gravitySeeded = true }
            gx = GRAV_ALPHA * ax + (1f - GRAV_ALPHA) * gx
            gy = GRAV_ALPHA * ay + (1f - GRAV_ALPHA) * gy
            gz = GRAV_ALPHA * az + (1f - GRAV_ALPHA) * gz
            val lx = ax - gx; val ly = ay - gy; val lz = az - gz
            sqrt(lx * lx + ly * ly + lz * lz)
        } else {
            sqrt(ax * ax + ay * ay + az * az)
        }
        accelMag = mag

        prevSmoothed = smoothed
        smoothed = LP_ALPHA * mag + (1f - LP_ALPHA) * smoothed

        val now = event.timestamp / 1_000_000L  // ns → ms, monotonic

        // local maximum above threshold, respecting the refractory gap
        if (prevSmoothed >= smoothed && prevSmoothed > PEAK_THRESH &&
            now - lastPeakMs > MIN_STEP_MS
        ) {
            // reject this peak if the previous one is so old the cadence broke
            if (peaks.isNotEmpty() && now - lastPeakMs > MAX_STEP_MS) peaks.clear()
            lastPeakMs = now
            peaks.addLast(Peak(now, prevSmoothed))
        }

        while (peaks.isNotEmpty() && now - peaks.first().t > WINDOW_MS) peaks.removeFirst()

        pps = peaks.size / (WINDOW_MS / 1000f)
        stepEnergy = if (peaks.isEmpty()) 0f else peaks.sumOf { it.height.toDouble() }.toFloat() / peaks.size

        isWalking = when {
            !isWalking && pps >= WALK_ON_PPS  -> true
            isWalking  && pps <  WALK_OFF_PPS -> false
            else                              -> isWalking
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
