package com.example.lighthouse

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.sqrt

/**
 * Flags fast head rotation from the gyroscope.
 *
 * When the user whips their head around, every box in the frame jumps even
 * though nobody moved, and the ego-motion solver briefly loses lock. The
 * walking classifier (signal A), the lateral box-residual check, and the
 * corridor check all consult [headTurning] to avoid acting on that transient:
 * A and the residual check treat turn frames as unreliable evidence rather
 * than as motion. A short release delay keeps the flag asserted through the
 * settle so we don't act one frame after the turn ends.
 */
class GyroMonitor(context: Context) : SensorEventListener {

    companion object {
        private const val IIR_ALPHA   = 0.4f          // 1-pole smoothing on |ω|
        private const val TURN_RAD_S  = 0.26f         // ~15°/s
        private const val RELEASE_MS  = 250L          // hold after rate drops
    }

    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val sensor  = manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

    private var rate = 0f
    private var lastAboveMs = 0L

    val isAvailable get() = sensor != null

    @Volatile var headTurning = false
        private set

    fun start() {
        sensor?.let { manager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    fun stop() = manager.unregisterListener(this)

    override fun onSensorChanged(event: SensorEvent) {
        val wx = event.values[0]; val wy = event.values[1]; val wz = event.values[2]
        val mag = sqrt(wx * wx + wy * wy + wz * wz)
        rate = IIR_ALPHA * mag + (1f - IIR_ALPHA) * rate

        val now = event.timestamp / 1_000_000L
        if (rate > TURN_RAD_S) lastAboveMs = now
        headTurning = now - lastAboveMs < RELEASE_MS
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
