package com.example.lighthouse

import android.graphics.RectF

/**
 * Fuses every per-person signal into one risk value, maps it to an alert
 * level, and selects what (if anything) to fire.
 *
 * Core safety principle: a missed stationary person is a collision; a false
 * alarm is annoying. So the stationary test is asymmetric — a person is treated
 * as a stationary obstacle *unless there is positive evidence of motion*:
 *
 *     isStationary = !stronglyWalking && !clearlyMoving
 *
 * The brief contains a real contradiction — "when in doubt, warn" vs. "don't
 * buzz constantly in a crowd". Resolved here: keep the obstacle-biased fusion,
 * but only the single highest-risk in-corridor person can drive the haptic in a
 * frame, plus a per-person rate limit. Safety bias without alert flooding.
 */
class RiskScorer {

    enum class Level { NONE, CAUTION, IMMINENT }
    enum class Side { LEFT, RIGHT }

    data class PersonSignals(
        val id: Int,
        val box: RectF,
        val stronglyWalking: Boolean,
        val clearlyMoving: Boolean,
        val approaching: Boolean,
        val inCorridor: Boolean,
        val framesTracked: Int
    )

    data class Scored(val id: Int, val risk: Float, val level: Level, val side: Side)
    data class Decision(val alert: Scored?, val perPerson: Map<Int, Scored>)

    companion object {
        private const val LOW_THRESH    = 0.5f
        private const val HIGH_THRESH   = 1.2f
        private const val IMMINENT_BOXH = 0.35f
        private const val AWARE_MIN_BOXH = 0.40f
        private const val PERSIST_FRAMES = 30f
        private const val LOOM_BOOST    = 0.5f
        private const val PER_ID_GAP_MS = 2000L
    }

    private val lastAlertMs = mutableMapOf<Int, Long>()

    fun evaluate(
        nowMs: Long, state: StateMachine.State, persons: List<PersonSignals>
    ): Decision {
        val scored = HashMap<Int, Scored>(persons.size)

        for (p in persons) {
            val isStationary = !p.stronglyWalking && !p.clearlyMoving
            val boxH = p.box.height()
            val persistence = (p.framesTracked / PERSIST_FRAMES).coerceAtMost(1f)
            val side = if (p.box.centerX() < 0.5f) Side.LEFT else Side.RIGHT

            var risk = 0f
            if (state != StateMachine.State.ENGAGED &&
                p.inCorridor && isStationary
            ) {
                // AWARE drops the loom gate and only cares about very close people
                val approachOk =
                    state != StateMachine.State.AWARE && p.approaching
                val nearEnough =
                    state != StateMachine.State.AWARE || boxH >= AWARE_MIN_BOXH
                if (nearEnough) {
                    risk = persistence * (1f + if (approachOk) LOOM_BOOST else 0f)
                }
            }

            val level = when {
                risk > HIGH_THRESH && boxH > IMMINENT_BOXH -> Level.IMMINENT
                risk > LOW_THRESH                          -> Level.CAUTION
                else                                       -> Level.NONE
            }
            scored[p.id] = Scored(p.id, risk, level, side)
        }

        // one alert per frame: the highest-risk alerting person, rate-limited per id
        val candidate = scored.values
            .filter { it.level != Level.NONE }
            .maxByOrNull { it.risk }

        val alert = candidate?.takeIf {
            val last = lastAlertMs[it.id] ?: 0L
            nowMs - last >= PER_ID_GAP_MS
        }?.also { lastAlertMs[it.id] = nowMs }

        return Decision(alert, scored)
    }

    fun prune(active: Set<Int>) = lastAlertMs.keys.retainAll(active)
}
