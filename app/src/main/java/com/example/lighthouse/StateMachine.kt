package com.example.lighthouse

/**
 * Coarse context state. Gates how aggressive the alerting is.
 *
 *  CRUISE  — user is walking. Full pipeline, all alerts enabled.
 *  AWARE   — user has been stopped > 1.5 s. Loom gate off; only alert on a
 *            person who is very close and in the corridor.
 *  ENGAGED — AWARE + a very close, stable person held > 3 s. Assume
 *            conversation/queue; suppress alerts.
 *
 * ENGAGED suppression is a heuristic and, per the brief, sometimes wrong — but
 * it only ever fires when the user is already stopped and the obstacle is
 * stable, i.e. the low-danger regime.
 */
class StateMachine {

    enum class State { CRUISE, AWARE, ENGAGED }

    companion object {
        private const val WALK_TO_CRUISE_MS = 500L
        private const val STOP_TO_AWARE_MS  = 1500L
        private const val ENGAGE_HOLD_MS    = 3000L
    }

    var state = State.CRUISE
        private set

    private var walkingSinceMs = 0L
    private var stoppedSinceMs = 0L
    private var engageCandSinceMs = 0L

    /**
     * @param engageCandidate a very close, stable person is present while stopped
     */
    fun update(nowMs: Long, userWalking: Boolean, engageCandidate: Boolean): State {
        if (userWalking) {
            if (walkingSinceMs == 0L) walkingSinceMs = nowMs
            stoppedSinceMs = 0L
        } else {
            if (stoppedSinceMs == 0L) stoppedSinceMs = nowMs
            walkingSinceMs = 0L
        }
        if (engageCandidate) {
            if (engageCandSinceMs == 0L) engageCandSinceMs = nowMs
        } else engageCandSinceMs = 0L

        when (state) {
            State.CRUISE ->
                if (!userWalking && stoppedSinceMs != 0L &&
                    nowMs - stoppedSinceMs >= STOP_TO_AWARE_MS
                ) state = State.AWARE

            State.AWARE -> {
                if (userWalking && walkingSinceMs != 0L &&
                    nowMs - walkingSinceMs >= WALK_TO_CRUISE_MS
                ) state = State.CRUISE
                else if (!userWalking && engageCandSinceMs != 0L &&
                    nowMs - engageCandSinceMs >= ENGAGE_HOLD_MS
                ) state = State.ENGAGED
            }

            State.ENGAGED -> {
                if (userWalking && walkingSinceMs != 0L &&
                    nowMs - walkingSinceMs >= WALK_TO_CRUISE_MS
                ) state = State.CRUISE
                else if (!engageCandidate) state = State.AWARE
            }
        }
        return state
    }
}
