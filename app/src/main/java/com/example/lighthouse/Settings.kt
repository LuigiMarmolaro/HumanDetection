package com.example.lighthouse

import android.content.Context
import android.content.SharedPreferences

/**
 * Persistent user choices: which gait model is loaded and how it is fused
 * with the geometric Option-A classifier. Survives app restart.
 *
 *  Model:
 *    REAL    — TinyTCN retrained on real handheld clips (default).
 *    KAGGLE  — original Kaggle-trained model. Known non-discriminative in
 *              the field; kept for A/B comparison only.
 *
 *  Fusion (how stronglyWalking is decided):
 *    A_ONLY  — geometric only; B muted.
 *    B_ONLY  — learned gait only; geometric muted. Diagnostic.
 *    A_AND_B — both must agree. Conservative (more "obstacle" calls); the
 *              default. Because it is an AND, B can only CONFIRM A's walk,
 *              never create one, so a wrong B only adds alerts (safe).
 *    A_OR_B  — either signal can call walking. Permissive: a confident B
 *              can flip a walker off the alert list (matches the
 *              "no alert for a walking person, even close" goal). Risky
 *              if B is wrong on a stander.
 */
object Settings {
    enum class Model(val asset: String, val label: String) {
        REAL("walk_model_real.onnx", "Real"),
        KAGGLE("walk_model_kaggle.onnx", "Kaggle"),
    }

    enum class Fusion(val label: String) {
        A_ONLY("A"),
        B_ONLY("B"),
        A_AND_B("A∧B"),
        A_OR_B("A∨B"),
    }

    /**
     * YOLO input resolution. Each value is backed by its own fixed-shape ONNX
     * export bundled in assets/. The trade-off is detection range vs. latency
     * (latency governs how fast the overlay follows a moving person):
     *
     *   RANGE (640) — sees people to ≈10 m. Heavier; default.
     *   FAST  (320) — short range (~4–5 m) but ~4× faster inference, for
     *                 smooth tracking on slower devices / close-range use.
     */
    enum class Detector(val size: Int, val asset: String, val label: String) {
        RANGE(640, "yolov8n-pose.onnx", "640"),
        FAST(320, "yolov8n-pose-320.onnx", "320"),
    }

    private const val PREF = "lighthouse"
    private const val KEY_MODEL = "model"
    private const val KEY_FUSION = "fusion"
    private const val KEY_DETECTOR = "detector"

    private fun prefs(ctx: Context): SharedPreferences =
        ctx.getSharedPreferences(PREF, Context.MODE_PRIVATE)

    // First-launch default: REAL model (the most recent retrained TinyTCN).
    // The chip allows manual swap to KAGGLE for diagnostic A/B comparison.
    fun model(ctx: Context): Model = runCatching {
        Model.valueOf(prefs(ctx).getString(KEY_MODEL, null) ?: Model.REAL.name)
    }.getOrDefault(Model.REAL)

    fun setModel(ctx: Context, m: Model) {
        prefs(ctx).edit().putString(KEY_MODEL, m.name).apply()
    }

    // First-launch default: A_AND_B — a person is called "walking" (alert
    // muted) only when BOTH the geometric pipeline (A) and the learned gait
    // model (B) agree. Because the fusion is an AND, B can only CONFIRM A's
    // walk, never create one: a wrong B can only keep a person an obstacle
    // (an extra alert), which is the safe direction. That is what makes
    // A_AND_B a safe default even while B itself is not yet trusted.
    // Field note (May 27 traces, sessions 160459 / 160557 / 160627): the B of
    // that period was mirror-inverted — it scored a clearly standing person
    // "walking" (pWalk≈0.7) and a clearly walking person "standing"
    // (pWalk≈0.12). That is exactly why B must NOT be an independent
    // suppressor: B_ONLY and A_OR_B let a wrong B mute a stander's alert (the
    // catastrophic direction), so they stay diagnostic-only. It is also why
    // B_WALK_THRESH sits at 0.80 (see MainActivity): an inverted B's pWalk≈0.7
    // on a stander then falls below the bar and cannot confirm a walk.
    fun fusion(ctx: Context): Fusion = runCatching {
        Fusion.valueOf(prefs(ctx).getString(KEY_FUSION, null) ?: Fusion.A_AND_B.name)
    }.getOrDefault(Fusion.A_AND_B)

    fun setFusion(ctx: Context, f: Fusion) {
        prefs(ctx).edit().putString(KEY_FUSION, f.name).apply()
    }

    // First-launch default: RANGE (640) — preserves the ≈10 m detection range.
    // The chip lets the user drop to FAST (320) for smoother close-range
    // tracking on devices where 640 inference can't keep up.
    fun detector(ctx: Context): Detector = runCatching {
        Detector.valueOf(prefs(ctx).getString(KEY_DETECTOR, null) ?: Detector.RANGE.name)
    }.getOrDefault(Detector.RANGE)

    fun setDetector(ctx: Context, d: Detector) {
        prefs(ctx).edit().putString(KEY_DETECTOR, d.name).apply()
    }
}
