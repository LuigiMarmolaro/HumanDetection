package com.example.lighthouse

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.widget.Button
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * BlindAssist pipeline host.
 *
 *   camera ─▶ YOLOv8n-pose ─▶ IoU tracker ─┬▶ WalkClassifier  (stronglyWalking)
 *                                           ├▶ BoxStability    (clearlyMoving)
 *                                           ├▶ CollisionCorridor
 *                                           └▶ LoomTracker     (approaching)
 *   gray frame ─▶ EgoMotion (cancels the user's own forward motion)
 *   IMU accel  ─▶ StepDetector (user isWalking)
 *   IMU gyro   ─▶ GyroMonitor  (headTurning)
 *        └─▶ StateMachine ─▶ RiskScorer ─▶ HapticController
 */
class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: PoseOverlay
    private lateinit var executor: ExecutorService
    private lateinit var detector: PoseDetector
    private lateinit var walkNet: WalkNet

    private val tracker        = Tracker()
    private val walkClassifier = WalkClassifier()
    private val ego            = EgoMotion()
    private val boxStability   = BoxStabilityTracker()
    private val loom           = LoomTracker()
    private val stateMachine   = StateMachine()
    private val riskScorer     = RiskScorer()

    private lateinit var stepDetector: StepDetector
    private lateinit var gyro: GyroMonitor
    private lateinit var haptic: HapticController
    private lateinit var recorder: SessionRecorder
    private lateinit var recBtn: Button
    private lateinit var modelBtn: Button
    private lateinit var fusionBtn: Button
    private lateinit var resBtn: Button

    // hot-reloaded by the chip buttons; analyze() reads these every frame
    @Volatile private var fusion: Settings.Fusion = Settings.Fusion.A_AND_B
    @Volatile private var modelChoice: Settings.Model = Settings.Model.REAL
    @Volatile private var detRes: Settings.Detector = Settings.Detector.RANGE

    private val framesTracked = mutableMapOf<Int, Int>()

    // ego-motion works on a fixed-width downscaled luminance frame
    private val egoW = 160
    private var egoH = 0
    private var grayBuf = FloatArray(0)
    private var lastLogMs = 0L

    companion object {
        private const val TAG = "BlindAssist"
        private const val LH = "LH"   // consolidated per-frame telemetry tag
        // B (learned gait) may only CONFIRM A's "walking", never create it.
        // It must pass both this neural probability threshold and WalkNet's
        // transparent lower-body keypoint-motion guard. The guard was added
        // after field clips where a stationary person occasionally received a
        // high pWalk even though the legs were not actually changing over time.
        private const val B_WALK_THRESH = 0.80f
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        previewView  = findViewById(R.id.previewView)
        overlay      = findViewById(R.id.overlay)
        detRes       = Settings.detector(this)
        detector     = PoseDetector(this, detRes.size, detRes.asset)
        modelChoice  = Settings.model(this)
        fusion       = Settings.fusion(this)
        walkNet      = WalkNet(this, modelChoice.asset)
        executor     = Executors.newSingleThreadExecutor()
        stepDetector = StepDetector(this)
        gyro         = GyroMonitor(this)
        haptic       = HapticController(this)
        recorder     = SessionRecorder(this)

        recBtn    = findViewById(R.id.recBtn)
        modelBtn  = findViewById(R.id.modelBtn)
        fusionBtn = findViewById(R.id.fusionBtn)
        resBtn    = findViewById(R.id.resBtn)
        recBtn.setOnClickListener { toggleRec() }
        modelBtn.setOnClickListener { cycleModel() }
        fusionBtn.setOnClickListener { cycleFusion() }
        resBtn.setOnClickListener { cycleDetector() }
        refreshModeLabels()

        if (hasCameraPermission()) startCamera()
        else ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 10)
    }

    override fun onResume() {
        super.onResume()
        stepDetector.start()
        gyro.start()
        ego.reset()
    }

    override fun onPause() {
        super.onPause()
        stepDetector.stop()
        gyro.stop()
    }

    private fun startCamera() {
        ProcessCameraProvider.getInstance(this).addListener({
            val provider = ProcessCameraProvider.getInstance(this).get()
            val preview  = Preview.Builder().build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(1280, 720))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build().also { it.setAnalyzer(executor, ::analyze) }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            } catch (e: Exception) { Log.e(TAG, "bind failed", e) }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(proxy: ImageProxy) {
        val bmp = proxy.toBitmap()
        val rot = proxy.imageInfo.rotationDegrees
        proxy.close()

        val up = if (rot != 0) {
            val m = Matrix().apply { postRotate(rot.toFloat()) }
            Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true).also { bmp.recycle() }
        } else bmp

        val w = up.width; val h = up.height
        val persons = detector.detect(up)

        val boxes = persons.map { it.box }
        val gray  = toGray(up)
        up.recycle()

        val nowMs = SystemClock.elapsedRealtime()
        val userWalking = stepDetector.isWalking
        // If no accelerometer bound at all, "userWalking=false" means *unknown*,
        // not *still*. Loom's movingWhileUserStill suppresses alerts on that
        // assumption — the dangerous direction — so we disable that suppression
        // when the sensor is missing and fail toward "obstacle". (With the
        // TYPE_ACCELEROMETER fallback this is true on essentially all devices;
        // it only guards a truly sensorless build.)
        val stepReliable = stepDetector.isAvailable
        val headTurning = gyro.headTurning
        val egoState    = ego.update(gray, egoW, egoH, boxes)

        val tracked = tracker.update(persons)
        val activeIds = tracker.activeIds()
        walkClassifier.pruneStale(activeIds)
        boxStability.prune(activeIds)
        loom.prune(activeIds)
        riskScorer.prune(activeIds)
        walkNet.prune(activeIds)
        framesTracked.keys.retainAll(activeIds)

        val logNow = nowMs - lastLogMs > 400L
        if (logNow) {
            lastLogMs = nowMs
            Log.i(LH, "EGO valid=${egoState.valid} scale=${"%.3f".format(egoState.scale)} " +
                    "conf=${"%.2f".format(egoState.confidence)} userWalk=$userWalking " +
                    "headTurn=$headTurning persons=${tracked.size}")
        }

        val signals = ArrayList<RiskScorer.PersonSignals>(tracked.size)
        val perWalk = HashMap<Int, String>(tracked.size)
        var engageCandidate = false
        val recording = recorder.isRecording
        val personsJson = if (recording) JSONArray() else null

        for ((id, person) in tracked) {
            val n = (framesTracked[id] ?: 0) + 1
            framesTracked[id] = n

            loom.update(id, person.box)
            val aVerdict = walkClassifier.classify(id, person, egoState, userWalking, headTurning)
            val aWalking = aVerdict.walking
            // B (learned gait) costs one ONNX inference per person per frame.
            // In A_ONLY fusion it does NOT affect the decision, so skip it
            // unless a B-using fusion is active (A_AND_B — the default — needs
            // it) or we're recording (the JSONL trace stores pWalk). Skipping
            // it in A_ONLY keeps analyze() light —
            // which is what governs how fast the overlay boxes follow a moving
            // person. Buffers refill within ~20 frames if the user switches to
            // a B fusion, so the diagnostic modes are unaffected in practice.
            val needB = fusion != Settings.Fusion.A_ONLY || recording
            val pWalk = if (needB) walkNet.pWalk(id, person) else 0f
            val gaitMotion = if (needB) walkNet.gaitMotionScore(id) else 0f
            val lowerBodyConf = if (needB) walkNet.lowerBodyConfidence(id) else 0f
            val fastGaitMotion = if (needB) walkNet.fastGaitMotionScore(id) else 0f
            val fastLowerBodyConf = if (needB) walkNet.fastLowerBodyConfidence(id) else 0f
            // Box looms/shrinks while the user is still ⇒ the OTHER person is
            // walking toward or away (the brief says: alert only on stationary
            // people). Threshold is conservative enough that detector jitter on
            // a stander cannot trip it.
            val loomMoving = loom.movingWhileUserStill(id, userWalking) && stepReliable
            // A-side (geometric) vs B-side (learned gait). The user-selectable
            // fusion combines them; see Settings.Fusion for the four modes and
            // their safety trade-offs.
            val aSideWalking = aWalking || loomMoving
            val bSideWalking = pWalk >= B_WALK_THRESH && walkNet.hasGaitMotion(id)
            val bFastWalking = walkNet.hasFastGaitMotion(id)
            val stronglyWalking = when (fusion) {
                Settings.Fusion.A_ONLY  -> aSideWalking
                Settings.Fusion.B_ONLY  -> bSideWalking || bFastWalking
                // A∧B (default): the B-side must confirm BEFORE we call "walking"
                // — and that gate now covers the loom path too. loomMoving alone
                // (box wobble on a stander) must not suppress an alert: the
                // inverted B scores standers ≈0.7 < 0.80 AND a stander shows no
                // leg motion, so neither bSideWalking nor bFastWalking clears —
                // the backstop holds, alert preserved (the safe direction). A
                // genuine mover still clears it via bFastWalking (visible leg
                // motion), so the gait guard keeps walker recall that the old
                // pWalk-only backstop was killing. Net: backstop restored, with
                // less nuisance than before.
                Settings.Fusion.A_AND_B -> aSideWalking && (bSideWalking || bFastWalking)
                Settings.Fusion.A_OR_B  -> aSideWalking || bSideWalking || bFastWalking
            }
            val pStr = if (needB) "%.2f".format(pWalk) else "–"
            val gStr = if (needB) "%.2f/%.2f".format(fastGaitMotion, gaitMotion) else "–"
            val walkLabel = "${if (stronglyWalking) "WALK" else "STAND"}" +
                    " A=${if (aWalking) 1 else 0} L=${if (loomMoving) 1 else 0} p=$pStr g=$gStr"
            val clearlyMoving = boxStability.clearlyMoving(
                id, person.box, egoState, userWalking, headTurning
            )
            val approaching = loom.approaching(id, egoState, userWalking)
            val inCorridor  = CollisionCorridor.inCorridor(person.box)
            val stationary  = !stronglyWalking && !clearlyMoving

            if (logNow) {
                Log.i(LH, "P id=$id boxH=${"%.2f".format(person.box.height())} " +
                        "rEMA=${"%.3f".format(loom.ratioEma(id))} " +
                        "A=${if (aWalking) "WALK" else "stand"} loomMov=$loomMoving " +
                        "p=${"%.2f".format(pWalk)} gaitFast=${"%.3f".format(fastGaitMotion)} " +
                        "gait=${"%.3f".format(gaitMotion)} " +
                        "fused=${if (stronglyWalking) "WALK" else "STAND"} " +
                        "clearMov=$clearlyMoving approach=$approaching " +
                        "inCorr=$inCorridor -> ${if (stationary) "OBSTACLE" else "moving"}")
            }

            if (!userWalking && stationary && inCorridor &&
                person.box.height() > 0.55f
            ) engageCandidate = true

            perWalk[id] = walkLabel
            signals.add(
                RiskScorer.PersonSignals(
                    id, person.box, stronglyWalking, clearlyMoving,
                    approaching, inCorridor, n
                )
            )

            if (personsJson != null) {
                val pj = JSONObject()
                pj.put("id", id)
                pj.put("box", JSONArray(listOf(
                    person.box.left, person.box.top,
                    person.box.right, person.box.bottom)))
                pj.put("boxH", person.box.height())
                val aj = JSONObject()
                    .put("walk", aWalking)
                    .put("net", aVerdict.netMag)
                    .put("straight", aVerdict.straight)
                    .put("relFrac", aVerdict.relFrac)
                pj.put("A", aj)
                pj.put("L", JSONObject()
                    .put("moving", loomMoving)
                    .put("approaching", approaching)
                    .put("ratioEma", loom.ratioEma(id)))
                pj.put("pWalk", pWalk)
                pj.put("bFastGaitMotion", fastGaitMotion)
                pj.put("bFastLowerBodyConf", fastLowerBodyConf)
                pj.put("bFastWalk", bFastWalking)
                pj.put("bGaitMotion", gaitMotion)
                pj.put("bLowerBodyConf", lowerBodyConf)
                pj.put("bWalk", bSideWalking)
                pj.put("fused", stronglyWalking)
                pj.put("stationary", stationary)
                pj.put("clearlyMoving", clearlyMoving)
                pj.put("inCorridor", inCorridor)
                pj.put("framesTracked", n)
                // 17 COCO keypoints (x, y, conf) — enables off-device replay
                val kpa = JSONArray()
                for (kp in person.keypoints) {
                    kpa.put(JSONArray(listOf(kp.x, kp.y, kp.v)))
                }
                pj.put("kp", kpa)
                personsJson.put(pj)
            }
        }

        val state = stateMachine.update(nowMs, userWalking, engageCandidate)
        val decision = riskScorer.evaluate(nowMs, state, signals)

        decision.alert?.let { haptic.fire(it.level, it.side, nowMs) }

        if (personsJson != null) {
            val frame = JSONObject()
            frame.put("ego", JSONObject()
                .put("valid", egoState.valid)
                .put("scale", egoState.scale)
                .put("tx", egoState.tx)
                .put("ty", egoState.ty)
                .put("conf", egoState.confidence)
                .put("flowMag", egoState.flowMag))
            frame.put("user", JSONObject()
                .put("walking", userWalking)
                .put("stepEnergy", stepDetector.stepEnergy)
                // raw gait signal + cadence so a StepDetector retune can be
                // validated offline (the prior logs only had the verdict).
                .put("accelMag", stepDetector.accelMag)
                .put("stepPps", stepDetector.pps)
                .put("headTurning", headTurning))
            frame.put("state", state.name)
            val alert = decision.alert
            frame.put("alert", if (alert == null) JSONObject.NULL else JSONObject()
                .put("level", alert.level.name)
                .put("side", alert.side.name)
                .put("id", alert.id))
            frame.put("persons", personsJson)
            recorder.write(frame)
        }

        val results = tracked.map { (id, person) ->
            val sc = decision.perPerson[id]
            PoseOverlay.Result(
                person = person,
                walkLabel = perWalk[id] ?: "…",
                stationary = signals.first { it.id == id }
                    .let { !it.stronglyWalking && !it.clearlyMoving },
                inCorridor = signals.first { it.id == id }.inCorridor,
                level = sc?.level ?: RiskScorer.Level.NONE
            )
        }
        val alertTxt = decision.alert?.let { "${it.level} ${it.side}" } ?: "—"
        val hud = PoseOverlay.Hud(
            state = state.name,
            userWalking = userWalking,
            egoScale = egoState.scale,
            egoConf = if (egoState.valid) egoState.confidence else 0f,
            alert = alertTxt
        )

        runOnUiThread { overlay.update(results, hud, w, h) }
    }

    /** Fixed-width downscaled luminance, 0..1, row-major. */
    private fun toGray(src: Bitmap): FloatArray {
        if (egoH == 0) egoH = (egoW * src.height.toFloat() / src.width).toInt().coerceAtLeast(1)
        val small = Bitmap.createScaledBitmap(src, egoW, egoH, true)
        val px = IntArray(egoW * egoH)
        small.getPixels(px, 0, egoW, 0, 0, egoW, egoH)
        if (small != src) small.recycle()
        if (grayBuf.size != px.size) grayBuf = FloatArray(px.size)
        for (i in px.indices) {
            val c = px[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            grayBuf[i] = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        }
        return grayBuf
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(code: Int, p: Array<out String>, r: IntArray) {
        super.onRequestPermissionsResult(code, p, r)
        if (code == 10 && r.firstOrNull() == PackageManager.PERMISSION_GRANTED) startCamera() else finish()
    }

    // ── recording / mode controls ───────────────────────────────────────────
    private fun toggleRec() {
        if (recorder.isRecording) {
            val f = recorder.stop()
            refreshRecLabel()
            if (f != null) shareFile(f)
        } else {
            val meta = JSONObject()
                .put("app", "AndroidPrototype")
                .put("model", modelChoice.name)
                .put("model_asset", modelChoice.asset)
                .put("fusion", fusion.name)
                .put("detector", detRes.name)
                .put("yolo_size", detRes.size)
                .put("b_walk_thresh", B_WALK_THRESH)
                .put("b_fast_gait_motion_thresh", WalkNet.FAST_GAIT_MOTION_THRESH)
                .put("b_gait_motion_thresh", WalkNet.GAIT_MOTION_THRESH)
                // which accelerometer the step detector actually bound to.
                // Field clips read userWalking≡false because the device lacked
                // TYPE_LINEAR_ACCELERATION; this records the fallback used.
                .put("step_sensor", stepDetector.sensorLabel)
            recorder.start(meta)
            refreshRecLabel()
        }
    }

    private fun cycleModel() {
        if (recorder.isRecording) return  // don't swap models mid-recording
        val values = Settings.Model.values()
        modelChoice = values[(modelChoice.ordinal + 1) % values.size]
        Settings.setModel(this, modelChoice)
        // rebuild WalkNet with the new asset; new instance, new buffers
        executor.execute {
            try { walkNet.close() } catch (_: Throwable) {}
            walkNet = WalkNet(this, modelChoice.asset)
        }
        refreshModeLabels()
    }

    private fun cycleFusion() {
        val values = Settings.Fusion.values()
        fusion = values[(fusion.ordinal + 1) % values.size]
        Settings.setFusion(this, fusion)
        refreshModeLabels()
    }

    private fun cycleDetector() {
        if (recorder.isRecording) return  // don't change input size mid-recording
        val values = Settings.Detector.values()
        detRes = values[(detRes.ordinal + 1) % values.size]
        Settings.setDetector(this, detRes)
        // Rebuild the YOLO session with the new resolution on the analyze thread
        // so it can never race a detect() in flight. Same pattern as cycleModel.
        val res = detRes
        executor.execute {
            try { detector.close() } catch (_: Throwable) {}
            detector = PoseDetector(this, res.size, res.asset)
        }
        refreshModeLabels()
    }

    private fun refreshModeLabels() {
        modelBtn.text = "model: ${modelChoice.label}"
        fusionBtn.text = "fusion: ${fusion.label}"
        resBtn.text = "res: ${detRes.label}"
        refreshRecLabel()
    }

    private fun refreshRecLabel() {
        recBtn.text = if (recorder.isRecording) "■ STOP" else "● REC"
    }

    private fun shareFile(f: File) {
        val uri: Uri = FileProvider.getUriForFile(
            this, "$packageName.fileprovider", f
        )
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "AndroidPrototype session ${f.name}")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Share AndroidPrototype session"))
    }

    override fun onDestroy() {
        super.onDestroy()
        if (recorder.isRecording) recorder.stop()
        executor.shutdown()
        detector.close()
        walkNet.close()
    }
}
