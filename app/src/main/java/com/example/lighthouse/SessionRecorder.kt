package com.example.lighthouse

import android.content.Context
import android.os.SystemClock
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Locale

/**
 * Records a per-frame trace of the whole pipeline (ego, IMU, state, per-person
 * A/L/B/fused, alert decision, raw COCO keypoints) to a JSONL file in
 * app-private external storage. The user starts/stops from the UI; at stop,
 * MainActivity hands the file to the system Share sheet (FileProvider).
 *
 *   - One JSON object per line. First line is the session meta.
 *   - Keypoints are included so the whole classifier can be replayed off-device
 *     against the same data with different thresholds, fusions, or models.
 *   - Thread model: start/stop run on the UI thread (synchronized); write()
 *     runs from the single CameraX analyze thread.
 */
class SessionRecorder(private val ctx: Context) {

    @Volatile private var writer: BufferedWriter? = null
    @Volatile private var currentFile: File? = null
    @Volatile private var startedAtMs: Long = 0L

    val isRecording: Boolean get() = writer != null
    val elapsedMs: Long
        get() = if (startedAtMs == 0L) 0L else SystemClock.elapsedRealtime() - startedAtMs

    /** Open a new session file and emit a meta line. Returns the file path. */
    @Synchronized
    fun start(meta: JSONObject): File {
        stop()  // defensive: close any previous session
        val dir = File(ctx.getExternalFilesDir(null), "sessions").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(System.currentTimeMillis())
        val f = File(dir, "session-$stamp.jsonl")
        val w = BufferedWriter(FileWriter(f, false))
        meta.put("type", "meta")
        meta.put("started_at", System.currentTimeMillis())
        w.write(meta.toString()); w.newLine(); w.flush()
        writer = w
        currentFile = f
        startedAtMs = SystemClock.elapsedRealtime()
        return f
    }

    /** Append one frame's record. No-op when not recording. */
    fun write(frame: JSONObject) {
        val w = writer ?: return
        try {
            frame.put("type", "frame")
            frame.put("t_ms", elapsedMs)
            w.write(frame.toString()); w.newLine()
        } catch (_: Throwable) {
            // a bad write must not crash the camera thread
        }
    }

    /** Close the session. Returns the file (or null if not recording). */
    @Synchronized
    fun stop(): File? {
        val w = writer ?: return null
        return try {
            w.flush(); w.close()
            currentFile
        } catch (_: Throwable) {
            currentFile
        } finally {
            writer = null
            currentFile = null
            startedAtMs = 0L
        }
    }
}
