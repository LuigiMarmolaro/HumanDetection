# LightHouse — Android Prototype

LightHouse is an on-device assistive app for blind and visually-impaired users.
It watches the scene through the phone camera and **vibrates when the user is
walking toward a person who is standing still in their path**. All perception
and decision-making run locally on the phone; there is no network permission and
no data leaves the device.

This package contains everything needed to **build and run the app**. Training
data, recorded field sessions, offline evaluation scripts, and the written
report are intentionally **not** included.

---

## 1. Requirements

| Tool | Version |
|------|---------|
| Android Studio | Ladybug (2024.2) or newer |
| JDK | 17 (bundled with recent Android Studio) |
| Android SDK | API 35 (compileSdk/targetSdk 35) |
| Min device | Android 7.0 (API 24) with a rear camera; a gyroscope + accelerometer are used when present |
| Gradle | Wrapper included (`./gradlew`); Android Gradle Plugin 8.7.3, Kotlin 2.0.21 |

The app pulls its dependencies (CameraX 1.4.1, ONNX Runtime 1.20.0,
AppCompat/Core-KTX) from Google + Maven Central on first build.

## 2. Build & run

1. **Create `local.properties`** in the project root (it is omitted on purpose —
   it points at *your* SDK). One line:

   ```properties
   sdk.dir=/absolute/path/to/your/Android/sdk
   ```

   (Opening the folder in Android Studio creates this automatically.)

2. **Build a debug APK:**

   ```bash
   ./gradlew assembleDebug
   # output: app/build/outputs/apk/debug/app-debug.apk
   ```

   Or open the folder in Android Studio and press **Run**.

3. **Grant the camera permission** when prompted. Point the rear camera ahead and
   walk toward a stationary person to feel the directional buzz.

Only two permissions are requested: **CAMERA** and **VIBRATE**. There is no
internet permission.

> **Build note:** the ONNX models in `assets/` must stay *uncompressed* in the
> APK so ONNX Runtime can memory-map them. This is already configured in
> `app/build.gradle.kts` (`androidResources { noCompress += "onnx" }`). Do not
> remove it.

## 3. Bundled models (`app/src/main/assets/`)

| File | Purpose |
|------|---------|
| `yolov8n-pose.onnx` | YOLOv8n-pose detector, 640×640 input (**RANGE**, default; ~10 m range) |
| `yolov8n-pose-320.onnx` | Same detector, 320×320 input (**FAST**, ~4× faster, short range) |
| `walk_model_real.onnx` | Learned gait classifier "B" (TinyTCN), retrained on real handheld clips (**default**) |
| `walk_model_kaggle.onnx` | Original Kaggle-trained gait model, kept for A/B comparison only |

The detector resolution and gait model are switchable at runtime (see HUD below)
and the choice is persisted across restarts (`Settings.kt`).

## 4. On-screen controls (debug HUD)

The camera screen shows a debug overlay (corridor band, person boxes, skeletons,
per-person movement label, status line) plus four developer chips:

- **REC** — start/stop a per-frame JSONL trace (raw keypoints + every signal +
  the final decision); on stop it opens the share sheet so a session can be sent
  off-device for offline replay.
- **Model** — swap the gait model (Real / Kaggle).
- **Fusion** — cycle how A and B combine (A, B, A∧B, A∨B). **Normal use is A∧B.**
- **Res** — swap detector resolution (640 / 320).

## 5. How it works (one frame at a time)

```
Camera frame (1280×720, latest-only)
  → rotate upright
  → YOLOv8n-pose  →  person boxes + COCO-17 keypoints
  → IoU tracker   →  stable per-person IDs
  → per-person signals:
       A  geometric residual    (WalkClassifier.kt)  — main safety authority
       B  learned gait pWalk     (WalkNet.kt)          — confirm-only
          + leg-motion guard      (WalkNet.kt)          — see §6
       loom / approach            (LoomTracker.kt)
       lateral residual           (BoxStabilityTracker.kt)
       corridor membership        (CollisionCorridor.kt)
  → user context from IMU:
       step detection             (StepDetector.kt)
       head-turn detection        (GyroMonitor.kt)
  → ego-motion compensation       (EgoMotion.kt)  — cancels the user's own motion
  → stationary fusion             (MainActivity.kt)
  → state machine CRUISE/AWARE/ENGAGED (StateMachine.kt)
  → risk scoring                  (RiskScorer.kt)
  → directional haptics           (HapticController.kt)
  → debug overlay                 (PoseOverlay.kt)
```

## 6. Safety design (read before changing the fusion)

The core rule, in `MainActivity`:

```kotlin
stationary = !stronglyWalking && !clearlyMoving   // "obstacle" is the DEFAULT
```

The system never tries to prove a person is stationary — it requires positive
evidence that they are **moving** before it will drop them from the obstacle
category. A stationary person wrongly called "walking" silences the alert that
matters (a possible collision); a false alarm is merely a nuisance. All fusion
logic is biased toward the nuisance side.

Default fusion is **A∧B**:

```kotlin
aSideWalking = aWalking || loomMoving                       // A (geometric) or loom-while-still
bSideWalking = pWalk >= 0.80 && hasGaitMotion(id)           // B confident AND legs visibly move
bFastWalking = hasFastGaitMotion(id)                        // fast leg-motion (8-frame) confirm
stronglyWalking (A∧B) = aSideWalking && (bSideWalking || bFastWalking)
```

- **A is the authority; B can only *confirm* a walk, never create one.** A wrong
  B can only make the system *more* cautious (more alerts), which is the safe
  direction.
- **Leg-motion guard** (`hasGaitMotion` / `hasFastGaitMotion` in `WalkNet.kt`): a
  transparent, non-neural check that the lower-body keypoints (hips, knees,
  ankles) actually oscillate over time, measured in hip-relative coordinates so
  camera translation and box growth cancel. A static person with a spuriously
  high `pWalk` is blocked because their legs do not move.
- **B-side backstop on loom:** the `loomMoving` cue cannot suppress an alert on
  its own — it must be corroborated by the B-side. A stationary person whose box
  merely wobbles cannot silence its alert.

The field-traced gait model was non-discriminative (it scored some standers as
"walking"), which is exactly why B is held in a confirm-only role and the confirm
threshold sits high (0.80). Do **not** promote B to an independent suppressor
(B-only / A∨B) until it is validated on real head-worn footage.

## 7. Source map (`app/src/main/java/com/example/lighthouse/`)

| File | Responsibility |
|------|----------------|
| `MainActivity.kt` | Camera pipeline, sensor lifecycle, signal fusion, overlay/HUD updates |
| `PoseDetector.kt` | YOLOv8n-pose ONNX inference and output parsing |
| `Tracker.kt` | Stable short-term person IDs (IoU tracker) |
| `WalkClassifier.kt` | Signal A: ego-compensated walking evidence from box residuals |
| `WalkNet.kt` | Signal B: learned gait probability + leg-motion guard |
| `EgoMotion.kt` | Sparse optical flow + global ego-motion (scale + translation) |
| `StepDetector.kt` | User-walking detection from accelerometer (linear-accel with raw fallback) |
| `GyroMonitor.kt` | Head-turn detection from gyroscope |
| `BoxStabilityTracker.kt` | Lateral residual motion evidence (`clearlyMoving`) |
| `LoomTracker.kt` | Box-height growth/shrink: approach + moving-while-user-still |
| `CollisionCorridor.kt` | Forward-path geometry test |
| `StateMachine.kt` | CRUISE / AWARE / ENGAGED context model |
| `RiskScorer.kt` | Risk fusion, alert level + side, per-ID rate limiting |
| `HapticController.kt` | Directional vibration patterns |
| `PoseOverlay.kt` | Debug visualization + status HUD |
| `SessionRecorder.kt` | Per-frame JSONL trace recorder (REC button) |
| `Settings.kt` | Persisted model / fusion / detector choices |

## 8. What is intentionally excluded from this package

- **Training data** (`training_data/`) and the **logged real-session traces** /
  recorded videos used for evaluation.
- **Offline tools** (training + evaluation/replay scripts) and **model run logs**.
- **The written report** and slide deck.
- `local.properties` (machine-specific SDK path — create your own, see §2).
- Build output (`app/build/`, `.gradle/`) and IDE files (`.idea/`).

This folder is the minimal, self-contained set required to compile and run the
app.
