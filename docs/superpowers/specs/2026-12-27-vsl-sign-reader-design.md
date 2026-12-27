# VSL Live Fingerspelling Reader — Design Specification

**Date:** 2026-12-27  
**Author:** Solo student (*Trí tuệ nhân tạo với Python* — 60% Final Project, `"Tự đề xuất"`)  
**Target Deadline:** Wednesday, 2026-12-30 (~2.5-day sprint)  
**Project Directory:** `c:\Users\Hiura\Downloads\AIPython\vsl-sign-reader` (no Vietnamese accents or spaces)

---

## 1. Intent & Why

Build a fast, reliable **Vietnamese Sign Language (VSL) Live Fingerspelling Reader** that runs locally on a laptop front camera and deploys cleanly online to satisfy every technical requirement of the course rubric ([danh-muc-de-tai-do-an.md](file:///c:/Users/Hiura/Downloads/AIPython/AIPython/danh-muc-de-tai-do-an.md)).

- **Specific Target User (Registration Form Q1):** Hearing Vietnamese students, VSL beginners, and front-desk/service staff who need to read fingerspelled Vietnamese names, addresses, or short words from a signer using a standard laptop webcam.
- **Why AI is Needed (Registration Form Q3):** Hand shapes vary continuously across hand proportions, camera angles, finger curvature, and room lighting; hand-coded `if-else` angle thresholds break across users and backgrounds, whereas a learned classifier over normalized 3D hand landmarks generalizes robustly.
- **Course Rubric Strategy:**
  - Satisfy all **6 mandatory requirements** (avoiding the 6.0/10 grade cap): real AI model, decoupled FastAPI backend, usable UI, automated tests + numeric evaluation metrics, GitHub repo + runnable README, external deployment.
  - Earn **+0.3 bonus** (combining CV + LLM via optional Vietnamese accent restoration) and **+0.2 bonus** (clean Docker deployment on Hugging Face Spaces).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Recognize static **VSL base alphabet letters** (~22–24 classes matching the audited public VSL dataset) in real time (~30 FPS browser rendering, low-latency prediction).
- Assemble stable detected letters into words/phrases using a hold-to-commit stability timer and simple keyboard/button controls.
- Optionally restore Vietnamese diacritics and fix small fingerspelling typos via a free-tier LLM API (`Gemini` or `Groq`) with graceful raw-text fallback.
- Support **desktop training -> laptop inference -> Docker cloud deployment** via a compact, version-pinned model artifact (`vsl_model.joblib`).
- Produce rigorous, leak-free numerical evaluation metrics (Rubric Section C): 4-model comparison, raw vs. normalized + augmented ablation, confusion matrix, error analysis of top confused pairs, confidence threshold tuning, and inference latency.

### Non-Goals
- Dynamic/moving VSL word or sentence grammar (e.g., multi-frame LSTM/GRU, facial expressions, two-hand grammar).
- Recognizing moving Vietnamese tone/diacritic hand motions inside the vision model (handled cleanly by the optional LLM text restoration stage).
- Heavy frontend build pipelines (React/Vite/Webpack/Node).
- User authentication, database persistence, or saving/uploading user webcam recordings to the cloud.

### Anti-Goals (Failure Modes to Explicitly Prevent)
- **Data leakage:** Never mix frames from the same recording/source image across train and test splits; evaluate honestly on an unseen laptop front-camera test set.
- **Blind guessing:** Never force a low-confidence prediction onto the user; show `"Không chắc chắn"` when confidence falls below the tuned threshold.
- **Letter spamming (`AAAA`):** Never append a letter on every video frame; enforce hold-to-commit stability plus re-arm guard.
- **Demo fragility:** Never crash if the LLM API key is missing, rate-limited, or offline; always fall back cleanly to raw fingerspelled text.

---

## 3. Constraints

- **Team & Schedule:** Solo developer, **~2.5 days** (Sunday 2026-12-27 night -> Wednesday 2026-12-30).
- **Local Python Environment:** Windows 64-bit, `Python 3.14` installed locally; pin exact package versions (`mediapipe==1.5.0`, `scikit-learn==1.10.0`, `fastapi`, `uvicorn`, `opencv-python-headless` or `opencv-python`, `numpy`, `joblib`, `httpx`, `pydantic`, `pytest`) across desktop, laptop, and Docker (`python:3.14-slim`) so serialized `.joblib` models load with zero version drift.
- **MediaPipe API:** Must use the modern `mediapipe.tasks.python.vision.HandLandmarker` API (`.task` model file), NOT the removed `mp.solutions.hands` API.
- **Deployment Target:** Free **Hugging Face Spaces (Docker)** (2 vCPU, 16 GB RAM, port `7860`, automatic HTTPS required for browser `getUserMedia`). Must also run 100% locally at `http://localhost:7860` for Demo Day backup.
- **Privacy & Ethics:** Raw datasets, `.venv/`, `.env` secrets, and `.task` binary weights are excluded via `.gitignore`. Only synthetic/public reference samples or consented test captures appear in reports.

---

## 4. Approaches Considered & Selected

| Approach | Trade-offs | Decision |
|---|---|---|
| **A. MediaPipe Hand Landmarker (21 3D keypoints) + wrist/scale-normalized `scikit-learn`/MLP classifier + optional LLM Vietnamese cleanup** | Trains in <60s on desktop CPU; ~30 FPS on laptop; invariant to cluttered backgrounds/lighting; <5 MB artifact deploys effortlessly on free HF Spaces; natural fit for Buổi 4+5 + CV/LLM bonus. | **Selected** |
| **B. Fine-tuned YOLO (`yolo26n` from Buổi 6) on VSL bounding-box images** | Directly reuses Roboflow YOLO boxes, *but* slower to train/infer on laptop CPU, vulnerable to room background/skin-tone overfitting, and requires a heavy PyTorch/Ultralytics container for free deployment. | Rejected |
| **C. Transfer-learning CNN (MobileNetV2) on cropped hand images** | Requires GPU training, still sensitive to lighting/backgrounds, heavier deployment footprint, and less interpretable than skeleton landmarks. | Rejected |

---

## 5. System Architecture & Component Contracts

### 5.1. Data & Landmark Pipeline (`src/vsl/`)

1. **Public Training Dataset (`data/raw/`):**
   - Source: Public VSL static alphabet dataset from Roboflow Universe (e.g., HCMUT *Viet Nam Sign Language Detection*) or Kaggle VSL alphabet image set. Support both YOLO bounding-box format (`images/` + `labels/` + `data.yaml`) and folder-per-class format (`<class>/<image>.jpg`).
   - Audit script (`scripts/audit_dataset.py`) validates annotations, prints per-class counts, keeps valid static VSL alphabet classes present in the dataset (e.g., `A..Y` plus `Đ` if present; any non-alphabet/corrupt classes are logged and excluded), and generates `reports/pose_reference.png` (a visual grid showing 1 reference hand pose per class so the user signs the exact same VSL regional standard during laptop testing).
2. **Landmark Extraction (`src/vsl/landmarks.py`, `scripts/extract_landmarks.py`):**
   - Runs Python `HandLandmarker` (`RunningMode.IMAGE`, `num_hands=1`, `min_hand_detection_confidence=0.5`) on every training image. When YOLO bounding boxes are present, crops each hand with **20% margin and square 1:1 padding** before running MediaPipe so hand detection succeeds cleanly.
   - **Coordinate Space (Engineering Call):** Extracts MediaPipe's 3D metric **`hand_world_landmarks`** (`21×3` in meters) rather than 2D image-normalized `hand_landmarks`. This eliminates aspect-ratio distortion between tight square crops and 16:9 laptop webcams and makes in-plane rotation geometrically exact.
   - **Anti-Leakage `source_id` Extraction (Engineering Call):** Strips Roboflow offline-augmentation suffixes (e.g., `*.rf.<hash>`) from filenames when generating `source_id` so augmented copies of the same original photo always share one `source_id` and stay in the same CV fold.
   - Writes `data/processed/train_landmarks.csv` with columns: `label, source_id, x0, y0, z0, ..., x20, y20, z20`.
   - Logs exact detection rate (`detected / total` per class) so data quality is documented in the report.
3. **Canonical Feature Normalization (`normalize_landmarks(points)`):**
   - Input: `21` 3D world-landmark points `[(x_i, y_i, z_i)]`.
   - Step 1 (Translation invariance): subtract wrist (`point[0]`) from all 21 points.
   - Step 2 (Scale invariance): compute `scale = max_i sqrt(x_i^2 + y_i^2 + z_i^2)`; raise `ValueError` if `scale < 1e-6` or any coordinate is non-finite.
   - Step 3: divide all coordinates by `scale` -> return `np.ndarray` of shape `(63,)`, `dtype=np.float32`.
   - Also provide `raw_landmarks_vector(points)` (plain flattened 63 floats without wrist centering/scaling) strictly for the before/after ablation experiment.
4. **Training-Only Landmark Augmentation (`augment_landmarks`):**
   - Applied **only inside training folds** (never on validation/test folds; folds grouped by `source_id` so augmented copies never leak):
     - **Horizontal mirror (`x -> -x` around wrist):** makes the classifier invariant to webcam horizontal mirroring and left/right hand!
     - **2D in-plane rotation (`±15°` around z-axis):** handles tilted wrists/cameras.
     - **Gaussian jitter (`σ = 0.015`):** handles MediaPipe frame-to-frame landmark noise.
5. **Unseen Laptop Front-Camera Capture Tool (`scripts/collect_landmarks.py`):**
   - Local OpenCV + MediaPipe tool (`--output`, `--session-id`, `--samples-per-class`) that displays the target letter (and optional reference pose) and captures `~15–20` `hand_world_landmarks` frames per class from the laptop front camera across varied hand angles/distances, saving `data/test/laptop_test_landmarks.csv`.
   - **Default Policy:** Strictly held out for zero-shot cross-domain testing — never touched during training or hyperparameter selection.
   - **Optional Round-2 Calibration Hook (Engineering Call):** If zero-shot laptop evaluation exposes severe regional/camera domain gap, `train.py` optionally accepts `--extra-train-csv` from a **disjoint** recording session (different room/lighting & `session_id`) so a documented Round-1 vs. Round-2 improvement loop remains leak-free.

### 5.2. Model Training (`scripts/train.py`) & Held-Out Evaluation (`scripts/evaluate.py`)

Separated into two scripts so Block 2 exports a working production model before Block 4 records `laptop_test_landmarks.csv`, preserving a strict zero-leakage boundary (Engineering Call):

- **`scripts/train.py` (Public Dataset + Grouped 5-Fold CV Only):**
  - Compares 4 `scikit-learn` classifiers (Buổi 4 continuity) via `GroupKFold(n_splits=5)` grouped by `source_id`:
    1. `KNeighborsClassifier(n_neighbors=5, weights="distance")`
    2. `RandomForestClassifier(n_estimators=200, random_state=42)`
    3. `SVC(kernel="rbf", C=10.0, probability=True, random_state=42)`
    4. `MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42)`
  - Runs 3-stage **CV Ablation** on the winning model family: (1) Raw landmarks, (2) Wrist/L2-normalized landmarks, (3) Normalized + mirror/rotation/jitter augmentation.
  - Tunes/verifies `default_threshold` (`0.70` default, evaluated across `0.50, 0.60, 0.70, 0.80, 0.90`) strictly on **CV out-of-fold probabilities** (never on the laptop test set!) -> writes `reports/cv_model_comparison.csv`, `reports/cv_ablation.csv`, `reports/cv_threshold_curve.csv`.
  - Fits final best model (and the 3 ablation variants) on full public training data and exports:
    - `models/vsl_model.joblib`: `{ "model": estimator, "classes": list[str], "feature_version": "world_wrist_l2_v1", "default_threshold": float, "model_name": str, "sklearn_version": str, "cv_macro_f1": float }`.
    - `models/ablation_models.joblib`: `{ "raw": ..., "normalized": ..., "normalized_augmented": ... }` for clean held-out scoring in `evaluate.py`.
    - `models/labels.json`: human-readable class list and metadata.
- **`scripts/evaluate.py` (Strictly Held-Out Laptop Evaluation):**
  - Scores `models/vsl_model.joblib` and `models/ablation_models.joblib` on `data/test/laptop_test_landmarks.csv` (never seen during training).
  - Writes `reports/laptop_evaluation_summary.json` (Accuracy, Macro-F1, per-class F1, top-5 confused pairs, mean single-inference latency in ms), `reports/laptop_confusion_matrix.png`, `reports/laptop_ablation_comparison.csv`, and `reports/laptop_threshold_curve.csv`.

### 5.3. FastAPI Backend (`app/main.py`, `app/predictor.py`, `app/llm_formatter.py`)

- Runs on port `7860` (`uvicorn app.main:app --host 0.0.0.0 --port 7860`) — standard for both local demo and Hugging Face Spaces Docker.
- CORS enabled so decoupled clients can call the API freely.
- Endpoints:
  - `GET /health` -> `{"status": "ok", "model_loaded": bool, "model_name": str, "num_classes": int, "classes": list[str], "default_threshold": float, "llm_provider": "gemini" | "groq" | "fallback"}`
  - `POST /predict` -> Request: `{"landmarks": list[list[float]] (21x3 MediaPipe hand_world_landmarks in meters), "threshold": float | null (0.0–1.0)}`.
    - Returns HTTP `422` on malformed landmark counts or non-finite values.
    - Response: `{"letter": str | null, "uncertain": bool, "confidence": float, "threshold": float, "top3": [{"letter": str, "confidence": float}], "latency_ms": float}`.
    - When `confidence < threshold`: `uncertain = True`, `letter = None` (`top3` still included).
  - `POST /predict-image` -> Multipart upload (`file: UploadFile`, optional query/form `threshold: float`).
    - Decodes image with OpenCV, runs Python `HandLandmarker` and extracts `hand_world_landmarks[0]`, returns same prediction fields plus `"hand_detected": bool`. If no hand is found, returns `200` with `hand_detected: false, letter: null, uncertain: true, confidence: 0.0, top3: []`. Returns `400` on invalid/corrupt image file.
  - `POST /format-text` -> Request: `{"raw_text": str}`.
    - Response: `{"raw_text": str, "formatted_text": str, "used_llm": bool, "provider": "gemini" | "groq" | "fallback", "note": str | null}`.
    - Calls Gemini (`GEMINI_API_KEY`) if set, else Groq (`GROQ_API_KEY`) if set, using `httpx` with `8.0s` timeout and a constrained Vietnamese accent-restoration prompt.
    - On empty input, missing API key, network error, timeout, or non-200 response: never fails with 500 — returns `formatted_text = raw_text.strip()`, `used_llm = False`, `provider = "fallback"`, with a brief explanatory `note`.
  - `GET /` -> Serves the minimal static web UI (`static/index.html`) while keeping all API routes cleanly decoupled and documented at `/docs`.

### 5.4. Minimal HTML/JS UI (`static/index.html`, `static/app.js`, `static/style.css`)

- Zero build step (plain HTML5 + CSS + vanilla ES module JS).
- **Offline-Safe Browser MediaPipe (Engineering Call):** `scripts/setup_assets.py` (and the Dockerfile build) downloads `hand_landmarker.task` plus the `@mediapipe/tasks-vision` JS/WASM files locally into `static/vendor/mediapipe/` and `static/models/`, so `http://localhost:7860` works **100% offline** on Demo Day even with no classroom Wi-Fi (with CDN fallback if local vendor files are absent, and automatic server-side frame snapshot fallback to `POST /predict-image` if browser WASM fails).
- Uses `result.landmarks[0]` (2D image coordinates) to draw the live hand skeleton on the mirrored `<canvas>` at ~30 FPS, and sends **`result.worldLandmarks[0]`** (21×3 metric coordinates) to `POST /predict`, throttled to once every `150ms` with an in-flight lock (drops overlapping ticks if a request is still pending).
- **Hold-to-Commit Word Builder State Machine:**
  - Defaults: `holdMs = 800`, `confidenceThreshold = 0.70` (both adjustable via minimal UI sliders), `rearmNoHandMs = 400`, `sameLetterCooldownMs = 1200`.
  - While `uncertain === false` and `letter === candidate`: progress fills smoothly from `0%` to `100%`.
  - On reaching `100%`: appends `letter` to `rawText`, flashes visual confirmation, and locks that letter until either hand leaves frame for `>= 400ms`, a different letter is stably detected, or `1200ms` cooldown elapses.
  - On `uncertain === true` or no hand: resets candidate progress bar and displays `"Không chắc chắn"` or `"Không thấy bàn tay"`.
- **Controls & Shortcuts:** `Space` (button + Spacebar), `Backspace` (button + Backspace key), `Clear`, `Format Vietnamese` (calls `POST /format-text`), `Speak` (browser `window.speechSynthesis` `vi-VN`), plus a small **Image Upload Test** section calling `POST /predict-image` (works even without a webcam).

---

## 6. Deployment, Testing, and What's Left to the Builder

### Testing (`tests/`)
- `pytest` suite covering:
  - Landmark normalization invariance (translation, scaling, horizontal mirror, zero-scale / NaN rejection).
  - Augmentation determinism & non-mutation of original data.
  - Classifier inference wrapper (thresholding, `"uncertain"` state, top-3 ordering).
  - FastAPI endpoints via `TestClient`: `/health`, `/predict` (valid, low-confidence, malformed `422`), `/predict-image` (invalid image `400`, no-hand mock, valid hand mock), `/format-text` (fallback mode without API key, mocked LLM success, mocked LLM timeout).

### Deployment (`Dockerfile`, `README.md`)
- Single clean `Dockerfile` (`python:3.14-slim` + minimal system libs for OpenCV headless, `EXPOSE 7860`, downloads `hand_landmarker.task` at build time or bundles it, runs `uvicorn app.main:app --host 0.0.0.0 --port 7860`).
- Hugging Face Spaces Docker SDK metadata header in `README.md` (or dedicated Space repo sync) + full local Windows setup instructions (`python -m venv .venv`, `pip install -r requirements.txt`, `uvicorn ...`, `pytest`).

### 2.5-Day Execution Timeline (Dec 27 Night -> Dec 30)
- **Sprint Block 1 (Mon AM):** Project scaffold, dataset download & audit (`pose_reference.png`), Python landmark extraction.
- **Sprint Block 2 (Mon PM):** Normalization + augmentation + 4-model comparison + ablation + export `models/vsl_model.joblib`.
- **Sprint Block 3 (Tue AM):** FastAPI backend (`/health`, `/predict`, `/predict-image`, `/format-text`) + `pytest` suite.
- **Sprint Block 4 (Tue PM):** Minimal HTML/JS live webcam UI + hold-to-commit state machine + laptop front-camera test set capture + final evaluation report/charts.
- **Sprint Block 5 (Tue Night / Wed AM):** Dockerfile, GitHub push + README, Hugging Face Spaces live deploy, Demo Day local + live check, course registration/report summary.

### Left to the Builder
- Exact CSS styling details (keep minimal, high-contrast, clean layout).
- Choice of exact Gemini (`gemini-2.5-flash` / `gemini-2.0-flash`) or Groq (`llama-3.1-8b-instant`) free model name via environment variable with sensible default.
- Exact Roboflow/Kaggle download adapter details once the chosen dataset's directory format (YOLO txt vs. class folders) is inspected in Task 1.
