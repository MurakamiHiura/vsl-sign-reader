/**
 * Main frontend controller for the VSL Sign Reader web interface.
 *
 * Big picture (how live webcam reading works end-to-end):
 *   1. On page load, `loadHealth()` calls `GET /health` to check whether the
 *      trained model and Gemini/Groq LLM are ready, updating the top status badges.
 *   2. When the user clicks "Bật Camera", `startCamera()` requests the webcam
 *      (front camera on phones via `facingMode: "user"`) and loads MediaPipe
 *      HandLandmarker in 3 resilient tiers:
 *        - Tier 1 ("local"): offline files in `/static/vendor/mediapipe/`
 *        - Tier 2 ("cdn"): public jsDelivr + Google Storage CDN
 *        - Tier 3 ("snapshot"): sends JPEG frames to server `POST /predict-image`
 *   3. Every animation frame (`tickFrame`), MediaPipe finds the 21 hand joints,
 *      `drawMirroredFrameAndSkeleton()` draws the mirrored selfie feed + green
 *      hand skeleton, and `sendLandmarksPrediction()` posts the 21x3 3D world
 *      landmarks to `POST /predict` (~6–7 times/second).
 *   4. `wordBuilder.update(...)` turns steady holds into committed letters in
 *      the "Văn bản thô" box.
 *   5. Clicking "Thêm dấu tiếng Việt" calls `POST /format-text`; clicking
 *      "Đọc to" uses the browser's built-in Vietnamese Web Speech API.
 */
import { WordBuilder } from "./word_builder.js";

// Throttle limits so we don't flood the backend with unnecessary HTTP requests.
const PREDICT_INTERVAL_MS = 150;   // Send landmarks to /predict at most every 150 ms
const SNAPSHOT_INTERVAL_MS = 350;  // Send JPEG snapshots to /predict-image every 350 ms
const SNAPSHOT_MAX_WIDTH = 640;    // Resize fallback snapshots to keep uploads small
const COMMIT_FLASH_MS = 450;       // Briefly highlight a newly committed letter in green

// Tier 1 (Offline-first): local MediaPipe assets downloaded by scripts/setup_assets.py
const LOCAL_BUNDLE_URL = "/static/vendor/mediapipe/vision_bundle.mjs";
const LOCAL_WASM_URL = "/static/vendor/mediapipe/wasm";
const LOCAL_MODEL_URL = "/static/models/hand_landmarker.task";

// Tier 2 (Online fallback): public CDN URLs if local assets were not downloaded
const CDN_BUNDLE_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
const CDN_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const CDN_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Standard 21-edge MediaPipe HandLandmarker skeleton connections (pairs of joint IDs 0..20).
const HAND_CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [0, 17],
  [5, 9],
  [9, 13],
  [13, 17],
  [9, 10],
  [10, 11],
  [11, 12],
  [13, 14],
  [14, 15],
  [15, 16],
  [17, 18],
  [18, 19],
  [19, 20],
];

// Joint indices for the 5 fingertips (thumb=4, index=8, middle=12, ring=16, pinky=20),
// drawn in cyan so finger poses stand out clearly on the canvas overlay.
const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

// Cache references to every interactive HTML element once at startup.
const dom = {
  apiStatusBadge: document.getElementById("api-status-badge"),
  modelInfoBadge: document.getElementById("model-info-badge"),
  llmInfoBadge: document.getElementById("llm-info-badge"),
  modelWarning: document.getElementById("model-warning"),

  video: document.getElementById("webcam"),
  canvas: document.getElementById("overlay"),
  cameraPlaceholder: document.getElementById("camera-placeholder"),
  btnToggleCamera: document.getElementById("btn-toggle-camera"),
  trackingMode: document.getElementById("tracking-mode"),
  latencyBadge: document.getElementById("latency-badge"),
  cameraError: document.getElementById("camera-error"),

  predictedLetter: document.getElementById("predicted-letter"),
  confidenceValue: document.getElementById("confidence-value"),
  holdStatus: document.getElementById("hold-status"),
  holdProgressLabel: document.getElementById("hold-progress-label"),
  holdProgressbar: document.getElementById("hold-progressbar"),
  holdProgressFill: document.getElementById("hold-progress-fill"),
  top3List: document.getElementById("top3-list"),

  thresholdSlider: document.getElementById("threshold-slider"),
  thresholdValue: document.getElementById("threshold-value"),
  holdMsSlider: document.getElementById("hold-ms-slider"),
  holdMsValue: document.getElementById("hold-ms-value"),

  rawText: document.getElementById("raw-text"),
  formattedText: document.getElementById("formatted-text"),
  llmSourceBadge: document.getElementById("llm-source-badge"),
  formatNote: document.getElementById("format-note"),

  btnSpace: document.getElementById("btn-space"),
  btnBackspace: document.getElementById("btn-backspace"),
  btnClear: document.getElementById("btn-clear"),
  btnFormat: document.getElementById("btn-format"),
  btnSpeak: document.getElementById("btn-speak"),

  imageUpload: document.getElementById("image-upload"),
  btnPredictImage: document.getElementById("btn-predict-image"),
  uploadPreview: document.getElementById("upload-preview"),
  uploadResult: document.getElementById("upload-result"),
};

// 2D drawing context for the visible camera canvas, plus an offscreen canvas
// used only when compressing frames in "Server Snapshot" fallback mode.
const ctx = dom.canvas.getContext("2d");
const snapshotCanvas = document.createElement("canvas");
const snapshotCtx = snapshotCanvas.getContext("2d");

// Instantiate the Hold-to-Commit state machine from word_builder.js.
const wordBuilder = new WordBuilder({
  holdMs: Number(dom.holdMsSlider.value) || 800,
  rearmNoHandMs: 400,
  sameLetterCooldownMs: 1200,
});

// Centralized mutable runtime state for the camera session and API calls.
const state = {
  threshold: Number(dom.thresholdSlider.value) || 0.7,
  modelLoaded: true,
  stream: null,
  running: false,
  starting: false,
  rafId: null,
  sessionEpoch: 0, // Incremented on start/stop to ignore stale responses from old sessions

  handLandmarker: null,
  trackingMode: "none", // "none" | "local" | "cdn" | "snapshot"
  lastVideoTime: -1,
  lastVideoTimestampMs: -1,
  lastLandmarks2d: null,
  handCurrentlyDetected: false,
  handEpoch: 0, // Incremented whenever the hand disappears to discard late API replies

  inFlight: false,
  lastRequestMs: 0,
  commitFlashUntilMs: 0,
  lastCommittedLetter: null,
  uploadPreviewUrl: null,

  latestPrediction: createEmptyPrediction(),
};

/**
 * Return a blank "no hand detected" prediction object used for resets.
 */
function createEmptyPrediction() {
  return {
    handDetected: false,
    letter: null,
    uncertain: true,
    confidence: 0,
    top3: [],
    latencyMs: null,
  };
}

/**
 * Update a status pill's text and color theme (`neutral`, `ok`, `warn`, `error`).
 */
function setBadge(el, text, variant = "neutral") {
  el.textContent = text;
  el.className = `badge badge-${variant}`;
}

/**
 * Convert backend LLM provider codes (`"gemini"`, `"groq"`, `"fallback"`) into display labels.
 */
function formatProviderLabel(provider) {
  if (provider === "gemini") return "Gemini";
  if (provider === "groq") return "Groq";
  return "Fallback";
}

/**
 * Format a probability in [0, 1] as a whole percentage string (e.g. `0.918` -> `"92%"`).
 */
function formatPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "0%";
  return `${Math.round(Math.max(0, Math.min(1, numeric)) * 100)}%`;
}

/**
 * Clamp and apply a new confidence threshold to both `state` and the slider UI.
 */
function setThreshold(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return;
  const clamped = Math.max(0.3, Math.min(0.98, parsed));
  state.threshold = clamped;
  dom.thresholdSlider.value = clamped.toFixed(2);
  dom.thresholdValue.textContent = clamped.toFixed(2);
}

/**
 * Write `text` into the editable raw-text textarea only when it actually changed
 * (avoids resetting the user's typing cursor position on every animation frame).
 */
function syncRawTextDisplay(text) {
  if (dom.rawText.value !== text) {
    dom.rawText.value = text;
  }
}

/**
 * Render the Top-3 candidate bars (letter + horizontal fill bar + percentage).
 */
function renderTop3(top3) {
  dom.top3List.textContent = "";
  if (!Array.isArray(top3) || top3.length === 0) {
    const empty = document.createElement("li");
    empty.className = "top3-empty";
    empty.textContent = "Chưa có dữ liệu dự đoán";
    dom.top3List.appendChild(empty);
    return;
  }

  for (const item of top3.slice(0, 3)) {
    const li = document.createElement("li");
    li.className = "top3-item";

    const letterEl = document.createElement("span");
    letterEl.className = "top3-letter";
    letterEl.textContent = item.letter ?? "?";

    const track = document.createElement("div");
    track.className = "top3-bar-track";

    const fill = document.createElement("div");
    fill.className = "top3-bar-fill";
    const pct = Math.max(0, Math.min(1, Number(item.confidence) || 0)) * 100;
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);

    const scoreEl = document.createElement("span");
    scoreEl.className = "top3-score";
    scoreEl.textContent = formatPercent(item.confidence);

    li.append(letterEl, track, scoreEl);
    dom.top3List.appendChild(li);
  }
}

/**
 * Refresh the entire right-hand readout panel (big letter box, confidence %,
 * Hold-to-Commit progress bar, status line, raw text, Top-3 list, and latency).
 */
function renderPredictionUI(prediction, wbState, nowMs) {
  const isFlashing = nowMs < state.commitFlashUntilMs;

  if (isFlashing && state.lastCommittedLetter) {
    dom.predictedLetter.textContent = state.lastCommittedLetter;
    dom.predictedLetter.className = "letter-display state-committed";
  } else if (!state.modelLoaded && prediction.handDetected) {
    dom.predictedLetter.textContent = "!";
    dom.predictedLetter.className = "letter-display state-uncertain";
  } else if (!prediction.handDetected) {
    dom.predictedLetter.textContent = "–";
    dom.predictedLetter.className = "letter-display state-idle";
  } else if (prediction.uncertain || !prediction.letter) {
    dom.predictedLetter.textContent = "?";
    dom.predictedLetter.className = "letter-display state-uncertain";
  } else {
    dom.predictedLetter.textContent = prediction.letter;
    dom.predictedLetter.className = "letter-display state-confident";
  }

  dom.confidenceValue.textContent = formatPercent(prediction.confidence);

  const progress = isFlashing ? 1 : Math.max(0, Math.min(1, wbState.progress));
  const pct = Math.round(progress * 100);
  dom.holdProgressFill.style.width = `${pct}%`;
  dom.holdProgressFill.classList.toggle("committed", isFlashing);
  dom.holdProgressLabel.textContent = `${pct}%`;
  dom.holdProgressbar.setAttribute("aria-valuenow", String(pct));

  if (!state.modelLoaded && state.running) {
    dom.holdStatus.textContent = "Chưa tải mô hình nhận diện";
  } else if (isFlashing && state.lastCommittedLetter) {
    dom.holdStatus.textContent = `Đã chốt: ${state.lastCommittedLetter}`;
  } else {
    dom.holdStatus.textContent = wbState.statusText;
  }

  syncRawTextDisplay(wbState.rawText);
  renderTop3(prediction.top3);

  if (Number.isFinite(prediction.latencyMs)) {
    dom.latencyBadge.textContent = `${Math.round(prediction.latencyMs)} ms`;
  }
}

/**
 * Show or hide the inline red error message directly below the camera panel.
 */
function showCameraError(message) {
  if (!message) {
    dom.cameraError.hidden = true;
    dom.cameraError.textContent = "";
    return;
  }
  dom.cameraError.textContent = message;
  dom.cameraError.hidden = false;
}

/**
 * Update the "Theo dõi" badge to show which MediaPipe tracking tier is active.
 */
function setTrackingBadge(mode) {
  if (mode === "local") {
    setBadge(dom.trackingMode, "MediaPipe cục bộ", "ok");
  } else if (mode === "cdn") {
    setBadge(dom.trackingMode, "CDN", "warn");
  } else if (mode === "snapshot") {
    setBadge(dom.trackingMode, "Server Snapshot", "warn");
  } else {
    setBadge(dom.trackingMode, "Chưa bật", "neutral");
  }
}

/**
 * Poll `GET /health` at startup (with up to 3 automatic retries for cold starts)
 * to populate API, Model, LLM badges and sync the model's default threshold.
 */
async function loadHealth(attempt = 1) {
  try {
    const res = await fetch("/health", { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();

    if (
      typeof data.default_threshold === "number" &&
      Number.isFinite(data.default_threshold)
    ) {
      setThreshold(data.default_threshold);
    }

    const llmLabel = formatProviderLabel(data.llm_provider);
    setBadge(
      dom.llmInfoBadge,
      `LLM: ${llmLabel}`,
      data.llm_provider === "fallback" ? "neutral" : "ok"
    );

    if (data.model_loaded) {
      state.modelLoaded = true;
      dom.modelWarning.hidden = true;
      setBadge(dom.apiStatusBadge, "API sẵn sàng", "ok");
      const name = data.model_name || "unknown";
      const count = Number.isFinite(data.num_classes) ? data.num_classes : 0;
      setBadge(dom.modelInfoBadge, `${name} (${count} lớp)`, "ok");
    } else {
      state.modelLoaded = false;
      dom.modelWarning.hidden = false;
      setBadge(dom.apiStatusBadge, "Chưa tải model", "warn");
      setBadge(dom.modelInfoBadge, "Model: chưa có", "warn");
    }
  } catch (err) {
    console.warn("Không thể kiểm tra /health:", err);
    if (attempt < 3) {
      setBadge(dom.apiStatusBadge, "Đang kết nối lại API...", "warn");
      window.setTimeout(() => {
        void loadHealth(attempt + 1);
      }, 2000);
      return;
    }
    setBadge(dom.apiStatusBadge, "Mất kết nối API", "error");
    setBadge(dom.modelInfoBadge, "Chưa rõ model", "neutral");
    setBadge(dom.llmInfoBadge, "Chưa rõ LLM", "neutral");
  }
}

/**
 * Dynamically import MediaPipe Tasks Vision and initialize a HandLandmarker
 * in VIDEO mode, trying GPU acceleration first and falling back to CPU.
 */
async function createLandmarkerWithSource(bundleUrl, wasmUrl, modelUrl) {
  const mp = await import(bundleUrl);
  const absoluteWasmUrl = wasmUrl.startsWith("http")
    ? wasmUrl
    : new URL(wasmUrl, window.location.origin).href;
  const absoluteModelUrl = modelUrl.startsWith("http")
    ? modelUrl
    : new URL(modelUrl, window.location.origin).href;

  const vision = await mp.FilesetResolver.forVisionTasks(absoluteWasmUrl);
  const delegates = ["GPU", "CPU"];
  let lastError = null;

  for (const delegate of delegates) {
    try {
      return await mp.HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: absoluteModelUrl,
          delegate,
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    } catch (err) {
      lastError = err;
      console.warn(`Khởi tạo HandLandmarker (${delegate}) thất bại:`, err);
    }
  }

  throw lastError ?? new Error("Không thể khởi tạo HandLandmarker");
}

/**
 * Select the best available hand-tracking backend once per page session:
 *   1. Offline local MediaPipe (`/static/vendor/mediapipe`)
 *   2. Public MediaPipe CDN
 *   3. Server Snapshot fallback (`POST /predict-image`)
 */
async function ensureTrackingMode() {
  if (state.trackingMode !== "none") {
    return;
  }

  setBadge(dom.trackingMode, "Đang tải...", "neutral");

  try {
    state.handLandmarker = await createLandmarkerWithSource(
      LOCAL_BUNDLE_URL,
      LOCAL_WASM_URL,
      LOCAL_MODEL_URL
    );
    state.trackingMode = "local";
    setTrackingBadge("local");
    return;
  } catch (err) {
    console.warn("MediaPipe cục bộ lỗi, chuyển sang fallback CDN:", err);
  }

  try {
    state.handLandmarker = await createLandmarkerWithSource(
      CDN_BUNDLE_URL,
      CDN_WASM_URL,
      CDN_MODEL_URL
    );
    state.trackingMode = "cdn";
    setTrackingBadge("cdn");
    return;
  } catch (err) {
    console.warn("MediaPipe CDN lỗi, chuyển sang chế độ Server Snapshot:", err);
  }

  state.handLandmarker = null;
  state.trackingMode = "snapshot";
  setTrackingBadge("snapshot");
}

/**
 * Draw the horizontally mirrored webcam frame plus the 21-joint hand skeleton.
 * Color coding: amber = wrist (joint 0), cyan = 5 fingertips, white = knuckles,
 * green lines = finger bones.
 */
function drawMirroredFrameAndSkeleton(landmarks2d) {
  const width = dom.canvas.width;
  const height = dom.canvas.height;
  if (!width || !height) return;

  ctx.save();
  ctx.clearRect(0, 0, width, height);
  // Mirror horizontally; result.landmarks[0] matches unmirrored video coordinates,
  // so drawing inside the same transform aligns the skeleton exactly with the mirrored hand.
  ctx.translate(width, 0);
  ctx.scale(-1, 1);

  if (dom.video.readyState >= 2) {
    ctx.drawImage(dom.video, 0, 0, width, height);
  }

  if (Array.isArray(landmarks2d) && landmarks2d.length === 21) {
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Draw dark outline first so green skeleton lines remain readable over bright backgrounds.
    ctx.strokeStyle = "rgba(15, 23, 42, 0.72)";
    ctx.lineWidth = 6;
    ctx.beginPath();
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = landmarks2d[startIdx];
      const b = landmarks2d[endIdx];
      ctx.moveTo(a.x * width, a.y * height);
      ctx.lineTo(b.x * width, b.y * height);
    }
    ctx.stroke();

    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = landmarks2d[startIdx];
      const b = landmarks2d[endIdx];
      ctx.moveTo(a.x * width, a.y * height);
      ctx.lineTo(b.x * width, b.y * height);
    }
    ctx.stroke();

    // Draw circular markers at each of the 21 detected hand joints.
    for (let i = 0; i < landmarks2d.length; i += 1) {
      const pt = landmarks2d[i];
      const x = pt.x * width;
      const y = pt.y * height;
      const radius = i === 0 ? 7 : FINGERTIP_INDICES.has(i) ? 6 : 4.5;

      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle =
        i === 0 ? "#f59e0b" : FINGERTIP_INDICES.has(i) ? "#38bdf8" : "#ffffff";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#0f172a";
      ctx.stroke();
    }
  }

  ctx.restore();
}

/**
 * Check if an HTTP 503 error detail specifically means the classifier `.joblib` is missing.
 */
function isClassifierUnavailableDetail(detail) {
  return (
    typeof detail === "string" &&
    detail.trim().toLowerCase() === "model is not loaded"
  );
}

/**
 * Reset `state.latestPrediction` to uncertain (e.g. after a transient network error).
 */
function resetLatestPredictionUncertain(handDetected) {
  state.latestPrediction = {
    handDetected,
    letter: null,
    uncertain: true,
    confidence: 0,
    top3: [],
    latencyMs: null,
  };
}

/**
 * Switch the UI into "no model loaded" warning mode so we stop polling `/predict`.
 */
function handleModelUnavailable() {
  state.modelLoaded = false;
  dom.modelWarning.hidden = false;
  setBadge(dom.apiStatusBadge, "Chưa tải model", "warn");
  setBadge(dom.modelInfoBadge, "Model: chưa có", "warn");
  resetLatestPredictionUncertain(state.handCurrentlyDetected);
}

/**
 * Send 21x3 MediaPipe world landmarks to `POST /predict` (throttled to ~150 ms).
 * Uses `epoch` and `handEpoch` guards to discard stale replies if the camera
 * stopped or the hand left the frame while the HTTP request was in flight.
 */
async function sendLandmarksPrediction(worldLandmarks, epoch, handEpoch, nowMs) {
  if (state.inFlight || !state.modelLoaded) return;
  if (nowMs - state.lastRequestMs < PREDICT_INTERVAL_MS) return;

  state.inFlight = true;
  state.lastRequestMs = nowMs;

  const payload = {
    landmarks: worldLandmarks.map((pt) => [pt.x, pt.y, pt.z]),
    threshold: state.threshold,
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (epoch !== state.sessionEpoch || !state.running) return;

    if (res.status === 503) {
      const errBody = await res.json().catch(() => null);
      if (epoch !== state.sessionEpoch || !state.running) return;
      const detail =
        errBody && typeof errBody.detail === "string" ? errBody.detail : "";
      if (isClassifierUnavailableDetail(detail)) {
        handleModelUnavailable();
      } else {
        console.warn(`POST /predict trả về HTTP 503: ${detail || "unknown"}`);
        if (handEpoch === state.handEpoch) {
          resetLatestPredictionUncertain(state.handCurrentlyDetected);
        }
      }
      return;
    }
    if (!res.ok) {
      console.warn(`POST /predict trả về HTTP ${res.status}`);
      if (handEpoch === state.handEpoch) {
        resetLatestPredictionUncertain(state.handCurrentlyDetected);
      }
      return;
    }

    const data = await res.json();
    if (epoch !== state.sessionEpoch || !state.running) return;
    if (!state.handCurrentlyDetected || handEpoch !== state.handEpoch) return;

    state.latestPrediction = {
      handDetected: true,
      letter: data.letter ?? null,
      uncertain: Boolean(data.uncertain),
      confidence: Number(data.confidence) || 0,
      top3: Array.isArray(data.top3) ? data.top3 : [],
      latencyMs: Number(data.latency_ms),
    };
  } catch (err) {
    if (epoch === state.sessionEpoch && state.running) {
      console.warn("Lỗi gọi POST /predict:", err);
      if (handEpoch === state.handEpoch) {
        resetLatestPredictionUncertain(state.handCurrentlyDetected);
      }
    }
  } finally {
    if (epoch === state.sessionEpoch) {
      state.inFlight = false;
    }
  }
}

/**
 * Capture the current webcam frame into a compressed JPEG Blob (max width 640 px).
 * Used only in Tier 3 ("Server Snapshot") when in-browser MediaPipe cannot load.
 */
function captureSnapshotBlob() {
  return new Promise((resolve) => {
    const vw = dom.video.videoWidth;
    const vh = dom.video.videoHeight;
    if (!vw || !vh) {
      resolve(null);
      return;
    }
    const scale = Math.min(1, SNAPSHOT_MAX_WIDTH / vw);
    snapshotCanvas.width = Math.max(1, Math.round(vw * scale));
    snapshotCanvas.height = Math.max(1, Math.round(vh * scale));
    snapshotCtx.drawImage(
      dom.video,
      0,
      0,
      snapshotCanvas.width,
      snapshotCanvas.height
    );
    snapshotCanvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.8);
  });
}

/**
 * Tier-3 fallback: upload a JPEG snapshot of the webcam frame to `POST /predict-image`
 * every 350 ms when browser-side MediaPipe WASM is unavailable.
 */
async function sendSnapshotPrediction(epoch, nowMs) {
  if (state.inFlight || !state.modelLoaded) return;
  if (nowMs - state.lastRequestMs < SNAPSHOT_INTERVAL_MS) return;

  state.inFlight = true;
  state.lastRequestMs = nowMs;

  try {
    const blob = await captureSnapshotBlob();
    if (!blob || epoch !== state.sessionEpoch || !state.running) return;

    const formData = new FormData();
    formData.append("file", blob, "frame.jpg");

    const url = `/predict-image?threshold=${encodeURIComponent(
      state.threshold.toFixed(2)
    )}`;
    const res = await fetch(url, { method: "POST", body: formData });

    if (epoch !== state.sessionEpoch || !state.running) return;

    if (res.status === 503) {
      const errBody = await res.json().catch(() => null);
      if (epoch !== state.sessionEpoch || !state.running) return;
      const detail =
        errBody && typeof errBody.detail === "string" ? errBody.detail : "";
      if (isClassifierUnavailableDetail(detail)) {
        handleModelUnavailable();
      } else {
        console.warn(
          `POST /predict-image trả về HTTP 503: ${detail || "unknown"}`
        );
        state.handCurrentlyDetected = false;
        resetLatestPredictionUncertain(false);
        showCameraError(
          detail
            ? `Chế độ Server Snapshot không khả dụng: ${detail}`
            : "Chế độ Server Snapshot tạm thời không khả dụng (HTTP 503)."
        );
      }
      return;
    }
    if (!res.ok) {
      console.warn(`POST /predict-image trả về HTTP ${res.status}`);
      state.handCurrentlyDetected = false;
      resetLatestPredictionUncertain(false);
      return;
    }

    const data = await res.json();
    if (epoch !== state.sessionEpoch || !state.running) return;
    showCameraError("");
    const detected = Boolean(data.hand_detected);
    state.handCurrentlyDetected = detected;
    state.latestPrediction = {
      handDetected: detected,
      letter: detected ? data.letter ?? null : null,
      uncertain: detected ? Boolean(data.uncertain) : true,
      confidence: detected ? Number(data.confidence) || 0 : 0,
      top3: detected && Array.isArray(data.top3) ? data.top3 : [],
      latencyMs: Number(data.latency_ms),
    };
  } catch (err) {
    if (epoch === state.sessionEpoch && state.running) {
      console.warn("Lỗi gọi POST /predict-image:", err);
      state.handCurrentlyDetected = false;
      resetLatestPredictionUncertain(false);
    }
  } finally {
    if (epoch === state.sessionEpoch) {
      state.inFlight = false;
    }
  }
}

/**
 * Main `requestAnimationFrame` loop running while the camera is active:
 *   1. Match canvas resolution to the live video stream.
 *   2. Run MediaPipe `detectForVideo()` on each new video frame (or snapshot fallback).
 *   3. Draw the mirrored frame and 21-point hand skeleton onto `<canvas>`.
 *   4. Advance the Hold-to-Commit `wordBuilder` state machine and update the UI.
 */
function tickFrame(epoch) {
  if (!state.running || epoch !== state.sessionEpoch) return;

  const nowMs = performance.now();

  if (dom.video.readyState >= 2) {
    if (
      dom.canvas.width !== dom.video.videoWidth ||
      dom.canvas.height !== dom.video.videoHeight
    ) {
      dom.canvas.width = dom.video.videoWidth;
      dom.canvas.height = dom.video.videoHeight;
    }

    if (state.handLandmarker && state.trackingMode !== "snapshot") {
      if (dom.video.currentTime !== state.lastVideoTime) {
        state.lastVideoTime = dom.video.currentTime;
        // MediaPipe VIDEO mode requires strictly increasing timestamps in ms.
        const tsMs = Math.max(nowMs, state.lastVideoTimestampMs + 1);
        state.lastVideoTimestampMs = tsMs;

        try {
          const result = state.handLandmarker.detectForVideo(dom.video, tsMs);
          const landmarks2d = result?.landmarks?.[0] ?? null;
          const worldLandmarks = result?.worldLandmarks?.[0] ?? null;

          state.lastLandmarks2d = landmarks2d;
          const detected =
            Array.isArray(landmarks2d) &&
            landmarks2d.length === 21 &&
            Array.isArray(worldLandmarks) &&
            worldLandmarks.length === 21;

          if (detected) {
            state.handCurrentlyDetected = true;
            void sendLandmarksPrediction(worldLandmarks, epoch, state.handEpoch, nowMs);
          } else {
            if (state.handCurrentlyDetected) {
              state.handEpoch += 1;
            }
            state.handCurrentlyDetected = false;
            state.latestPrediction = {
              handDetected: false,
              letter: null,
              uncertain: true,
              confidence: 0,
              top3: [],
              latencyMs: state.latestPrediction.latencyMs,
            };
          }
        } catch (err) {
          console.warn("detectForVideo lỗi, chuyển sang Server Snapshot:", err);
          state.handLandmarker = null;
          state.trackingMode = "snapshot";
          state.lastLandmarks2d = null;
          setTrackingBadge("snapshot");
        }
      }
    } else {
      state.lastLandmarks2d = null;
      void sendSnapshotPrediction(epoch, nowMs);
    }

    drawMirroredFrameAndSkeleton(state.lastLandmarks2d);
  }

  // Feed the latest classification result into Hold-to-Commit and render the UI.
  const wbState = state.modelLoaded
    ? wordBuilder.update({
        letter: state.latestPrediction.letter,
        uncertain: state.latestPrediction.uncertain,
        handDetected: state.latestPrediction.handDetected,
        nowMs,
      })
    : {
        committedLetter: null,
        candidate: null,
        progress: 0,
        statusText: "Chưa tải mô hình nhận diện",
        rawText: wordBuilder.getText(),
      };

  if (wbState.committedLetter) {
    state.lastCommittedLetter = wbState.committedLetter;
    state.commitFlashUntilMs = nowMs + COMMIT_FLASH_MS;
  }

  renderPredictionUI(state.latestPrediction, wbState, nowMs);
  state.rafId = window.requestAnimationFrame(() => tickFrame(epoch));
}

/**
 * Request webcam permission (preferring the front/selfie camera on mobile),
 * load MediaPipe tracking, and start the live `tickFrame` animation loop.
 */
async function startCamera() {
  if (state.running || state.starting) return;
  showCameraError("");
  state.starting = true;
  dom.btnToggleCamera.disabled = true;
  dom.btnToggleCamera.textContent = "Đang bật...";

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showCameraError(
      "Trình duyệt không hỗ trợ truy cập camera (cần HTTPS hoặc localhost)."
    );
    state.starting = false;
    dom.btnToggleCamera.disabled = false;
    dom.btnToggleCamera.textContent = "Bật Camera";
    return;
  }

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    await ensureTrackingMode();

    dom.video.srcObject = stream;
    await dom.video.play();

    state.stream = stream;
    state.sessionEpoch += 1;
    state.running = true;
    state.inFlight = false;
    state.lastRequestMs = 0;
    state.lastVideoTime = -1;
    state.lastLandmarks2d = null;
    state.handCurrentlyDetected = false;
    state.handEpoch += 1;
    state.commitFlashUntilMs = 0;
    state.latestPrediction = createEmptyPrediction();

    dom.cameraPlaceholder.hidden = true;
    dom.btnToggleCamera.textContent = "Tắt Camera";
    const epoch = state.sessionEpoch;
    state.rafId = window.requestAnimationFrame(() => tickFrame(epoch));
  } catch (err) {
    if (stream) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
    }
    console.warn("Không thể bật camera:", err);
    showCameraError(
      "Không thể mở webcam. Hãy cấp quyền truy cập camera hoặc dùng mục thử nhận diện bằng ảnh tải lên."
    );
    dom.btnToggleCamera.textContent = "Bật Camera";
    if (!state.running) {
      setTrackingBadge(state.trackingMode === "none" ? "none" : state.trackingMode);
    }
  } finally {
    state.starting = false;
    dom.btnToggleCamera.disabled = false;
  }
}

/**
 * Stop the animation loop, release all webcam tracks (turns off camera LED),
 * clear the canvas, and reset the readout panel back to idle.
 */
function stopCamera() {
  state.sessionEpoch += 1;
  state.running = false;
  state.inFlight = false;
  state.lastLandmarks2d = null;
  state.handCurrentlyDetected = false;
  state.handEpoch += 1;
  state.commitFlashUntilMs = 0;
  state.latestPrediction = createEmptyPrediction();

  if (state.rafId !== null) {
    window.cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }

  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.stop();
    }
    state.stream = null;
  }

  dom.video.srcObject = null;
  ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
  dom.cameraPlaceholder.hidden = false;
  dom.btnToggleCamera.textContent = "Bật Camera";
  dom.latencyBadge.textContent = "— ms";

  const idleState = {
    committedLetter: null,
    candidate: null,
    progress: 0,
    statusText: "Không thấy bàn tay",
    rawText: wordBuilder.getText(),
  };
  renderPredictionUI(state.latestPrediction, idleState, 0);
}

/** Append a space to the raw text box. */
function handleSpace() {
  syncRawTextDisplay(wordBuilder.appendSpace());
}

/** Delete the last character from the raw text box. */
function handleBackspace() {
  syncRawTextDisplay(wordBuilder.backspace());
}

/** Clear both raw and formatted text boxes and reset LLM status badge. */
function handleClear() {
  syncRawTextDisplay(wordBuilder.clear());
  dom.formattedText.value = "";
  dom.formatNote.textContent = "";
  setBadge(dom.llmSourceBadge, "Chưa định dạng", "neutral");
}

/**
 * Send the accumulated raw text to `POST /format-text` so Gemini/Groq restores
 * Vietnamese diacritics, displaying the result and provider badge cleanly.
 */
async function handleFormatVietnamese() {
  const rawText = wordBuilder.getText();
  if (!rawText.trim()) {
    dom.formatNote.textContent = "Chưa có văn bản thô để khôi phục dấu.";
    return;
  }

  dom.btnFormat.disabled = true;
  dom.btnFormat.textContent = "Đang xử lý...";
  dom.formatNote.textContent = "";

  try {
    const res = await fetch("/format-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_text: rawText }),
    });

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const data = await res.json();
    dom.formattedText.value = data.formatted_text ?? rawText.trim();

    const label = formatProviderLabel(data.provider);
    setBadge(
      dom.llmSourceBadge,
      label,
      data.used_llm ? "ok" : "warn"
    );
    dom.formatNote.textContent = data.note ?? "";
  } catch (err) {
    console.warn("Lỗi gọi POST /format-text:", err);
    dom.formattedText.value = rawText.trim();
    setBadge(dom.llmSourceBadge, "Fallback", "warn");
    dom.formatNote.textContent =
      "Không gọi được /format-text; đang giữ nguyên văn bản thô.";
  } finally {
    dom.btnFormat.disabled = false;
    dom.btnFormat.textContent = "Thêm dấu tiếng Việt";
  }
}

/**
 * Read the formatted Vietnamese text (or raw text if unformatted) aloud using
 * the browser's built-in Web Speech API (`speechSynthesis`, `vi-VN` voice).
 */
function handleSpeak() {
  const textToSpeak =
    dom.formattedText.value.trim() || wordBuilder.getText().trim();
  if (!textToSpeak) {
    dom.formatNote.textContent = "Chưa có văn bản để đọc to.";
    return;
  }

  if (!("speechSynthesis" in window)) {
    dom.formatNote.textContent = "Trình duyệt này không hỗ trợ đọc giọng nói.";
    return;
  }

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(textToSpeak);
  utterance.lang = "vi-VN";

  const voices = window.speechSynthesis.getVoices();
  const viVoice = voices.find((v) =>
    v.lang.toLowerCase().startsWith("vi")
  );
  if (viVoice) {
    utterance.voice = viVoice;
  }

  window.speechSynthesis.speak(utterance);
}

/** Render a status or error message inside the uploaded-image result panel. */
function renderUploadMessage(message, isError = false) {
  dom.uploadResult.textContent = "";
  const p = document.createElement("p");
  p.style.margin = "0";
  p.style.fontWeight = isError ? "700" : "500";
  p.style.color = isError ? "var(--danger)" : "var(--text)";
  p.textContent = message;
  dom.uploadResult.appendChild(p);
}

/** Format and display the JSON result returned by `POST /predict-image`. */
function renderUploadPrediction(data) {
  dom.uploadResult.textContent = "";

  const headline = document.createElement("p");
  headline.style.margin = "0 0 6px";
  headline.style.fontWeight = "800";

  if (!data.hand_detected) {
    headline.textContent = "Không phát hiện bàn tay trong ảnh.";
  } else if (data.uncertain || !data.letter) {
    headline.textContent = `Không chắc chắn (${formatPercent(
      data.confidence
    )} < ngưỡng ${Number(data.threshold).toFixed(2)})`;
  } else {
    headline.textContent = `Chữ nhận diện: ${data.letter} (${formatPercent(
      data.confidence
    )})`;
  }
  dom.uploadResult.appendChild(headline);

  const meta = document.createElement("p");
  meta.style.margin = "0";
  meta.style.color = "var(--text-muted)";
  meta.style.fontSize = "0.88rem";

  const topSummary = Array.isArray(data.top3) && data.top3.length > 0
    ? data.top3
        .map((item) => `${item.letter}: ${formatPercent(item.confidence)}`)
        .join(" · ")
    : "—";
  const latencyText = Number.isFinite(Number(data.latency_ms))
    ? `${Math.round(Number(data.latency_ms))} ms`
    : "—";
  meta.textContent = `Top-3: ${topSummary} | Độ trễ: ${latencyText}`;
  dom.uploadResult.appendChild(meta);
}

/**
 * Upload the user-selected photo to `POST /predict-image` (useful on PCs
 * without a webcam or for testing saved hand images).
 */
async function handleImagePredict() {
  const file = dom.imageUpload.files?.[0];
  if (!file) {
    renderUploadMessage("Vui lòng chọn một file ảnh trước khi nhận diện.", true);
    return;
  }

  dom.btnPredictImage.disabled = true;
  dom.btnPredictImage.textContent = "Đang nhận diện...";

  const formData = new FormData();
  formData.append("file", file);
  const url = `/predict-image?threshold=${encodeURIComponent(
    state.threshold.toFixed(2)
  )}`;

  try {
    const res = await fetch(url, { method: "POST", body: formData });
    const payload = await res.json().catch(() => null);

    if (!res.ok) {
      const detail =
        payload && typeof payload.detail === "string"
          ? payload.detail
          : `HTTP ${res.status}`;
      if (res.status === 503 && isClassifierUnavailableDetail(detail)) {
        handleModelUnavailable();
      }
      renderUploadMessage(`Lỗi nhận diện ảnh: ${detail}`, true);
      return;
    }

    renderUploadPrediction(payload);
  } catch (err) {
    console.warn("Lỗi gọi POST /predict-image:", err);
    renderUploadMessage("Không thể kết nối tới API /predict-image.", true);
  } finally {
    dom.btnPredictImage.disabled = false;
    dom.btnPredictImage.textContent = "Nhận diện ảnh";
  }
}

/**
 * Return true when global Space/Backspace shortcuts should be ignored so they
 * don't interfere while the user is typing in a textarea or clicking a button.
 */
function shouldIgnoreShortcut(event) {
  if (event.ctrlKey || event.metaKey || event.altKey) return true;
  const blockedTags = new Set(["INPUT", "TEXTAREA", "SELECT", "BUTTON", "SUMMARY"]);

  for (const el of [document.activeElement, event.target]) {
    if (!el || typeof el !== "object") continue;
    if (el.isContentEditable) return true;
    if (typeof el.tagName === "string" && blockedTags.has(el.tagName)) {
      return true;
    }
  }
  return false;
}

/**
 * Attach all button clicks, slider adjustments, textarea edits, file preview,
 * keyboard shortcuts (`Space` / `Backspace`), and page-unload cleanup handlers.
 */
function bindEvents() {
  dom.btnToggleCamera.addEventListener("click", () => {
    if (state.running) {
      stopCamera();
    } else {
      void startCamera();
    }
  });

  dom.thresholdSlider.addEventListener("input", () => {
    setThreshold(dom.thresholdSlider.value);
  });

  dom.holdMsSlider.addEventListener("input", () => {
    const holdMs = Number(dom.holdMsSlider.value) || 800;
    wordBuilder.setHoldMs(holdMs);
    dom.holdMsValue.textContent = `${holdMs} ms`;
  });

  // Keep WordBuilder synchronized when the user types/edits directly in the raw textarea.
  dom.rawText.addEventListener("input", () => {
    wordBuilder.setText(dom.rawText.value);
  });

  dom.btnSpace.addEventListener("click", handleSpace);
  dom.btnBackspace.addEventListener("click", handleBackspace);
  dom.btnClear.addEventListener("click", handleClear);
  dom.btnFormat.addEventListener("click", () => void handleFormatVietnamese());
  dom.btnSpeak.addEventListener("click", handleSpeak);
  dom.btnPredictImage.addEventListener("click", () => void handleImagePredict());

  // Show a local image preview as soon as the user picks a file to test.
  dom.imageUpload.addEventListener("change", () => {
    if (state.uploadPreviewUrl) {
      URL.revokeObjectURL(state.uploadPreviewUrl);
      state.uploadPreviewUrl = null;
    }
    const file = dom.imageUpload.files?.[0];
    if (!file) {
      dom.uploadPreview.hidden = true;
      dom.uploadPreview.removeAttribute("src");
      return;
    }
    state.uploadPreviewUrl = URL.createObjectURL(file);
    dom.uploadPreview.src = state.uploadPreviewUrl;
    dom.uploadPreview.hidden = false;
  });

  // Global keyboard shortcuts when not focused on a form field.
  document.addEventListener("keydown", (event) => {
    if (shouldIgnoreShortcut(event)) return;

    if (event.code === "Space" || event.key === " ") {
      event.preventDefault();
      if (!event.repeat) {
        handleSpace();
      }
    } else if (event.key === "Backspace") {
      event.preventDefault();
      handleBackspace();
    }
  });

  // Clean up preview blob URL and stop the webcam when closing or refreshing the tab.
  window.addEventListener("beforeunload", () => {
    if (state.uploadPreviewUrl) {
      URL.revokeObjectURL(state.uploadPreviewUrl);
    }
    stopCamera();
  });
}

// Bootstrap the application on initial script load.
bindEvents();
setThreshold(state.threshold);
void loadHealth();
