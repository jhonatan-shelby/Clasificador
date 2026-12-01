(() => {
  const CLASS_ORDER = ["general", "plastic", "paper", "metal"];
  const CLASS_LABELS = {
    general: "General",
    plastic: "Plástico",
    paper: "Papel",
    metal: "Metal",
  };
  const CLASS_COLORS = {
    general: "#6b7280",
    plastic: "#3b82f6",
    paper: "#f59e0b",
    metal: "#10b981",
  };

  const state = {
    mode: "upload",
    conf: 0.25,
    refMetric: "precision",
    trainingRef: null,
    lastAnalysis: null,
    selectedTarget: 0, // object index or "summary"
    captureStream: null,
    liveStream: null,
    liveRunning: false,
    facingMode: "environment",
    offscreenCanvas: document.createElement("canvas"),
  };

  const el = {
    modelPill: document.getElementById("modelStatusPill"),
    modelText: document.getElementById("modelStatusText"),
    confSlider: document.getElementById("confSlider"),
    confValue: document.getElementById("confValue"),
    refSelect: document.getElementById("refMetricSelect"),
    tabs: document.querySelectorAll(".tab-btn"),
    panes: {
      upload: document.getElementById("pane-upload"),
      capture: document.getElementById("pane-capture"),
      live: document.getElementById("pane-live"),
    },
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    samplesRow: document.getElementById("samplesRow"),
    samplesList: document.getElementById("samplesList"),
    btnStartCaptureCam: document.getElementById("btnStartCaptureCam"),
    btnTakePhoto: document.getElementById("btnTakePhoto"),
    btnSwitchCaptureCam: document.getElementById("btnSwitchCaptureCam"),
    btnStopCaptureCam: document.getElementById("btnStopCaptureCam"),
    captureStage: document.getElementById("captureStage"),
    captureVideo: document.getElementById("captureVideo"),
    captureHint: document.getElementById("captureHint"),
    btnToggleLive: document.getElementById("btnToggleLive"),
    btnSwitchLiveCam: document.getElementById("btnSwitchLiveCam"),
    liveBadge: document.getElementById("liveBadge"),
    liveLatency: document.getElementById("liveLatency"),
    liveHint: document.getElementById("liveHint"),
    originalEmpty: document.getElementById("originalEmpty"),
    originalImg: document.getElementById("originalImg"),
    liveOriginalVideo: document.getElementById("liveOriginalVideo"),
    processedEmpty: document.getElementById("processedEmpty"),
    processedImg: document.getElementById("processedImg"),
    liveProcessedCanvas: document.getElementById("liveProcessedCanvas"),
    imageSizeChip: document.getElementById("imageSizeChip"),
    inferenceChip: document.getElementById("inferenceChip"),
    errorBanner: document.getElementById("errorBanner"),
    objectsCountPill: document.getElementById("objectsCountPill"),
    objectPills: document.getElementById("objectPills"),
    selectedScopeTag: document.getElementById("selectedScopeTag"),
    heroCategory: document.getElementById("heroCategory"),
    heroScore: document.getElementById("heroScore"),
    radarChart: document.getElementById("radarChart"),
    categoryBars: document.getElementById("categoryBars"),
    featuresGrid: document.getElementById("featuresGrid"),
  };

  function showError(msg) {
    if (!msg) {
      el.errorBanner.hidden = true;
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.hidden = false;
    el.errorBanner.textContent = msg;
  }

  function formatPct(val) {
    return `${(Number(val || 0) * 100).toFixed(1)}%`;
  }

  function getTrainingValuesMap() {
    const out = { general: 0, plastic: 0, paper: 0, metal: 0 };
    if (!state.trainingRef || !state.trainingRef.categories) return out;
    for (const cls of CLASS_ORDER) {
      const cat = state.trainingRef.categories[cls] || {};
      out[cls] = Number(cat[state.refMetric] || 0);
    }
    return out;
  }

  function getEvaluatedValuesMap() {
    const empty = { general: 0, plastic: 0, paper: 0, metal: 0 };
    const analysis = state.lastAnalysis;
    if (!analysis) return empty;
    if (
      typeof state.selectedTarget === "number" &&
      analysis.detections &&
      analysis.detections[state.selectedTarget]
    ) {
      return analysis.detections[state.selectedTarget].scores || empty;
    }
    return (analysis.summary && analysis.summary.image_category_scores) || empty;
  }

  function renderRadarChart() {
    const svg = el.radarChart;
    const w = 360;
    const h = 300;
    const cx = w / 2;
    const cy = h / 2 + 4;
    const radius = 98;
    const levels = [0.25, 0.5, 0.75, 1.0];
    const angles = CLASS_ORDER.map((_, idx) => -Math.PI / 2 + (idx * 2 * Math.PI) / CLASS_ORDER.length);

    const trainMap = getTrainingValuesMap();
    const evalMap = getEvaluatedValuesMap();

    const pointAt = (angle, ratio) => {
      const r = radius * Math.max(0, Math.min(1, ratio));
      return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
    };

    const parts = [];

    // Grid polygons
    for (const lvl of levels) {
      const pts = angles.map((a) => pointAt(a, lvl).map((v) => v.toFixed(1)).join(",")).join(" ");
      parts.push(`<polygon points="${pts}" fill="none" stroke="#e2e8f0" stroke-width="1" />`);
      const [lx, ly] = pointAt(-Math.PI / 2, lvl);
      parts.push(
        `<text x="${(lx + 4).toFixed(1)}" y="${(ly - 3).toFixed(1)}" fill="#94a3b8" font-size="10">${Math.round(
          lvl * 100
        )}%</text>`
      );
    }

    // Axes & labels
    angles.forEach((angle, idx) => {
      const cls = CLASS_ORDER[idx];
      const [ax, ay] = pointAt(angle, 1.0);
      parts.push(`<line x1="${cx}" y1="${cy}" x2="${ax.toFixed(1)}" y2="${ay.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" />`);
      const [tx, ty] = pointAt(angle, 1.22);
      const anchor = Math.abs(Math.cos(angle)) < 0.2 ? "middle" : Math.cos(angle) > 0 ? "start" : "end";
      parts.push(
        `<text x="${tx.toFixed(1)}" y="${(ty + 4).toFixed(1)}" text-anchor="${anchor}" fill="#0f172a" font-size="12" font-weight="600">${CLASS_LABELS[cls]}</text>`
      );
    });

    // Orange polygon (Training reference)
    const trainPts = angles
      .map((a, idx) => pointAt(a, trainMap[CLASS_ORDER[idx]]).map((v) => v.toFixed(1)).join(","))
      .join(" ");
    parts.push(
      `<polygon points="${trainPts}" fill="rgba(249, 115, 22, 0.18)" stroke="#f97316" stroke-width="2.2" />`
    );

    // Light blue polygon (Evaluated image / object)
    const evalPts = angles
      .map((a, idx) => pointAt(a, evalMap[CLASS_ORDER[idx]]).map((v) => v.toFixed(1)).join(","))
      .join(" ");
    parts.push(
      `<polygon points="${evalPts}" fill="rgba(56, 189, 248, 0.26)" stroke="#38bdf8" stroke-width="2.4" />`
    );

    // Vertex dots
    angles.forEach((a, idx) => {
      const cls = CLASS_ORDER[idx];
      const [ox, oy] = pointAt(a, trainMap[cls]);
      const [bx, by] = pointAt(a, evalMap[cls]);
      parts.push(`<circle cx="${ox.toFixed(1)}" cy="${oy.toFixed(1)}" r="4" fill="#f97316" stroke="#ffffff" stroke-width="1.5" />`);
      parts.push(`<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="4.5" fill="#38bdf8" stroke="#0284c7" stroke-width="1.5" />`);
    });

    svg.innerHTML = parts.join("");
  }

  function renderCategoryBars() {
    const trainMap = getTrainingValuesMap();
    const evalMap = getEvaluatedValuesMap();

    el.categoryBars.innerHTML = CLASS_ORDER.map((cls) => {
      const evalPct = Math.min(100, Math.max(0, evalMap[cls] * 100));
      const refPct = Math.min(100, Math.max(0, trainMap[cls] * 100));
      return `
        <div class="cat-row">
          <div class="cat-row-head">
            <span><strong>${CLASS_LABELS[cls]}</strong></span>
            <span class="cat-values">
              <span class="val-eval">Eval: ${evalPct.toFixed(1)}%</span>
              <span class="val-ref">Entreno: ${refPct.toFixed(1)}%</span>
            </span>
          </div>
          <div class="dual-bar">
            <div class="bar-track" title="Evaluado: ${evalPct.toFixed(1)}%">
              <div class="bar-fill-eval" style="width: ${evalPct.toFixed(1)}%"></div>
            </div>
            <div class="bar-track" title="Referencia entrenamiento: ${refPct.toFixed(1)}%">
              <div class="bar-fill-ref" style="width: ${refPct.toFixed(1)}%"></div>
            </div>
          </div>
        </div>
      `;
    }).join("");
  }

  function renderClassificationAndFeatures() {
    const analysis = state.lastAnalysis;
    if (!analysis || !analysis.detections || analysis.detections.length === 0) {
      el.selectedScopeTag.textContent = analysis ? "0 detecciones" : "Sin selección";
      el.heroCategory.textContent = analysis ? "Sin objetos detectados" : "—";
      el.heroScore.textContent = "—";
      el.featuresGrid.innerHTML = analysis
        ? `<div class="muted">No se detectaron objetos por encima del umbral (${Math.round(
            state.conf * 100
          )}%). Prueba reduciendo el umbral.</div>`
        : `<div class="muted">Selecciona un objeto detectado para ver sus valores de entrada y salida.</div>`;
      return;
    }

    const isSingle =
      typeof state.selectedTarget === "number" && analysis.detections[state.selectedTarget];

    if (isSingle) {
      const det = analysis.detections[state.selectedTarget];
      const trainCat =
        (state.trainingRef &&
          state.trainingRef.categories &&
          state.trainingRef.categories[det.class_name]) ||
        {};
      el.selectedScopeTag.textContent = `Objeto #${det.id}`;
      el.heroCategory.textContent = CLASS_LABELS[det.class_name] || det.class_name;
      el.heroScore.textContent = formatPct(det.confidence);

      const f = det.features || {};
      const distText = CLASS_ORDER.map(
        (c) => `${CLASS_LABELS[c]}: ${formatPct(det.normalized_distribution[c])}`
      ).join(" · ");

      el.featuresGrid.innerHTML = `
        <div class="feat-item">
          <span class="feat-label">Caja delimitadora (px)</span>
          <span class="feat-value">[${det.bbox_xyxy.map((v) => Math.round(v)).join(", ")}]</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Tamaño y área</span>
          <span class="feat-value">${f.width_px || 0}×${f.height_px || 0} px (${f.area_pct || 0}%)</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Relación de aspecto</span>
          <span class="feat-value">${f.aspect_ratio || 0}</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Color promedio (RGB)</span>
          <span class="feat-value">${(f.mean_rgb || []).join(", ")}</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Brillo / Saturación</span>
          <span class="feat-value">${f.brightness || 0}% / ${f.saturation || 0}%</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Densidad de bordes</span>
          <span class="feat-value">${f.edge_density || 0}%</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Ref. entrenamiento (${CLASS_LABELS[det.class_name]})</span>
          <span class="feat-value">P ${formatPct(trainCat.precision)} · mAP50 ${formatPct(
        trainCat.map50
      )}</span>
        </div>
        <div class="feat-item">
          <span class="feat-label">Distribución relativa</span>
          <span class="feat-value">${distText}</span>
        </div>
      `;
    } else {
      const scores = analysis.summary.image_category_scores || {};
      let bestCls = CLASS_ORDER[0];
      for (const c of CLASS_ORDER) {
        if ((scores[c] || 0) > (scores[bestCls] || 0)) bestCls = c;
      }
      el.selectedScopeTag.textContent = "Resumen de imagen";
      el.heroCategory.textContent = CLASS_LABELS[bestCls];
      el.heroScore.textContent = formatPct(scores[bestCls]);
      el.featuresGrid.innerHTML = CLASS_ORDER.map((c) => {
        const count = analysis.summary.counts_by_class[c] || 0;
        return `
          <div class="feat-item">
            <span class="feat-label">${CLASS_LABELS[c]} detectados</span>
            <span class="feat-value">${count} objeto(s) · máx ${formatPct(scores[c])}</span>
          </div>
        `;
      }).join("");
    }
  }

  function renderObjectPills() {
    const analysis = state.lastAnalysis;
    if (!analysis || !analysis.detections || analysis.detections.length === 0) {
      el.objectsCountPill.textContent = "0 objetos";
      el.objectPills.innerHTML = `<span class="muted">Ningún objeto detectado en la imagen actual.</span>`;
      return;
    }

    const dets = analysis.detections;
    el.objectsCountPill.textContent = `${dets.length} objeto${dets.length === 1 ? "" : "s"}`;

    const pills = dets.map((det, idx) => {
      const active = state.selectedTarget === idx ? "active" : "";
      const color = CLASS_COLORS[det.class_name] || "#38bdf8";
      return `
        <button class="obj-pill ${active}" data-target="${idx}">
          <span class="swatch" style="background:${color};border-radius:50%;width:9px;height:9px;"></span>
          #${det.id} ${CLASS_LABELS[det.class_name] || det.class_name} (${formatPct(det.confidence)})
        </button>
      `;
    });

    if (dets.length > 1) {
      const active = state.selectedTarget === "summary" ? "active" : "";
      pills.push(
        `<button class="obj-pill ${active}" data-target="summary">Resumen imagen</button>`
      );
    }

    el.objectPills.innerHTML = pills.join("");
    el.objectPills.querySelectorAll(".obj-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.dataset.target;
        state.selectedTarget = val === "summary" ? "summary" : Number(val);
        updateAnalysisViews();
      });
    });
  }

  function updateAnalysisViews() {
    renderObjectPills();
    renderClassificationAndFeatures();
    renderRadarChart();
    renderCategoryBars();
  }

  function applyStaticAnalysisResult(data) {
    state.lastAnalysis = data;
    state.selectedTarget = data.detections && data.detections.length > 0 ? 0 : "summary";

    if (data.image_size) {
      el.imageSizeChip.textContent = `${data.image_size.width}×${data.image_size.height}`;
    }
    el.inferenceChip.textContent = `${data.inference_ms} ms`;

    if (data.original_image) {
      el.originalImg.src = data.original_image;
      el.originalImg.hidden = false;
      el.originalEmpty.hidden = true;
      el.liveOriginalVideo.hidden = true;
    }
    if (data.annotated_image) {
      el.processedImg.src = data.annotated_image;
      el.processedImg.hidden = false;
      el.processedEmpty.hidden = true;
      el.liveProcessedCanvas.hidden = true;
    }

    updateAnalysisViews();
  }

  async function analyzeFileOrBlob(blobOrFile) {
    showError(null);
    el.inferenceChip.textContent = "Analizando...";
    const formData = new FormData();
    formData.append("image", blobOrFile, blobOrFile.name || "capture.jpg");
    formData.append("conf", String(state.conf));
    formData.append("include_images", "true");

    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || "Error al procesar la imagen.");
      }
      applyStaticAnalysisResult(data);
    } catch (err) {
      el.inferenceChip.textContent = "Error";
      showError(err.message);
    }
  }

  async function analyzeBase64(dataUrl, includeImages = true) {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: dataUrl,
        conf: state.conf,
        include_images: includeImages,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "Error al procesar la imagen.");
    }
    return data;
  }

  // Cámara helpers
  function stopStream(stream) {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
  }

  async function requestCameraStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Tu navegador no soporta acceso a la cámara o requiere HTTPS/localhost.");
    }
    return navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: state.facingMode,
        width: { ideal: 960 },
        height: { ideal: 720 },
      },
      audio: false,
    });
  }

  function stopCaptureCamera() {
    stopStream(state.captureStream);
    state.captureStream = null;
    el.captureVideo.srcObject = null;
    el.captureStage.hidden = true;
    el.btnTakePhoto.disabled = true;
    el.btnSwitchCaptureCam.hidden = true;
    el.btnStopCaptureCam.hidden = true;
    el.btnStartCaptureCam.hidden = false;
  }

  function stopLiveDetection() {
    state.liveRunning = false;
    stopStream(state.liveStream);
    state.liveStream = null;
    el.liveOriginalVideo.srcObject = null;
    el.liveBadge.hidden = true;
    el.liveLatency.hidden = true;
    el.btnSwitchLiveCam.hidden = true;
    el.btnToggleLive.textContent = "Iniciar detección en vivo";
    el.btnToggleLive.classList.remove("btn-danger");
    el.btnToggleLive.classList.add("btn-primary");
  }

  function drawLiveDetectionsOnCanvas(videoEl, detections) {
    const canvas = el.liveProcessedCanvas;
    const w = videoEl.videoWidth || 640;
    const h = videoEl.videoHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.drawImage(videoEl, 0, 0, w, h);

    const lineW = Math.max(2, Math.round(Math.min(w, h) / 240));
    const fontSize = Math.max(13, Math.round(Math.min(w, h) / 36));
    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;

    for (const det of detections) {
      const [x1, y1, x2, y2] = det.bbox_xyxy;
      const color = CLASS_COLORS[det.class_name] || "#38bdf8";
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const label = `#${det.id} ${CLASS_LABELS[det.class_name] || det.class_name} ${Math.round(
        det.confidence * 100
      )}%`;
      const metrics = ctx.measureText(label);
      const padX = 6;
      const boxH = fontSize + 8;
      const ly = Math.max(0, y1 - boxH);

      ctx.fillStyle = color;
      ctx.fillRect(x1, ly, metrics.width + padX * 2, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, x1 + padX, ly + fontSize);
    }
  }

  async function runLiveLoop() {
    const offscreen = state.offscreenCanvas;
    const ctx = offscreen.getContext("2d");

    while (state.liveRunning) {
      const video = el.liveOriginalVideo;
      if (video.readyState >= 2 && video.videoWidth > 0) {
        const w = video.videoWidth;
        const h = video.videoHeight;
        offscreen.width = w;
        offscreen.height = h;
        ctx.drawImage(video, 0, 0, w, h);
        const frameUrl = offscreen.toDataURL("image/jpeg", 0.72);

        try {
          const data = await analyzeBase64(frameUrl, false);
          if (!state.liveRunning) break;
          drawLiveDetectionsOnCanvas(video, data.detections || []);
          state.lastAnalysis = data;
          if (
            typeof state.selectedTarget === "number" &&
            (!data.detections || state.selectedTarget >= data.detections.length)
          ) {
            state.selectedTarget = data.detections && data.detections.length > 0 ? 0 : "summary";
          }
          el.imageSizeChip.textContent = `${w}×${h}`;
          el.inferenceChip.textContent = `${data.inference_ms} ms`;
          el.liveLatency.textContent = `${data.inference_ms} ms/frame`;
          el.liveLatency.hidden = false;
          updateAnalysisViews();
        } catch (err) {
          showError(err.message);
          stopLiveDetection();
          break;
        }
      }
      await new Promise((resolve) => setTimeout(resolve, 60));
    }
  }

  async function startLiveDetection() {
    showError(null);
    stopCaptureCamera();
    try {
      const stream = await requestCameraStream();
      state.liveStream = stream;
      state.liveRunning = true;
      el.liveOriginalVideo.srcObject = stream;
      el.liveOriginalVideo.hidden = false;
      el.originalImg.hidden = true;
      el.originalEmpty.hidden = true;

      el.processedImg.hidden = true;
      el.processedEmpty.hidden = true;
      el.liveProcessedCanvas.hidden = false;

      el.liveBadge.hidden = false;
      el.btnSwitchLiveCam.hidden = false;
      el.btnToggleLive.textContent = "Detener detección";
      el.btnToggleLive.classList.remove("btn-primary");
      el.btnToggleLive.classList.add("btn-danger");
      runLiveLoop();
    } catch (err) {
      showError(err.message);
    }
  }

  function switchMode(mode) {
    if (state.mode === mode) return;
    if (state.mode === "capture") stopCaptureCamera();
    if (state.mode === "live") stopLiveDetection();

    state.mode = mode;
    el.tabs.forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    Object.entries(el.panes).forEach(([key, pane]) => {
      pane.classList.toggle("active", key === mode);
    });
    showError(null);
  }

  // Event bindings
  el.tabs.forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  el.confSlider.addEventListener("input", () => {
    state.conf = Number(el.confSlider.value) / 100;
    el.confValue.textContent = `${el.confSlider.value}%`;
  });

  el.refSelect.addEventListener("change", () => {
    state.refMetric = el.refSelect.value;
    renderRadarChart();
    renderCategoryBars();
  });

  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) analyzeFileOrBlob(file);
  });

  el.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropzone.classList.add("dragover");
  });

  el.dropzone.addEventListener("dragleave", () => {
    el.dropzone.classList.remove("dragover");
  });

  el.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("dragover");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) analyzeFileOrBlob(file);
  });

  el.btnStartCaptureCam.addEventListener("click", async () => {
    showError(null);
    stopLiveDetection();
    try {
      const stream = await requestCameraStream();
      state.captureStream = stream;
      el.captureVideo.srcObject = stream;
      el.captureStage.hidden = false;
      el.btnTakePhoto.disabled = false;
      el.btnSwitchCaptureCam.hidden = false;
      el.btnStopCaptureCam.hidden = false;
      el.btnStartCaptureCam.hidden = true;
      el.captureHint.textContent = "Encuadra los objetos y presiona «Tomar fotografía».";
    } catch (err) {
      showError(err.message);
    }
  });

  el.btnStopCaptureCam.addEventListener("click", stopCaptureCamera);

  el.btnSwitchCaptureCam.addEventListener("click", async () => {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    stopCaptureCamera();
    el.btnStartCaptureCam.click();
  });

  el.btnTakePhoto.addEventListener("click", async () => {
    if (!state.captureStream || el.captureVideo.readyState < 2) return;
    const w = el.captureVideo.videoWidth;
    const h = el.captureVideo.videoHeight;
    state.offscreenCanvas.width = w;
    state.offscreenCanvas.height = h;
    state.offscreenCanvas.getContext("2d").drawImage(el.captureVideo, 0, 0, w, h);
    const dataUrl = state.offscreenCanvas.toDataURL("image/jpeg", 0.9);
    try {
      el.inferenceChip.textContent = "Analizando...";
      const data = await analyzeBase64(dataUrl, true);
      applyStaticAnalysisResult(data);
    } catch (err) {
      el.inferenceChip.textContent = "Error";
      showError(err.message);
    }
  });

  el.btnToggleLive.addEventListener("click", () => {
    if (state.liveRunning) {
      stopLiveDetection();
    } else {
      startLiveDetection();
    }
  });

  el.btnSwitchLiveCam.addEventListener("click", () => {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    if (state.liveRunning) {
      stopLiveDetection();
      startLiveDetection();
    }
  });

  async function init() {
    try {
      const [infoResp, samplesResp] = await Promise.all([
        fetch("/api/model-info"),
        fetch("/api/samples"),
      ]);
      const info = await infoResp.json();
      state.trainingRef = info.training_reference;

      if (info.model_loaded) {
        el.modelPill.classList.add("ready");
        el.modelText.textContent = `Modelo listo · ${info.model_path}`;
      } else {
        el.modelText.textContent = "Modelo no entrenado";
      }

      const samplesData = await samplesResp.json();
      if (samplesData.samples && samplesData.samples.length > 0) {
        el.samplesRow.hidden = false;
        el.samplesList.innerHTML = samplesData.samples
          .slice(0, 5)
          .map((name) => `<button class="sample-chip" data-sample="${name}">${name}</button>`)
          .join("");
        el.samplesList.querySelectorAll(".sample-chip").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const name = btn.dataset.sample;
            const res = await fetch(`/api/samples/${encodeURIComponent(name)}`);
            const blob = await res.blob();
            blob.name = name;
            analyzeFileOrBlob(blob);
          });
        });
      }
    } catch (err) {
      showError("No se pudo conectar con el servidor Flask.");
    }
    renderRadarChart();
    renderCategoryBars();
  }

  init();
})();
