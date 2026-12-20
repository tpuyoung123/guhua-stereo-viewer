import "./style.css";
import { GuofengSceneEngine } from "./sceneEngine.js";

const $ = (id) => document.getElementById(id);
const SCENES_BASE = "/assets/scenes";

const SPLIT_VIEWS = {
  relief: { label: "单层浮雕", config: { group: "baseline", viewMode: 0, renderStyle: 0 } },
  ldi: { label: "真深度 LDI", config: { group: "ours", viewMode: 0, renderStyle: 3 } },
  card: { label: "分层卡片", config: { group: "ours", viewMode: 0, renderStyle: 1 } },
  slots: { label: "2.5D 分层", config: { group: "ours", viewMode: 0, renderStyle: 2 } },
  original: { label: "原画", config: { group: "ours", viewMode: 1, renderStyle: 3 } },
  ink: { label: "水墨深度", config: { group: "ours", viewMode: 2, renderStyle: 3 } },
  color: { label: "伪彩深度", config: { group: "ours", viewMode: 3, renderStyle: 3 } },
  semantic: { label: "语义解析", config: { group: "ours", viewMode: 5, renderStyle: 3 } },
};
const SPLIT_ORDER = ["relief", "ldi", "card", "slots", "original", "ink", "color", "semantic"];

const ZONE_STATUS = {
  unloaded: "休眠",
  "loading-base": "载入",
  base: "基础",
  "loading-uhd": "超清",
  uhd: "超清",
};

const canvas = $("gl-canvas");
const scrollCurtain = $("scroll-curtain");
const splitOverlay = $("split-overlay");
const splitLine = $("split-line");
const splitLabelLeft = $("split-label-left");
const splitLabelRight = $("split-label-right");
const minimapDock = $("minimap-dock");
const minimapTrack = $("minimap-track");
const minimapImg = $("minimap-img");
const minimapZones = $("minimap-zones");
const minimapViewport = $("minimap-viewport");
const zonePills = $("zone-pills");
const loadingMask = $("loading-mask");
const loadingText = $("loading-text");
const controlPanel = $("control-panel");
const panelToggle = $("btn-toggle-panel");
const cinemaHint = $("cinema-hint");
const sceneSelect = $("scene-select");
const rngExplode = $("rng-explode");

let catalog = [];
let currentManifest = null;
let lastZoneSig = "";
let lastViewMode = null;
let activeCinematic = null;
let explodeDragging = false;
let draggingSplit = false;
let scrubbingMap = false;

function setText(el, value) {
  if (el && el.textContent !== value) el.textContent = value;
}

function fetchJson(url) {
  return fetch(url, { cache: "no-store" }).then((res) => {
    if (!res.ok) throw new Error(`${res.status} ${res.statusText || "请求失败"}`);
    return res.json();
  });
}

function onEngineState(info) {
  setText($("t-fps"), String(info.fps));
  setText($("t-angle"), `${info.yawDeg}° / ${info.pitchDeg}°`);
  setText($("t-zoom"), `${info.zoom.toFixed(2)}×`);

  if (info.splitEnabled) {
    splitOverlay.classList.remove("hidden");
    splitLine.style.left = `${info.splitX * 100}%`;
  } else {
    splitOverlay.classList.add("hidden");
  }

  if (info.viewportRect && currentManifest) {
    const r = info.viewportRect;
    minimapViewport.style.left = `${r.u0 * 100}%`;
    minimapViewport.style.width = `${Math.max(4, (r.u1 - r.u0) * 100)}%`;
    minimapViewport.style.top = `${r.v0 * 100}%`;
    minimapViewport.style.height = `${Math.max(6, (r.v1 - r.v0) * 100)}%`;
  }

  if (info.zones && info.zones.length) {
    const sig = info.zones.map((z) => z.status).join("|");
    if (sig !== lastZoneSig) {
      lastZoneSig = sig;
      renderZoneHud(info.zones);
    }
  }

  if ((info.activeCinematic || null) !== activeCinematic) {
    activeCinematic = info.activeCinematic || null;
    syncCinematicUI(activeCinematic);
  }

  if (typeof info.viewMode === "number" && info.viewMode !== lastViewMode) {
    lastViewMode = info.viewMode;
    setViewModeUI(lastViewMode);
  }

  if (typeof info.explode === "number" && !explodeDragging) {
    const v = Math.min(parseFloat(rngExplode.max), Math.max(0, info.explode));
    if (Math.abs(parseFloat(rngExplode.value) - v) > 0.012) {
      rngExplode.value = v.toFixed(2);
      $("val-explode").textContent = `${Math.round((v / 0.55) * 100)}%`;
    }
  }
}

const engine = new GuofengSceneEngine(canvas, onEngineState);

function renderZoneHud(zones) {
  zonePills.innerHTML = "";
  minimapZones.innerHTML = "";
  zones.forEach((z) => {
    const cls = z.status === "uhd" ? "uhd" : z.status === "base" ? "base" : z.status.startsWith("loading") ? "loading" : "";
    const pill = document.createElement("span");
    pill.className = `zone-pill ${cls}`;
    pill.textContent = `${ZONE_STATUS[z.status] || z.status}`;
    zonePills.appendChild(pill);

    const box = document.createElement("div");
    box.className = `minimap-zone-box ${cls}`;
    box.style.left = `${z.u0 * 100}%`;
    box.style.width = `${(z.u1 - z.u0) * 100}%`;
    box.style.top = `${z.v0 * 100}%`;
    box.style.height = `${(z.v1 - z.v0) * 100}%`;
    minimapZones.appendChild(box);
  });
}

function syncCinematicUI(active) {
  document.querySelectorAll("#cine-btns button").forEach((btn) => {
    btn.classList.toggle("is-playing", btn.dataset.cine === active);
  });
  $("btn-stop-cine").disabled = !active;
}

/* ---- Interaction mode ---- */

function setModeUI(mode) {
  engine.setInteractionMode(mode);
  $("btn-mode-pan").classList.toggle("is-active", mode === "pan");
  $("btn-mode-orbit").classList.toggle("is-active", mode === "orbit");
  setText(
    $("t-hint"),
    mode === "pan"
      ? "左键平移 · 右键旋转 · 双击复位"
      : "左键旋转 · 右键平移 · 双击复位"
  );
}

$("btn-mode-pan").addEventListener("click", () => setModeUI("pan"));
$("btn-mode-orbit").addEventListener("click", () => setModeUI("orbit"));

/* ---- Minimap navigation ---- */

function scrubFromEvent(e) {
  const rect = minimapTrack.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  engine.panToNormalized(nx, ny);
}

minimapTrack.addEventListener("pointerdown", (e) => {
  scrubbingMap = true;
  minimapTrack.setPointerCapture(e.pointerId);
  scrubFromEvent(e);
});
minimapTrack.addEventListener("pointermove", (e) => {
  if (scrubbingMap) scrubFromEvent(e);
});
minimapTrack.addEventListener("pointerup", () => (scrubbingMap = false));

/* ---- Scene loading ---- */

function layoutMinimap(manifest) {
  if (manifest.aspect < 0.92) {
    minimapTrack.classList.add("tall");
    const h = 152;
    minimapTrack.style.height = `${h}px`;
    minimapTrack.style.width = `${Math.max(72, Math.round(h * manifest.aspect))}px`;
  } else {
    minimapTrack.classList.remove("tall");
    const h = manifest.layout === "wide-scroll" ? 68 : 88;
    minimapTrack.style.height = `${h}px`;
    minimapTrack.style.width = `${Math.min(260, Math.max(120, Math.round(h * manifest.aspect)))}px`;
  }
}

function playScrollCurtain(title) {
  $("curtain-title").textContent = title || "山水";
  document.body.classList.add("curtain-active");
  scrollCurtain.classList.remove("hidden", "open");
  engine.setReliefProgress(0.0);
  requestAnimationFrame(() => {
    window.setTimeout(() => {
      scrollCurtain.classList.add("open");
      engine.state.targetRelief = 1.0;
    }, 200);
    window.setTimeout(() => {
      scrollCurtain.classList.add("hidden");
      document.body.classList.remove("curtain-active");
    }, 1450);
  });
}

function resetControlsForScene(manifest) {
  engine.stopCinematic();
  engine.resetCamera();
  engine.setViewMode(0);
  lastViewMode = 0;
  setViewModeUI(0);

  setText($("layer-k-badge"), `${manifest.numLayers || 3} 层`);
  setRenderStyleUI((manifest.version || 1) >= 8 ? 3 : 2);
  setExplodeUI(0);

  $("chk-split").checked = false;
  $("split-selectors").classList.add("hidden");
  engine.setSplitEnabled(false);
  applySplitConfigs();
}

async function activateScene(entry, withCurtain = false) {
  loadingMask.classList.remove("hidden");
  loadingText.textContent = "正在载入场景";
  const baseUrl = `${SCENES_BASE}/${encodeURIComponent(entry.path)}`;

  try {
    const manifest = await fetchJson(`${baseUrl}/manifest.json`);
    manifest.baseUrl = baseUrl;
    currentManifest = manifest;

    await engine.loadScene(manifest);

    const sceneTitle = manifest.title || entry.title || entry.path;
    const selected = Array.from(sceneSelect.options).find((o) => o.value === entry.path);
    if (selected) selected.textContent = sceneTitle;

    minimapImg.src = `${baseUrl}/${(manifest.overview && manifest.overview.image) || "overview.jpg"}`;
    minimapDock.classList.remove("hidden");
    layoutMinimap(manifest);

    resetControlsForScene(manifest);
    loadingMask.classList.add("hidden");
    window.history.replaceState(null, "", `?scene=${encodeURIComponent(entry.path)}`);
    if (withCurtain) playScrollCurtain(sceneTitle.split("·")[0].trim());
  } catch (err) {
    console.error(err);
    loadingText.textContent = `加载失败：${err.message}`;
  }
}

function showEmptyState() {
  loadingMask.classList.remove("hidden");
  loadingText.textContent = "未找到可用场景，请先生成 outputs/scenes 资产";
  minimapDock.classList.add("hidden");
}

async function loadCatalog() {
  const params = new URLSearchParams(window.location.search);
  const wanted = params.get("scene");
  let scenes = [];

  try {
    const data = await fetchJson(`${SCENES_BASE}/index.json`);
    scenes = (data.scenes || []).map((item) => ({ ...item, path: item.path || item.id }));
  } catch (err) {
    console.warn("Scene catalog unavailable:", err);
  }

  if (!scenes.length && wanted) {
    scenes = [{ id: wanted, path: wanted, title: wanted, subtitle: "" }];
  }
  catalog = scenes;

  sceneSelect.innerHTML = "";
  catalog.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.path;
    option.textContent = item.title || item.id;
    sceneSelect.appendChild(option);
  });

  if (!catalog.length) {
    showEmptyState();
    return;
  }

  const target =
    (wanted && catalog.find((s) => s.path === wanted || s.id === wanted)) || catalog[0];
  sceneSelect.value = target.path;
  await activateScene(target, true);
}

sceneSelect.addEventListener("change", (e) => {
  const item = catalog.find((s) => s.path === e.target.value);
  if (item) activateScene(item, true);
});

/* ---- View & render controls ---- */

function setViewModeUI(mode) {
  document.querySelectorAll("#view-mode-btns button[data-view]").forEach((btn) => {
    btn.classList.toggle("is-active", parseInt(btn.dataset.view, 10) === mode);
  });
}

$("view-mode-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  if (btn.dataset.action === "reset") {
    engine.stopCinematic();
    engine.resetCamera();
    return;
  }
  if (btn.dataset.view === undefined) return;
  const mode = parseInt(btn.dataset.view, 10);
  lastViewMode = mode;
  setViewModeUI(mode);
  engine.setViewMode(mode);
});

function setSlider(id, valId, value, text) {
  const input = $(id);
  input.value = value;
  $(valId).textContent = text;
}

function setRenderStyleUI(style) {
  engine.setRenderStyle(style);
  document.querySelectorAll("#render-style-btns button[data-rstyle]").forEach((btn) => {
    btn.classList.toggle("is-active", parseInt(btn.dataset.rstyle, 10) === style);
  });

  if (style === 3) {
    setSlider("rng-gap", "val-gap", 0.0, "0.00");
    setSlider("rng-depth", "val-depth", 0.44, "0.44");
    engine.setLayerGap(0.0);
    engine.setDepthScale(0.44);
  } else if (style === 1) {
    setSlider("rng-gap", "val-gap", 0.20, "0.20");
    setSlider("rng-local-relief", "val-local-relief", 0.0, "0%");
    engine.setLayerGap(0.20);
    engine.setLocalRelief(0.0);
  } else if (style === 2) {
    setSlider("rng-gap", "val-gap", 0.14, "0.14");
    setSlider("rng-local-relief", "val-local-relief", 0.45, "45%");
    setSlider("rng-depth", "val-depth", 0.36, "0.36");
    engine.setLayerGap(0.14);
    engine.setLocalRelief(0.45);
    engine.setDepthScale(0.36);
  } else {
    setSlider("rng-gap", "val-gap", 0.0, "0.00");
    setSlider("rng-depth", "val-depth", 0.44, "0.44");
    engine.setLayerGap(0.0);
    engine.setDepthScale(0.44);
  }
}

$("render-style-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-rstyle]");
  if (btn) setRenderStyleUI(parseInt(btn.dataset.rstyle, 10));
});

$("rng-gap").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-gap").textContent = v.toFixed(2);
  engine.setLayerGap(v);
});

$("rng-local-relief").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-local-relief").textContent = `${Math.round(v * 100)}%`;
  engine.setLocalRelief(v);
});

$("rng-depth").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-depth").textContent = v.toFixed(2);
  engine.setDepthScale(v);
});

function setExplodeUI(v) {
  rngExplode.value = v.toFixed(2);
  $("val-explode").textContent = `${Math.round((v / 0.55) * 100)}%`;
  engine.setExplode(v);
}

rngExplode.addEventListener("pointerdown", () => {
  explodeDragging = true;
});
window.addEventListener("pointerup", () => {
  explodeDragging = false;
});
rngExplode.addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("val-explode").textContent = `${Math.round((v / 0.55) * 100)}%`;
  engine.setExplode(v);
});
rngExplode.addEventListener("change", () => {
  explodeDragging = false;
});

/* ---- Atmosphere toggles ---- */

function syncAtmosphereFromControls() {
  engine.setEnableSrBoost($("chk-sr").checked);
  engine.state.enableWater = $("chk-water").checked;
  engine.state.enableAerial = $("chk-aerial").checked;
  engine.state.enableMist = $("chk-mist").checked;
  engine.state.hoverParallax = $("chk-hover").checked;
}

$("chk-sr").addEventListener("change", (e) => engine.setEnableSrBoost(e.target.checked));
$("chk-water").addEventListener("change", (e) => (engine.state.enableWater = e.target.checked));
$("chk-aerial").addEventListener("change", (e) => (engine.state.enableAerial = e.target.checked));
$("chk-mist").addEventListener("change", (e) => (engine.state.enableMist = e.target.checked));
$("chk-hover").addEventListener("change", (e) => (engine.state.hoverParallax = e.target.checked));

/* ---- Split comparison ---- */

function populateSplitSelects() {
  const left = $("sel-left");
  const right = $("sel-right");
  SPLIT_ORDER.forEach((key) => {
    const def = SPLIT_VIEWS[key];
    const optL = document.createElement("option");
    optL.value = key;
    optL.textContent = def.label;
    left.appendChild(optL);
    const optR = optL.cloneNode(true);
    right.appendChild(optR);
  });
  left.value = "relief";
  right.value = "ldi";
}

function applySplitConfigs() {
  const left = SPLIT_VIEWS[$("sel-left").value] || SPLIT_VIEWS.relief;
  const right = SPLIT_VIEWS[$("sel-right").value] || SPLIT_VIEWS.ldi;
  engine.setLeftConfig(left.config);
  engine.setRightConfig(right.config);
  splitLabelLeft.textContent = left.label;
  splitLabelRight.textContent = right.label;
}

$("chk-split").addEventListener("change", (e) => {
  const on = e.target.checked;
  $("split-selectors").classList.toggle("hidden", !on);
  applySplitConfigs();
  engine.setSplitEnabled(on);
});
$("sel-left").addEventListener("change", applySplitConfigs);
$("sel-right").addEventListener("change", applySplitConfigs);

splitLine.addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  draggingSplit = true;
  splitLine.setPointerCapture(e.pointerId);
});
splitLine.addEventListener("pointermove", (e) => {
  if (!draggingSplit) return;
  engine.setSplitX(e.clientX / window.innerWidth);
  splitLine.style.left = `${engine.state.splitX * 100}%`;
});
splitLine.addEventListener("pointerup", () => (draggingSplit = false));
splitLine.addEventListener("pointercancel", () => (draggingSplit = false));

/* ---- Cinematics & clean mode ---- */

$("cine-btns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-cine]");
  if (!btn) return;
  if ($("chk-split").checked) {
    $("chk-split").checked = false;
    $("split-selectors").classList.add("hidden");
    engine.setSplitEnabled(false);
  }
  setViewModeUI(0);
  engine.setViewMode(0);
  engine.playCinematic(btn.dataset.cine);
});
$("btn-stop-cine").addEventListener("click", () => engine.stopCinematic());

function toggleCinemaMode(force) {
  const active = typeof force === "boolean" ? force : !document.body.classList.contains("cinema-mode");
  document.body.classList.toggle("cinema-mode", active);
  cinemaHint.classList.toggle("hidden", !active);
}

$("btn-cinema").addEventListener("click", () => toggleCinemaMode());

window.addEventListener("keydown", (e) => {
  const tag = e.target && e.target.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.key === "h" || e.key === "H") toggleCinemaMode();
  if (e.key === "r" || e.key === "R") engine.resetCamera();
});

/* ---- Recording ---- */

$("btn-record").addEventListener("click", () => {
  const btn = $("btn-record");
  const label = $("record-label");
  if (!engine.isRecording) {
    engine.startRecording(() => {
      btn.classList.remove("is-recording");
      label.textContent = "录制";
    });
    btn.classList.add("is-recording");
    label.textContent = "停止";
  } else {
    engine.stopRecording();
  }
});

/* ---- Panel collapse ---- */

function setPanelCollapsed(collapsed) {
  controlPanel.classList.toggle("collapsed", collapsed);
  panelToggle.textContent = collapsed ? "‹" : "›";
  panelToggle.setAttribute("aria-expanded", String(!collapsed));
  panelToggle.setAttribute("aria-label", collapsed ? "展开控制面板" : "收起控制面板");
}

panelToggle.addEventListener("click", () => {
  setPanelCollapsed(!controlPanel.classList.contains("collapsed"));
});

/* ---- Boot ---- */

populateSplitSelects();
syncAtmosphereFromControls();
setModeUI("pan");
if (window.matchMedia("(max-width: 880px)").matches) setPanelCollapsed(true);
window.__guofengEngine = engine;
loadCatalog();
