"""A live drawing interface for a trained Quick, Draw! classifier."""

import math

import gradio as gr
import numpy as np


HTML = """
<main class="drawing-app">
  <header class="app-header">
    <h1>Guess my drawing<span>.</span></h1>
    <span class="resolution">${side} × ${side}</span>
  </header>
  <div class="workspace">
    <section class="drawing-panel" aria-label="Drawing pad">
      <div class="tools">
        <button type="button" class="tool brush" aria-pressed="true">Brush</button>
        <button type="button" class="tool eraser" aria-pressed="false">Eraser</button>
        <label class="brush-size">Size <input class="size" type="range" min="1" max="6" value="${brush_size}" step="0.5" aria-label="Brush size"></label>
        <button type="button" class="tool clear">Clear</button>
      </div>
      <div class="canvas-frame">
        <canvas class="drawing-canvas" width="512" height="512" aria-label="Drawing canvas"></canvas>
        <div class="canvas-hint">Draw here</div>
      </div>
    </section>
    <section class="prediction-panel" aria-label="Predictions">
      <h2>Top 5</h2>
      <div class="results" aria-live="polite">
        <p class="empty-prediction">Predictions appear here.</p>
      </div>
      <p class="status" role="status"></p>
      <div class="class-section">
        <h3>Recognizable drawings</h3>
        <ul class="class-list"></ul>
      </div>
    </section>
  </div>
</main>
"""

APP_CSS = """
.gradio-container { background: #181817 !important; min-height: 100vh; }
.gradio-container .main.fillable { padding: 6px 10px !important; }
.gradio-container .html-container { padding: 0 !important; }
.gradio-container, .gradio-container * { user-select: none; -webkit-user-select: none; }
"""

CSS = """
.drawing-app {
  box-sizing: border-box;
  width: 100%; max-width: 1380px; margin: 0 auto; padding: 14px 22px 24px;
  color: #eeeae2; background: #181817;
  font: 15px/1.4 'Inter', 'Segoe UI', sans-serif;
  --ink: #eeeae2; --muted: #aaa59b; --accent: #dca56a; --border: #3d3b36;
  user-select: none; -webkit-user-select: none; -webkit-touch-callout: none;
}
.drawing-app * { box-sizing: border-box; user-select: none; -webkit-user-select: none; }
.drawing-app [hidden] { display: none !important; }
.app-header { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 16px; }
.app-header h1 { font-family: Georgia, 'Times New Roman', serif; font-size: clamp(28px, 4.5vw, 46px); font-weight: 700; letter-spacing: -1.8px; margin: 0; line-height: 1.1; color: var(--ink); }
.app-header h1 span { color: var(--accent); }
.resolution { color: var(--muted); font: 12px/1.3 ui-monospace, monospace; white-space: nowrap; }
.workspace { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(300px, 1fr); gap: 16px; align-items: start; }
.drawing-panel, .prediction-panel { background: #222220; border: 1px solid var(--border); border-radius: 12px; padding: 14px; min-width: 0; }
.canvas-frame { position: relative; width: 100%; max-width: min(700px, calc(100vh - 165px)); aspect-ratio: 1; margin: auto; border: 1px solid #46443e; border-radius: 8px; overflow: hidden; background: #000; }
.drawing-canvas { width: 100%; height: 100%; display: block; cursor: crosshair; touch-action: none; -webkit-user-drag: none; }
.canvas-hint { position: absolute; inset: 0; display: grid; place-items: center; pointer-events: none; color: #77746d; font-size: 20px; font-family: Georgia, serif; }
.tools { display: flex; align-items: center; gap: 7px; margin: 0 auto 12px; max-width: min(700px, calc(100vh - 165px)); flex-wrap: wrap; }
.tool { font: inherit; font-size: 13px; font-weight: 600; border: 1px solid #4a4741; color: var(--ink); background: #2b2a27; border-radius: 6px; padding: 9px 13px; min-height: 38px; cursor: pointer; touch-action: manipulation; }
.tool:hover { background: #35332f; }
.tool[aria-pressed="true"] { background: #e4ded1; color: #211f1c; border-color: #e4ded1; }
.tool:focus-visible, .size:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
.brush-size { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 12px; margin: 0 3px; flex: 1; min-width: 95px; }
.size { width: 100%; max-width: 112px; min-width: 44px; accent-color: var(--accent); cursor: pointer; }
.clear { margin-left: auto; color: var(--accent); border-color: #705b41; }
.prediction-panel { padding: 18px; }
.prediction-panel h2 { margin: 0 0 14px; font-size: 22px; line-height: 1.1; font-weight: 700; letter-spacing: -.7px; color: var(--ink); }
.results { display: flex; flex-direction: column; gap: 8px; min-height: 285px; justify-content: center; }
.empty-prediction { text-align: center; margin: 0; color: var(--muted); font-size: 14px; }
.result { border: 1px solid #3a3834; border-radius: 8px; padding: 10px 12px; background: #292825; }
.result-caption { display: flex; justify-content: space-between; gap: 12px; align-items: center; font-size: 14px; font-weight: 600; margin-bottom: 7px; text-transform: capitalize; color: var(--ink); }
.result-pct { font-variant-numeric: tabular-nums; color: var(--muted); }
.track { background: #47443d; border-radius: 4px; height: 7px; overflow: hidden; }
.bar { background: #8f8b7d; height: 100%; width: 0%; border-radius: inherit; transition: width .18s ease; }
.result.is-top { background: #342c23; border-color: #a67b4b; }
.result.is-top .track { background: #564634; }
.result.is-top .bar { background: var(--accent); }
.result.is-top .result-caption, .result.is-top .result-pct { color: #f0d8b9; font-weight: 700; }
.status { margin: 10px 0 0; font-size: 12px; color: var(--muted); }
.status:empty { display: none; }
.class-section { border-top: 1px solid var(--border); margin-top: 18px; padding-top: 14px; }
.class-section h3 { margin: 0 0 10px; color: var(--ink); font-size: 14px; font-weight: 650; }
.class-list { display: flex; flex-wrap: wrap; gap: 5px; margin: 0; padding: 0; list-style: none; }
.class-list li { padding: 3px 8px; border: 1px solid #403e38; border-radius: 5px; color: #c4beb2; font-size: 12px; line-height: 1.45; text-transform: capitalize; background: #272623; }
@media(max-width: 800px) {
  .drawing-app { padding: 8px 4px 14px; }
  .app-header { margin-bottom: 12px; }
  .workspace { grid-template-columns: 1fr; gap: 12px; }
  .drawing-panel, .prediction-panel { padding: 10px; }
  .canvas-frame, .tools { max-width: 100%; }
  .tool { min-height: 44px; }
  .results { min-height: 0; }
  .empty-prediction { padding: 24px 0; }
}
@media(max-width: 460px) {
  .app-header h1 { font-size: clamp(24px, 6.4vw, 31px); letter-spacing: -.9px; }
  .app-header { gap: 5px; }
  .resolution { font-size: 10px; }
  .tools { gap: 5px; }
  .tool { padding: 8px 8px; }
  .brush-size { gap: 5px; min-width: 60px; margin: 0 1px; }
  .size { min-width: 42px; }
}
@media(max-width: 350px) {
  .app-header h1 { font-size: 22px; }
  .tools { display: grid; grid-template-columns: 1fr 1fr 1fr; }
  .brush-size { grid-row: 2; grid-column: 1 / -1; }
  .clear { margin-left: 0; }
}
@media(prefers-reduced-motion: reduce) { .bar { transition: none; } }
"""

JS = """
const canvas = element.querySelector('.drawing-canvas');
const ctx = canvas.getContext('2d', {willReadFrequently: true});
const brush = element.querySelector('.brush');
const eraser = element.querySelector('.eraser');
const size = element.querySelector('.size');
const clear = element.querySelector('.clear');
const hint = element.querySelector('.canvas-hint');
const emptyPrediction = element.querySelector('.empty-prediction');
const classList = element.querySelector('.class-list');
const status = element.querySelector('.status');
const results = element.querySelector('.results');
const classes = props.classes;
const side = props.side;
classes.forEach(name => {
  const item = document.createElement('li');
  item.textContent = name;
  classList.append(item);
});
const rows = Array.from({length: Math.min(5, classes.length)}, () => {
  const row = document.createElement('div');
  row.className = 'result';
  row.hidden = true;
  row.innerHTML = '<div class="result-caption"><span class="result-name"></span><span class="result-pct"></span></div><div class="track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="bar"></div></div>';
  results.append(row);
  return row;
});
const reduced = document.createElement('canvas');
reduced.width = reduced.height = side;
const reducedCtx = reduced.getContext('2d', {willReadFrequently: true});
reducedCtx.imageSmoothingEnabled = true;
reducedCtx.imageSmoothingQuality = 'high';

let erase = false;
let pointer = null;
let last = null;
let revision = 0, sentRevision = 0, generation = 0;
let predictionTimer = null, inFlight = false, lastRequest = -Infinity;

function selectTool(useEraser) {
  erase = useEraser;
  brush.setAttribute('aria-pressed', String(!erase));
  eraser.setAttribute('aria-pressed', String(erase));
}
brush.addEventListener('click', () => selectTool(false));
eraser.addEventListener('click', () => selectTool(true));

function releasePointer() {
  const activePointer = pointer;
  pointer = null;
  last = null;
  if (activePointer !== null && canvas.hasPointerCapture(activePointer)) {
    canvas.releasePointerCapture(activePointer);
  }
}

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [
    (event.clientX - rect.left) * canvas.width / rect.width,
    (event.clientY - rect.top) * canvas.height / rect.height
  ];
}

function stroke(a, b) {
  ctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
  ctx.lineWidth = Number(size.value) * canvas.width / side * (erase ? 2 : 1);
  ctx.strokeStyle = '#ffffff';
  ctx.fillStyle = '#ffffff';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  if (a[0] === b[0] && a[1] === b[1]) {
    ctx.arc(a[0], a[1], ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
  }
  hint.hidden = true;
  revision++;
  schedule();
}

canvas.addEventListener('pointerdown', event => {
  if (pointer !== null || event.button !== 0) return;
  event.preventDefault();
  pointer = event.pointerId;
  canvas.setPointerCapture(pointer);
  last = point(event);
  stroke(last, last);
});
canvas.addEventListener('pointermove', event => {
  if (pointer !== event.pointerId) return;
  const next = point(event);
  stroke(last, next);
  last = next;
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(name, event => {
    if (pointer !== event.pointerId) return;
    pointer = null;
    last = null;
    schedule();
  });
}

// Crop the ink, scale it uniformly and center it like the training drawings.
// Alpha supplies white strokes on black, regardless of the canvas display color.
function modelPixels() {
  const { width, height } = canvas;
  const pixels = ctx.getImageData(0, 0, width, height).data;
  let left = width, top = height, right = -1, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (pixels[(y * width + x) * 4 + 3] === 0) continue;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
  }
  if (right < left) return null;
  const w = right - left + 1, h = bottom - top + 1;
  const scale = side * 0.89 / Math.max(w, h);
  const destW = w * scale, destH = h * scale;
  reducedCtx.clearRect(0, 0, side, side);
  reducedCtx.drawImage(canvas, left, top, w, h, (side - destW) / 2, (side - destH) / 2, destW, destH);
  const rgba = reducedCtx.getImageData(0, 0, side, side).data;
  return Array.from({length: side * side}, (_, i) => rgba[i * 4 + 3]);
}

function showScores(scores) {
  emptyPrediction.hidden = Boolean(scores);
  const ranked = scores
    ? scores.map((score, index) => ({score, index})).sort((a, b) => b.score - a.score)
    : [];
  rows.forEach((row, rank) => {
    const entry = ranked[rank];
    row.hidden = !entry;
    if (!entry) return;
    const name = classes[entry.index];
    const percent = entry.score * 100;
    row.querySelector('.result-name').textContent = name;
    row.querySelector('.result-pct').textContent = percent.toFixed(1) + '%';
    row.querySelector('.bar').style.width = percent + '%';
    row.querySelector('.track').setAttribute('aria-label', name);
    row.querySelector('.track').setAttribute('aria-valuenow', percent.toFixed(1));
    row.classList.toggle('is-top', rank === 0);
  });
}

// Keep predictions live while drawing, with at most one request in flight.
function schedule() {
  if (inFlight || predictionTimer !== null || sentRevision === revision) return;
  const delay = Math.max(0, 160 - (performance.now() - lastRequest));
  predictionTimer = setTimeout(predict, delay);
}
async function predict() {
  predictionTimer = null;
  sentRevision = revision;
  const currentGeneration = generation;
  const pixels = modelPixels();
  if (!pixels) {
    hint.hidden = false;
    showScores(null);
    status.textContent = '';
    return;
  }
  inFlight = true;
  lastRequest = performance.now();
  try {
    const scores = await server.predict_drawing(pixels);
    if (generation === currentGeneration) {
      showScores(scores);
      status.textContent = '';
    }
  } catch (error) {
    if (generation === currentGeneration) status.textContent = 'Prediction failed. Check the model.';
    console.error(error);
  } finally {
    inFlight = false;
    schedule();
  }
}
clear.addEventListener('click', () => {
  releasePointer();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  hint.hidden = false;
  generation++;
  revision++;
  sentRevision = revision;
  clearTimeout(predictionTimer);
  predictionTimer = null;
  showScores(null);
  status.textContent = '';
  selectTool(false);
});

"""


def create_drawing_app(model, class_names, *, brush_size=2.0):
    """Build a Gradio app around an already-trained dense classifier."""
    if not 1 <= brush_size <= 6:
        raise ValueError("brush_size must be between 1 and 6")

    class_names = list(class_names)
    n_pixels = int(model.input_shape[-1])
    side = math.isqrt(n_pixels)
    if side * side != n_pixels:
        raise ValueError("Expected a flattened square image as the model input")
    if len(class_names) != model.output_shape[-1]:
        raise ValueError("Class names must match the model's output units")

    def predict_drawing(pixels):
        image = np.asarray(pixels, dtype=np.float32)
        if image.shape != (n_pixels,) or not np.all(np.isfinite(image)):
            raise ValueError(f"Expected {n_pixels} finite pixel values")
        image = np.clip(image, 0, 255) / 255.0
        if not image.any():
            return [0.0] * len(class_names)
        logits = np.asarray(model(image[None, :], training=False))[0]
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        return probabilities.tolist()

    with gr.Blocks(title="Guess my drawing", fill_width=True, analytics_enabled=False) as app:
        gr.HTML(
            html_template=HTML,
            css_template=CSS,
            js_on_load=JS,
            server_functions=[predict_drawing],
            classes=class_names,
            side=side,
            brush_size=brush_size,
            apply_default_css=False,
            container=False,
        )
    return app
