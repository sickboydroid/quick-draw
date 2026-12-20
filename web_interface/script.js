import { loadModel } from './model.js?v=6';

const element = document.querySelector('.drawing-app');
const loading = element.querySelector('.model-loading');
const loadingMessage = element.querySelector('.loading-message');
const loadingProgress = element.querySelector('.loading-progress');
const loadingPercent = element.querySelector('.loading-percent');
const emptyPrediction = element.querySelector('.empty-prediction');
const modelId = document.body.dataset.model;
const modelLinks = element.querySelector('.model-links');

async function showModelLinks() {
  const response = await fetch('models.json', {cache: 'no-cache'});
  if (!response.ok) throw new Error('Unable to fetch the model list');
  for (const entry of await response.json()) {
    const link = document.createElement('a');
    link.href = entry.id === '200' ? './' : entry.id + '/';
    link.textContent = entry.name;
    if (entry.id === modelId) link.setAttribute('aria-current', 'page');
    modelLinks.append(link);
  }
}
showModelLinks().catch(console.error);

let model;
try {
  model = await loadModel(modelId, fraction => {
    if (!loading) return;
    const percent = Math.floor(fraction * 100);
    loadingProgress.value = percent;
    loadingPercent.textContent = `${percent}%`;
    if (percent === 100) loadingMessage.textContent = 'Preparing model…';
  });
} catch (error) {
  if (loading) {
    loadingMessage.textContent = 'Unable to load the model. Reload to try again.';
    loadingProgress.hidden = true;
    loadingPercent.hidden = true;
  }
  emptyPrediction.textContent = 'Unable to load the model. Reload to try again.';
  console.error(error);
  throw error;
}

const canvas = element.querySelector('.drawing-canvas');
const ctx = canvas.getContext('2d', {willReadFrequently: true});
const brush = element.querySelector('.brush');
const eraser = element.querySelector('.eraser');
const size = element.querySelector('.size');
const clear = element.querySelector('.clear');
const hint = element.querySelector('.canvas-hint');
const classTracks = element.querySelectorAll('.class-track');
const classCount = element.querySelector('.class-count');
const status = element.querySelector('.status');
const results = element.querySelector('.results');
const classes = model.labels;
const side = model.side;
if (classTracks.length && classCount) {
  classCount.textContent = `${classes.length} categories`;

  // Shuffle once and give each row a different part of the vocabulary.
  const vocabulary = [...classes];
  for (let i = vocabulary.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [vocabulary[i], vocabulary[j]] = [vocabulary[j], vocabulary[i]];
  }
  for (const [index, track] of classTracks.entries()) {
    const strip = document.createElement('div');
    strip.className = 'class-strip';
    for (const word of vocabulary.filter((_, i) => i % classTracks.length === index)) {
      const item = document.createElement('span');
      item.textContent = word;
      strip.append(item);
    }
    track.append(strip, strip.cloneNode(true));
    // Keep the speed consistent regardless of label lengths or screen width.
    track.style.animationDuration = `${strip.getBoundingClientRect().width / 22}s`;
  }
}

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
  return Uint8Array.from({length: side * side}, (_, i) => rgba[i * 4 + 3]);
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
    const scores = await model.predict(pixels);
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

if (loading) loading.hidden = true;
hint.hidden = false;
emptyPrediction.textContent = 'Predictions appear here.';
for (const control of [brush, eraser, size, clear]) control.disabled = false;
