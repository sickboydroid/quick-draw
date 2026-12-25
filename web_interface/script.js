import { loadModel } from './model.js?v=8';

const element = document.querySelector('.drawing-app');
const loading = element.querySelector('.model-loading');
const loadingMessage = element.querySelector('.loading-message');
const loadingProgress = element.querySelector('.loading-progress');
const loadingPercent = element.querySelector('.loading-percent');
const emptyPrediction = element.querySelector('.empty-prediction');
const defaultModelId = document.body.dataset.model;
const modelLinks = element.querySelector('.model-links');
const modelCatalog = new Map();
const compactLayout = matchMedia('(max-width: 760px), (max-height: 500px) and (pointer: coarse)');
const touchPointer = matchMedia('(pointer: coarse)');
let selectedModelId = defaultModelId;
let loadingModel = false;
let model = null;
let classes = [];
let side = 64;

async function showModelOptions() {
  const response = await fetch('models.json', {cache: 'no-cache'});
  if (!response.ok) throw new Error('Unable to fetch the model list');
  for (const entry of await response.json()) {
    modelCatalog.set(entry.id, entry);
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.model = entry.id;
    const number = document.createElement('span');
    number.className = 'model-number';
    number.textContent = entry.count;
    const label = document.createElement('span');
    label.className = 'model-label';
    label.textContent = entry.name.slice(String(entry.count).length).trim();
    button.setAttribute('aria-label', entry.name);
    button.append(number, ' ', label);
    button.addEventListener('click', () => switchModel(entry.id));
    modelLinks.append(button);
  }
  updateModelOptions();
  if (!model) setCategories(modelCatalog.get(selectedModelId)?.labels || []);
}

function updateModelOptions() {
  for (const button of modelLinks.querySelectorAll('button')) {
    button.disabled = loadingModel;
    button.setAttribute('aria-pressed', String(button.dataset.model === selectedModelId));
  }
}

const canvas = element.querySelector('.drawing-canvas');
const ctx = canvas.getContext('2d', {willReadFrequently: true});
const brush = element.querySelector('.brush');
const eraser = element.querySelector('.eraser');
const size = element.querySelector('.size');
let brushSizeAdjusted = false;

function setDefaultBrushSize() {
  if (!brushSizeAdjusted) size.value = compactLayout.matches || touchPointer.matches ? '1.5' : '2';
}

size.addEventListener('input', () => { brushSizeAdjusted = true; });
setDefaultBrushSize();
const clear = element.querySelector('.clear');
const hint = element.querySelector('.canvas-hint');
const classTracks = element.querySelectorAll('.class-track');
const classWindow = element.querySelector('.class-window');
const classCount = element.querySelector('.class-count');
const status = element.querySelector('.status');
const results = element.querySelector('.results');
function setCategories(labels) {
  if (labels.length === classes.length && labels.every((label, i) => label === classes[i])) return;
  classes = labels;
  showCategories();
}

function showCategories() {
  classCount.textContent = classes.length ? `${classes.length} categories` : '';

  // Shuffle once and give each row a different part of the vocabulary.
  const vocabulary = [...classes];
  for (let i = vocabulary.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [vocabulary[i], vocabulary[j]] = [vocabulary[j], vocabulary[i]];
  }
  const rowCount = classTracks.length;
  for (const [index, track] of classTracks.entries()) {
    track.parentElement.hidden = index >= rowCount;
    track.replaceChildren();
    if (!classes.length || index >= rowCount) continue;
    const strip = document.createElement('div');
    strip.className = 'class-strip';
    for (const word of vocabulary.filter((_, i) => i % rowCount === index)) {
      const item = document.createElement('span');
      item.textContent = word;
      strip.append(item);
    }
    track.append(strip);
  }
  layoutCategoryRows();
}

function layoutCategoryRows() {
  for (const track of classTracks) {
    const row = track.parentElement;
    track.style.animationName = 'none';
    row.classList.remove('is-scrolling');
    const strip = track.firstElementChild;
    if (!strip) continue;
    track.replaceChildren(strip);

    if (strip.getBoundingClientRect().width > row.clientWidth) {
      row.classList.add('is-scrolling');
      track.append(strip.cloneNode(true));
      track.style.animationDuration = `${strip.getBoundingClientRect().width / 22}s`;
      track.style.animationName = '';
    }
  }
}

let categoryWidth = 0;
new ResizeObserver(([entry]) => {
  const width = entry.contentRect.width;
  if (width !== categoryWidth) {
    categoryWidth = width;
    layoutCategoryRows();
  }
}).observe(classWindow);
compactLayout.addEventListener('change', setDefaultBrushSize);
touchPointer.addEventListener('change', setDefaultBrushSize);

const rows = Array.from({length: 5}, () => {
  const row = document.createElement('div');
  row.className = 'result';
  row.hidden = true;
  row.innerHTML = '<div class="result-caption"><span class="result-name"></span><span class="result-pct"></span></div><div class="track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="bar"></div></div>';
  results.append(row);
  return {
    element: row,
    name: row.querySelector('.result-name'),
    percent: row.querySelector('.result-pct'),
    track: row.querySelector('.track'),
    bar: row.querySelector('.bar')
  };
});
const reduced = document.createElement('canvas');
reduced.width = reduced.height = side;
const reducedCtx = reduced.getContext('2d', {willReadFrequently: true});
reducedCtx.imageSmoothingEnabled = true;
reducedCtx.imageSmoothingQuality = 'high';

let erase = false;
let pointer = null;
let last = null;
let activeRect = null;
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
  activeRect = null;
  if (activePointer !== null && canvas.hasPointerCapture(activePointer)) {
    canvas.releasePointerCapture(activePointer);
  }
}

function point(event, rect = canvas.getBoundingClientRect()) {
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
  if (!model || pointer !== null || event.button !== 0) return;
  event.preventDefault();
  pointer = event.pointerId;
  canvas.setPointerCapture(pointer);
  activeRect = canvas.getBoundingClientRect();
  last = point(event, activeRect);
  stroke(last, last);
});
canvas.addEventListener('pointermove', event => {
  if (pointer !== event.pointerId) return;
  const rect = activeRect || (activeRect = canvas.getBoundingClientRect());
  const coalesced = event.getCoalescedEvents?.() || [];
  for (const sample of coalesced.length ? coalesced : [event]) {
    const next = point(sample, rect);
    stroke(last, next);
    last = next;
  }
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(name, event => {
    if (pointer !== event.pointerId) return;
    pointer = null;
    last = null;
    activeRect = null;
    schedule(true);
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
    row.element.hidden = !entry;
    if (!entry) return;
    const name = classes[entry.index];
    const percent = (entry.score * 100).toFixed(1);
    if (row.name.textContent !== name) {
      row.name.textContent = name;
      row.track.setAttribute('aria-label', name);
    }
    row.percent.textContent = percent + '%';
    row.bar.style.transform = `scaleX(${entry.score})`;
    row.track.setAttribute('aria-valuenow', percent);
    row.element.classList.toggle('is-top', rank === 0);
  });
}

// Keep predictions live while drawing, with at most one request in flight.
function schedule(immediate = false) {
  if (!model || inFlight || sentRevision === revision) return;
  if (predictionTimer !== null) {
    if (!immediate) return;
    clearTimeout(predictionTimer);
  }
  const delay = immediate ? 0 : Math.max(0, 100 - (performance.now() - lastRequest));
  predictionTimer = setTimeout(predict, delay);
}
async function predict() {
  predictionTimer = null;
  const currentModel = model;
  if (!currentModel) return;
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
    const scores = await currentModel.predict(pixels);
    if (generation === currentGeneration) {
      showScores(scores);
      status.textContent = '';
    }
  } catch (error) {
    if (generation === currentGeneration) {
      status.textContent = 'Prediction failed. Check the model.';
      console.error(error);
    }
  } finally {
    if (model === currentModel) {
      inFlight = false;
      schedule(pointer === null);
    }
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

async function switchModel(modelId) {
  if (loadingModel || (model && modelId === selectedModelId)) return;

  loadingModel = true;
  selectedModelId = modelId;
  updateModelOptions();

  releasePointer();
  clearTimeout(predictionTimer);
  predictionTimer = null;
  generation++;
  inFlight = false;
  if (model) model.dispose();
  model = null;
  setCategories(modelCatalog.get(modelId)?.labels || []);
  showScores(null);
  status.textContent = '';

  for (const control of [brush, eraser, size, clear]) control.disabled = true;
  hint.hidden = true;
  loading.hidden = false;
  loadingMessage.textContent = 'Loading model…';
  loadingProgress.removeAttribute('value');
  loadingProgress.hidden = false;
  loadingPercent.textContent = '';
  loadingPercent.hidden = false;
  emptyPrediction.textContent = 'Loading model…';

  try {
    model = await loadModel(modelId, fraction => {
      const percent = Math.floor(fraction * 100);
      loadingProgress.value = percent;
      loadingPercent.textContent = `${percent}%`;
      if (percent === 100) loadingMessage.textContent = 'Preparing model…';
    });
    setCategories(model.labels);
    side = model.side;
    reduced.width = reduced.height = side;
    reducedCtx.imageSmoothingEnabled = true;
    reducedCtx.imageSmoothingQuality = 'high';

    loading.hidden = true;
    for (const control of [brush, eraser, size, clear]) control.disabled = false;
    emptyPrediction.textContent = 'Predictions appear here.';
    revision++;
    schedule(true);
  } catch (error) {
    loadingMessage.textContent = 'Unable to load the model. Select a model to retry.';
    loadingProgress.hidden = true;
    loadingPercent.hidden = true;
    emptyPrediction.textContent = 'Unable to load the model.';
    console.error(error);
  } finally {
    loadingModel = false;
    updateModelOptions();
  }
}

showModelOptions().catch(console.error);
switchModel(defaultModelId);
