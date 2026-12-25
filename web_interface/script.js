import { loadModel } from './model.js?v=8';

const element = document.querySelector('.drawing-app');
const loading = element.querySelector('.model-loading');
const loadingMessage = element.querySelector('.loading-message');
const loadingProgress = element.querySelector('.loading-progress');
const loadingPercent = element.querySelector('.loading-percent');
const emptyPrediction = element.querySelector('.empty-prediction');
const defaultModelId = document.body.dataset.model;
const modelPicker = element.querySelector('.model-picker');
const modelToggle = element.querySelector('.model-toggle');
const modelCurrent = element.querySelector('.model-current');
const modelMenu = element.querySelector('.model-menu');
const modelCatalog = new Map();
const touchPointer = matchMedia('(pointer: coarse)');
let selectedModelId = defaultModelId;
let loadingModel = false;
let model = null;
let classes = [];
let side = 64;

function closeModelMenu() {
  modelMenu.hidden = true;
  modelToggle.setAttribute('aria-expanded', 'false');
}

modelToggle.addEventListener('click', event => {
  event.stopPropagation();
  const nextOpen = modelMenu.hidden;
  modelMenu.hidden = !nextOpen;
  modelToggle.setAttribute('aria-expanded', String(nextOpen));
});

document.addEventListener('click', event => {
  if (!modelMenu.hidden && !modelPicker.contains(event.target)) closeModelMenu();
});

document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !modelMenu.hidden) closeModelMenu();
});

async function showModelOptions() {
  const response = await fetch('models.json', {cache: 'no-cache'});
  if (!response.ok) throw new Error('Unable to fetch the model list');
  for (const entry of await response.json()) {
    modelCatalog.set(entry.id, entry);
    const button = document.createElement('button');
    button.type = 'button';
    button.role = 'menuitemradio';
    button.dataset.model = entry.id;
    const label = document.createElement('span');
    label.className = 'model-label';
    const number = document.createElement('span');
    number.className = 'model-number';
    number.textContent = entry.count;
    label.textContent = entry.name.slice(String(entry.count).length).trim() || 'categories';
    const text = document.createElement('span');
    text.append(number, ' ', label);
    button.setAttribute('aria-label', entry.name);
    button.append(text);
    button.addEventListener('click', () => {
      closeModelMenu();
      switchModel(entry.id);
    });
    modelMenu.append(button);
  }
  updateModelOptions();
  if (!model) setCategories(modelCatalog.get(selectedModelId)?.labels || []);
}

function updateModelOptions() {
  const active = modelCatalog.get(selectedModelId);
  modelCurrent.textContent = active ? active.count : selectedModelId;
  modelToggle.setAttribute('aria-label', active ? `Switch model (${active.name})` : 'Switch model');
  for (const button of modelMenu.querySelectorAll('button')) {
    button.disabled = loadingModel;
    button.setAttribute('aria-checked', String(button.dataset.model === selectedModelId));
  }
}

const canvas = element.querySelector('.drawing-canvas');
const ctx = canvas.getContext('2d', {willReadFrequently: true});
const brush = element.querySelector('.brush');
const eraser = element.querySelector('.eraser');
// Matches download/download_data.py stroke thickness so sketches stay in-distribution.
const BRUSH_SIZE = 3.5;
const clear = element.querySelector('.clear');
const hint = element.querySelector('.canvas-hint');
const classSection = element.querySelector('.class-section');
const classBrowse = element.querySelector('.class-browse');
const classCount = element.querySelector('.class-count');
const promptCurrent = element.querySelector('.prompt-current');
const promptExtras = element.querySelector('.prompt-extras');
const promptFeedback = element.querySelector('.prompt-feedback');
const promptSuggestions = element.querySelector('.prompt-suggestions');
const categoryDialog = element.querySelector('.category-dialog');
const dialogTitle = element.querySelector('#category-dialog-title');
const dialogClose = element.querySelector('.dialog-close');
const dialogSearch = element.querySelector('.dialog-search');
const dialogList = element.querySelector('.dialog-list');
const status = element.querySelector('.status');
const results = element.querySelector('.results');

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const PROMPT_INTERVAL_MS = 4500;
let currentPrompt = '';
let lastRanked = [];
let promptTimer = null;
let promptSwapTimer = null;
let promptHovered = false;
let promptPinned = false;
let promptMatched = false;

function stopPromptRotation() {
  clearInterval(promptTimer);
  promptTimer = null;
}

function canAutoRotatePrompt() {
  return (
    classes.length > 1 &&
    !reducedMotion.matches &&
    !document.hidden &&
    !categoryDialog.open &&
    !promptHovered &&
    !promptPinned &&
    !lastRanked.length &&
    pointer === null
  );
}

function startPromptRotation() {
  stopPromptRotation();
  if (reducedMotion.matches || classes.length <= 1) return;
  promptTimer = setInterval(() => {
    if (canAutoRotatePrompt()) setPrompt(pickRandomPrompt(), { animate: true });
  }, PROMPT_INTERVAL_MS);
}

function pickRandomPrompt(exclude = currentPrompt) {
  if (!classes.length) return '';
  if (classes.length === 1) return classes[0];
  let pick = exclude;
  while (pick === exclude) {
    pick = classes[Math.floor(Math.random() * classes.length)];
  }
  return pick;
}

function setPrompt(name, { animate = false, pin = false } = {}) {
  clearTimeout(promptSwapTimer);
  promptPinned = pin;
  const apply = () => {
    currentPrompt = name || '';
    promptCurrent.textContent = currentPrompt || '—';
    promptCurrent.classList.remove('is-swapping');
    promptExtras.classList.remove('is-swapping');
    renderPromptSuggestions();
    updatePromptFeedback(lastRanked);
    if (categoryDialog.open) renderDialogList(dialogSearch.value);
  };
  if (animate && !reducedMotion.matches && currentPrompt) {
    promptCurrent.classList.add('is-swapping');
    promptExtras.classList.add('is-swapping');
    promptSwapTimer = setTimeout(apply, 200);
  } else {
    apply();
  }
}

function renderPromptSuggestions() {
  promptSuggestions.replaceChildren();
  if (classes.length <= 1) {
    promptExtras.textContent = '';
    return;
  }
  const pool = classes.filter(name => name !== currentPrompt);
  const picks = [];
  const target = Math.min(4, pool.length);
  while (picks.length < target) {
    const idx = Math.floor(Math.random() * pool.length);
    const word = pool.splice(idx, 1)[0];
    picks.push(word);
  }
  promptExtras.textContent = picks.slice(0, 2).map(word => `· ${word}`).join(' ');
  for (const word of picks) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'prompt-chip';
    chip.textContent = word;
    chip.addEventListener('click', () => setPrompt(word, { animate: true, pin: true }));
    promptSuggestions.append(chip);
  }
}

function updatePromptFeedback(ranked = []) {
  lastRanked = ranked;
  promptCurrent.classList.remove('is-close', 'is-hit');
  promptFeedback.classList.remove('is-close', 'is-hit');
  if (!currentPrompt) {
    promptMatched = false;
    promptFeedback.textContent = '';
    return;
  }
  if (!ranked.length) {
    promptFeedback.textContent = promptPinned
      ? 'Selected prompt — clear after matching to get a new one.'
      : 'Cycles automatically until you start drawing.';
    return;
  }
  const top5 = ranked.slice(0, 5);
  const rank = top5.findIndex(entry => classes[entry.index] === currentPrompt);
  if (rank === 0) {
    promptMatched = true;
    promptCurrent.classList.add('is-hit');
    promptFeedback.classList.add('is-hit');
    promptFeedback.textContent = `✓ Nailed it! Top guess (${(top5[0].score * 100).toFixed(0)}%)`;
  } else if (rank > 0) {
    promptMatched = false;
    promptCurrent.classList.add('is-close');
    promptFeedback.classList.add('is-close');
    promptFeedback.textContent = `Almost — #${rank + 1} in top 5 (${(top5[rank].score * 100).toFixed(0)}%)`;
  } else {
    promptMatched = false;
    promptFeedback.textContent = 'Keep sketching — not in the top 5 yet.';
  }
}

const dialogEmpty = document.createElement('p');
dialogEmpty.className = 'dialog-empty';
let dialogCards = [];

function buildDialogCards() {
  dialogCards = [];
  dialogList.replaceChildren();
  const sorted = [...classes].sort((a, b) => a.localeCompare(b));
  const fragment = document.createDocumentFragment();
  for (const name of sorted) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'dialog-item';
    button.setAttribute('role', 'listitem');

    const img = document.createElement('img');
    img.loading = 'lazy';
    img.decoding = 'async';
    img.width = img.height = 64;
    img.alt = '';
    img.src = `examples/${encodeURIComponent(name)}.png`;

    const label = document.createElement('span');
    label.textContent = name;

    button.append(img, label);
    button.addEventListener('click', () => {
      setPrompt(name, { animate: true, pin: true });
      categoryDialog.close();
    });
    fragment.append(button);
    dialogCards.push({ button, name, lower: name.toLowerCase() });
  }
  dialogList.append(fragment, dialogEmpty);
  dialogEmpty.hidden = true;
}

function renderDialogList(filterText = '') {
  const query = filterText.trim().toLowerCase();
  let visible = 0;
  for (const item of dialogCards) {
    const matches = !query || item.lower.includes(query);
    item.button.hidden = !matches;
    item.button.classList.toggle('is-active', item.name === currentPrompt);
    if (matches) visible++;
  }
  dialogEmpty.hidden = visible > 0;
  if (!visible) dialogEmpty.textContent = `No categories match "${filterText.trim()}".`;
}

function setCategories(labels) {
  if (labels.length === classes.length && labels.every((label, i) => label === classes[i])) return;
  classes = labels;
  const hasClasses = classes.length > 0;
  classCount.textContent = hasClasses ? `${classes.length} categories` : '';
  dialogTitle.textContent = hasClasses ? `${classes.length} categories` : 'What I can guess';
  classBrowse.disabled = !hasClasses;
  buildDialogCards();
  setPrompt(hasClasses ? (classes.includes(currentPrompt) ? currentPrompt : pickRandomPrompt('')) : '');
  startPromptRotation();
}

classSection.addEventListener('pointerenter', () => { promptHovered = true; });
classSection.addEventListener('pointerleave', () => { promptHovered = false; });
classBrowse.addEventListener('click', () => {
  dialogSearch.value = '';
  renderDialogList('');
  categoryDialog.showModal();
  if (!touchPointer.matches) dialogSearch.focus();
});
dialogClose.addEventListener('click', () => categoryDialog.close());
dialogSearch.addEventListener('input', () => renderDialogList(dialogSearch.value));
categoryDialog.addEventListener('click', event => {
  if (event.target === categoryDialog) categoryDialog.close();
});
reducedMotion.addEventListener('change', startPromptRotation);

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
  ctx.lineWidth = BRUSH_SIZE * canvas.width / side * (erase ? 2 : 1);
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
  const scale = side * 0.84 / Math.max(w, h);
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
  updatePromptFeedback(ranked);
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
  if (promptMatched) {
    promptMatched = false;
    setPrompt(pickRandomPrompt(), { animate: true, pin: false });
  }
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

  for (const control of [brush, eraser, clear]) control.disabled = true;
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
    for (const control of [brush, eraser, clear]) control.disabled = false;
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
