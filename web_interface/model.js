// Manage the browser's local inference worker. Only one prediction is in flight.
export function loadModel(modelId = '200', onProgress = () => {}) {
  return new Promise((resolve, reject) => {
    const workerURL = new URL('inference-worker.js?v=7', import.meta.url);
    workerURL.searchParams.set('model', modelId);
    const worker = new Worker(workerURL);
    let pending = null;
    let failure = null;
    let ready = false;

    function fail(error) {
      failure = error;
      if (pending) {
        pending.reject(error);
        pending = null;
      }
      if (!ready) reject(error);
      worker.terminate();
    }

    function predict(pixels) {
      if (failure) return Promise.reject(failure);
      if (pending) return Promise.reject(new Error('Already predicting'));
      return new Promise((resolve, reject) => {
        pending = { resolve, reject };
        worker.postMessage({ type: 'predict', pixels });
      });
    }

    worker.onmessage = ({ data }) => {
      if (data.type === 'progress') {
        onProgress(data.fraction);
      } else if (data.type === 'ready') {
        ready = true;
        resolve({
          side: data.side,
          labels: data.labels,
          predict,
          dispose: () => fail(new Error('Model unloaded'))
        });
      } else if (data.type === 'prediction' || data.type === 'predictionError') {
        const request = pending;
        pending = null;
        if (data.type === 'prediction') request?.resolve(data.scores);
        else request?.reject(new Error(data.message));
      } else if (data.type === 'loadError') {
        fail(new Error(data.message));
      }
    };
    worker.onerror = event => fail(new Error(event.message || 'Inference worker failed'));
  });
}
