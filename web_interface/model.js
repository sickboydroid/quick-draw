// Manage the browser's local inference worker. Only one prediction is in flight.
export function loadModel(onProgress = () => {}) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('inference-worker.js?v=3', import.meta.url));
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
        resolve({ side: data.side, labels: data.labels, predict });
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
