// The worker keeps the CNN's inference work off the drawing interaction thread.
let model;

async function initializeBackend() {
  importScripts('vendor/tf-core.min.js');
  try {
    importScripts('vendor/tf-backend-wasm.min.js');
    tf.wasm.setWasmPaths(new URL('vendor/', self.location.href).href);
    if (await tf.setBackend('wasm')) {
      await tf.ready();
      return;
    }
  } catch (error) {
    console.warn('WASM backend unavailable', error);
  }
  importScripts('vendor/tf-backend-cpu.min.js');
  await tf.setBackend('cpu');
  await tf.ready();
}

async function readWeights(response, expectedBytes) {
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength !== expectedBytes) throw new Error('Incorrect model weight size');
    return new Int16Array(buffer);
  }

  const reader = response.body.getReader();
  const bytes = new Uint8Array(expectedBytes);
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.byteLength > expectedBytes) {
      await reader.cancel();
      throw new Error('Incorrect model weight size');
    }
    bytes.set(value, received);
    received += value.byteLength;
    postMessage({ type: 'progress', fraction: received / expectedBytes });
  }
  if (received !== expectedBytes) throw new Error('Incorrect model weight size');
  return new Int16Array(bytes.buffer);
}

async function fetchModelAssets(modelId) {
  const directory = new URL('models/' + encodeURIComponent(modelId) + '/', self.location.href);
  const [metadataResponse, weightsResponse] = await Promise.all([
    fetch(new URL('model.json?v=2', directory), {cache: 'no-cache'}),
    fetch(new URL('weights.i16.bin', directory), {cache: 'no-cache'})
  ]);
  if (!metadataResponse.ok || !weightsResponse.ok) throw new Error('Unable to fetch model files');
  const metadata = await metadataResponse.json();
  if (metadata.weightEncoding !== 'int16') throw new Error('Unsupported weight encoding');
  const values = await readWeights(weightsResponse, metadata.weightCount * 2);
  postMessage({ type: 'progress', fraction: 1 });
  return { metadata, values };
}

async function loadModel() {
  const modelId = new URL(self.location.href).searchParams.get('model') || '200';
  const [{metadata, values}] = await Promise.all([
    fetchModelAssets(modelId),
    initializeBackend()
  ]);

  const layers = metadata.layers.map(layer => {
    if (layer.type !== 'conv2d' && layer.type !== 'dense') return layer;
    const kernelValues = Float32Array.from(values.subarray(layer.kernelOffset, layer.biasOffset), value => value * layer.kernelScale);
    const biasValues = Float32Array.from(values.subarray(layer.biasOffset, layer.biasOffset + layer.biasSize), value => value * layer.biasScale);
    return {
      ...layer,
      kernel: tf.tensor(kernelValues, layer.kernelShape),
      bias: tf.tensor1d(biasValues)
    };
  });
  model = { ...metadata, layers };
  // Pay the first-inference setup cost before enabling the canvas.
  predict(new Uint8Array(model.side * model.side));
  postMessage({ type: 'ready', side: model.side, labels: model.labels, backend: tf.getBackend() });
}

function predict(pixels) {
  if (pixels.length !== model.side * model.side) throw new Error('Incorrect image size');
  return tf.tidy(() => {
    let input = tf.tensor(Float32Array.from(pixels, pixel => pixel / 255), [1, ...model.inputShape]);
    for (const layer of model.layers) {
      if (layer.type === 'conv2d') {
        input = tf.add(tf.conv2d(input, layer.kernel, layer.strides, layer.padding), layer.bias);
      } else if (layer.type === 'maxPool2d') {
        input = tf.maxPool(input, layer.poolSize, layer.strides, layer.padding);
      } else if (layer.type === 'flatten') {
        input = tf.reshape(input, [1, -1]);
      } else if (layer.type === 'dense') {
        input = tf.add(tf.matMul(input, layer.kernel), layer.bias);
      } else {
        throw new Error(`Unsupported layer: ${layer.type}`);
      }
      if (layer.activation === 'relu') input = tf.relu(input);
    }
    return Array.from(tf.softmax(input).dataSync());
  });
}

self.onmessage = ({ data }) => {
  if (data.type !== 'predict') return;
  try {
    postMessage({ type: 'prediction', scores: predict(data.pixels) });
  } catch (error) {
    postMessage({ type: 'predictionError', message: String(error) });
  }
};

loadModel().catch(error => postMessage({ type: 'loadError', message: String(error) }));
