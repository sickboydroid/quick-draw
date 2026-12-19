// A dense neural network only needs matrix multiplication, ReLU and softmax.
export async function loadModel(onProgress = () => {}) {
  const [metadataResponse, weightsResponse] = await Promise.all([
    fetch(new URL('model.json', import.meta.url)),
    fetch(new URL('weights.bin', import.meta.url)),
  ]);
  if (!metadataResponse.ok || !weightsResponse.ok) {
    throw new Error('Unable to fetch model files');
  }
  const metadata = await metadataResponse.json();
  const expectedBytes = metadata.weightCount * Float32Array.BYTES_PER_ELEMENT;
  let buffer;

  if (weightsResponse.body) {
    const reader = weightsResponse.body.getReader();
    const bytes = new Uint8Array(expectedBytes);
    let received = 0;
    onProgress(0);
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (received + value.byteLength > expectedBytes) {
        await reader.cancel();
        throw new Error('Model weights do not match the metadata');
      }
      bytes.set(value, received);
      received += value.byteLength;
      onProgress(received / expectedBytes);
    }
    if (received !== expectedBytes) {
      throw new Error('Model weights do not match the metadata');
    }
    buffer = bytes.buffer;
  } else {
    buffer = await weightsResponse.arrayBuffer();
  }

  if (buffer.byteLength !== expectedBytes) {
    throw new Error('Model weights do not match the metadata');
  }
  onProgress(1);
  return { ...metadata, weights: new Float32Array(buffer) };
}

export function predictDrawing(pixels, model) {
  if (pixels.length !== model.side * model.side) {
    throw new Error('Incorrect image size');
  }
  let input = Float32Array.from(pixels, pixel => pixel / 255);
  for (const layer of model.layers) {
    // Keras stores Dense kernels as [input, output], in row-major order.
    const output = model.weights.slice(layer.biasOffset, layer.biasOffset + layer.units);
    for (let i = 0; i < input.length; i++) {
      const value = input[i];
      if (value === 0) continue;
      const row = layer.kernelOffset + i * layer.units;
      for (let j = 0; j < layer.units; j++) {
        output[j] += value * model.weights[row + j];
      }
    }
    if (layer.activation === 'relu') {
      for (let j = 0; j < output.length; j++) output[j] = Math.max(0, output[j]);
    }
    input = output;
  }
  const max = Math.max(...input);
  const exps = Array.from(input, value => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map(value => value / total);
}
