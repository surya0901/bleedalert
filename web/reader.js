// Reads scans off the main thread, so the page keeps moving while the model works.
// Same model, preprocessing and heatmap as the Python app, on ONNX Runtime Web. Nothing leaves the browser.
importScripts('vendor/dicomParser.min.js', 'vendor/ort.wasm.min.js', 'preprocess.js', 'phantom.js');
ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
ort.env.wasm.numThreads = 1; // GitHub Pages has no cross-origin isolation

const ready = ort.InferenceSession.create('model.onnx', { executionProviders: ['wasm'] });
ready.then(() => postMessage({ type: 'ready' }), (e) => postMessage({ type: 'failed', message: e.message }));

async function read(rgb, tensor, about) {
  const session = await ready;
  const out = await session.run({ image: new ort.Tensor('float32', tensor, [1, 3, 256, 256]) });
  const image = new Uint8ClampedArray(rgb);
  const scores = Array.from(out.probs.data);
  const heat = Float32Array.from(out.cam.data);
  postMessage({ type: 'slice', ...about, scores, image, heat }, [image.buffer, heat.buffer]);
}

let line = Promise.resolve();
onmessage = ({ data }) => {
  line = line.then(async () => {
    try {
      if (data.type === 'head') {
        for (let n = 0; n < data.slices; n++) {
          // Top of the head first, the way it is read.
          const i = data.slices - 1 - n;
          const hu = Phantom.slice(data.kind, -0.95 + (i * 1.9) / (data.slices - 1), i * 31 + data.seed);
          const size = Phantom.SIZE;
          const rgb = BleedPre.resizeRGB(BleedPre.windowRGB(hu, size * size), size, size, 256, 256);
          await read(rgb, BleedPre.toTensor(rgb), { study: data.study, place: i, name: `slice ${n + 1}` });
        }
        postMessage({ type: 'done', study: data.study });
      } else if (data.type === 'file') {
        const pre = BleedPre.fromDicom(data.buffer, dicomParser);
        await read(pre.rgb, pre.tensor, { study: pre.studyUid || data.name, place: data.place, name: data.name, own: true });
        if (data.last) postMessage({ type: 'done', study: pre.studyUid || data.name });
      }
    } catch (e) {
      postMessage({ type: 'unreadable', name: data.name, message: e.message });
    }
  });
};
