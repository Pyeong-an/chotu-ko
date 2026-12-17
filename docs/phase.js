// One worker owns its decoder memory. No shared buffers or input text.
let wasm;
onmessage = async ({data}) => {
  try {
    if (data.module) {
      wasm = (await WebAssembly.instantiate(data.module)).exports;
      if (data.params.length !== wasm.count()) throw Error('Model shape');
      new Float32Array(wasm.memory.buffer, wasm.weights(), wasm.count()).set(data.params);
      postMessage({ready:true});
      return;
    }
    const n = data.length/96;
    if (!Number.isInteger(n) || n<1 || n>1450) throw Error('Block length');
    new Float32Array(wasm.memory.buffer, wasm.input(), data.length).set(data);
    if (wasm.decode(n)!==n) throw Error('Invalid result');
    const y = new Float32Array(wasm.memory.buffer, wasm.output(), n*6).slice();
    postMessage(y,[y.buffer]);
  } catch (e) { postMessage({error:String(e)}); }
};
