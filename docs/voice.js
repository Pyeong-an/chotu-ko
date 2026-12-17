const base='https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const model='https://raw.githubusercontent.com/Pyeong-an/chotu-ko/3a346a98bae94e4f53a6c565f6da4cad8eb452d1/model/chotu-ko-v17.pyz';
const pool=[];
function call(worker, data, transfers=[]) {
  return new Promise((resolve,reject)=>{
    worker.onmessage=({data})=>data.error ? reject(Error(data.error)) : resolve(data);
    worker.onerror=()=>reject(Error('Decoder worker'));
    worker.postMessage(data,transfers);
  });
}
function copy(array){
  const view=array.getBuffer('f32');
  try {return view.data.slice()} finally {view.release()}
}
self.runBatch=async (inputs,count)=>{
  const view=inputs.getBuffer('f32');
  const n=view.data.length/count, parts=[];
  try {
    for(let j=0;j<count;j++) parts.push(view.data.slice(j*n,(j+1)*n));
  } finally {view.release()}
  const result=new Float32Array(count*n/16);
  await Promise.all(pool.map(async (worker,i)=>{
    for(let j=i;j<count;j+=pool.length){
      result.set(await call(worker,parts[j],[parts[j].buffer]),j*n/16);
    }
  }));
  return result;
};
self.emitPCM=array=>{
  const chunk=copy(array);
  postMessage({chunk},[chunk.buffer]);
};
async function get(url){
  const r=await fetch(url);
  if(!r.ok) throw Error(url+' '+r.status);
  return r;
}
async function accelerate(py){
  const [module,code]=await Promise.all([
    get('decoder.wasm?92afa040d32d').then(r=>r.arrayBuffer()).then(b=>WebAssembly.compile(b)),
    get('adapter.py.txt?094ef2c9938c').then(r=>r.text())
  ]);
  py.runPython(code);
  const array=py.runPython('packed(weights[1])');
  const params=copy(array);array.destroy();
  const n=Math.max(1,Math.min(4,navigator.hardwareConcurrency||2));
  await Promise.all(Array.from({length:n},async ()=>{
    const worker=new Worker('phase.js?de0bd9e19c79');
    pool.push(worker);
    await call(worker,{module,params});
  }));
}
async function init(){
 importScripts(base+'pyodide.js');
 const py=await loadPyodide({indexURL:base});
 const [r]=await Promise.all([get(model),py.loadPackage(['numpy','lzma'])]);
 const data=await r.arrayBuffer();
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),n=>n.toString(16).padStart(2,'0')).join('');
 if(hash!=='bd4cda41e1a160fd08b7b9fc117da1c6ef74ba5f07170115710de74fce4cc1d1') throw Error('Model checksum');
 py.FS.writeFile('/voice.pyz',new Uint8Array(data));
 py.runPython(`
import sys, numpy as np, zipfile, lzma
zipfile.lzma = lzma
sys.path.insert(0,'/voice.pyz')
from v17 import release
weights=release.load_weights('/voice.pyz')
`);
 let fast=false;
 try {await accelerate(py);fast=true}
 catch(e){console.warn('Using NumPy decoder',e);pool.forEach(w=>w.terminate());pool.length=0}
 py.runPython(`
from js import emitPCM
def emit(y):
    if len(y):
        if not np.isfinite(y).all(): raise ValueError('audio')
        emitPCM(np.ascontiguousarray(y,dtype='f'))
async def speak(text,speed,shape,gliss,fast):
    if fast:
        async for y in stream(*weights,text,speed,shape=shape,gliss=gliss):
            emit(y)
    else:
        for y in release.chunks(*weights,text,speed,shape=shape,gliss=gliss):
            emit(y)
`);
 const speak=py.globals.get('speak');
 let busy=false;
 onmessage=async ({data:d})=>{
  if(busy)return;
  busy=true;
  try{
   const start=performance.now();
   await speak(d.text,d.speed,d.shape,d.gliss,fast);
   postMessage({done:true,time:(performance.now()-start)/1000});
  }catch(e){console.error(e);postMessage({error:true})}
  finally {busy=false}
 };
 postMessage({ready:true,fast});
}
init().catch(e=>{console.error(e);postMessage({failed:true})});
