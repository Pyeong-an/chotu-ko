const base='https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const model='https://raw.githubusercontent.com/Pyeong-an/chotu-ko/7c462279fdeca16b224ea94e81c1630765bd2b2e/model/chotu-ko-v13.pyz';
async function init(){
 importScripts(base+'pyodide.js');
 const py=await loadPyodide({indexURL:base});
 const [r]=await Promise.all([fetch(model),py.loadPackage(['numpy','lzma'])]);
 if(!r.ok) throw Error('Model '+r.status);
 const data=await r.arrayBuffer();
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),n=>n.toString(16).padStart(2,'0')).join('');
 if(hash!=='b34ecc4dc53e5e4d275040851cfbc078f4ca79dc09392974be1ebb85fc46e0d0') throw Error('Model checksum');
 py.FS.writeFile('/voice.pyz',new Uint8Array(data));
 py.runPython(`
import sys, io, wave, numpy as np, zipfile, lzma
zipfile.lzma = lzma
sys.path.insert(0,'/voice.pyz')
from v13 import release
weights=release.load_weights('/voice.pyz')
def render(text,speed,shape,gliss):
    y=release.synth(*weights,text,speed,shape=shape,gliss=gliss)
    if not len(y) or not np.isfinite(y).all(): raise ValueError('audio')
    buf=io.BytesIO()
    with wave.open(buf,'wb') as f:
        f.setparams((1,2,24000,0,'NONE','none'))
        f.writeframes(np.rint(y.clip(-1,1)*32767).astype('<i2').tobytes())
    return buf.getvalue()
`);
 const render=py.globals.get('render');
 onmessage=({data:d})=>{
  try{
   const start=performance.now();
   const out=render(d.text,d.speed,d.shape,d.gliss);
   const bytes=out.toJs();out.destroy();
   postMessage({bytes,time:(performance.now()-start)/1000},[bytes.buffer]);
  }catch(e){console.error(e);postMessage({error:true})}
 };
 postMessage({ready:true});
}
init().catch(e=>{console.error(e);postMessage({failed:true})});
