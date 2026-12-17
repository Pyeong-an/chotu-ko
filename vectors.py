"""Export golden audio for a native port. Run after unpacking, from any directory."""
from pathlib import Path
import os,sys,hashlib,json,wave
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
source='edit' if '--edit' in sys.argv else 'original'
out=ROOT/'vectors'/source
out.mkdir(parents=True,exist_ok=True)
base=ROOT/'model/chotu-ko-v13.pyz'
if hashlib.sha256(base.read_bytes()).hexdigest()!='b34ecc4dc53e5e4d275040851cfbc078f4ca79dc09392974be1ebb85fc46e0d0':raise SystemExit('V13 checksum mismatch')
sys.path.insert(0,str(base if source=='original' else ROOT/'engine'))
from v13 import release as r
w=r.load_weights(base)
records=[]
for i,case in enumerate(json.loads((ROOT/'cases.json').read_text('utf8'))):
    trace=[]
    opts=dict(context=case.get('context',''),speed=case.get('speed',1.))
    blocks=list(r.chunks(*w,case['text'],trace=trace,**opts))
    raw=np.concatenate(blocks)
    assert np.isfinite(raw).all()
    y=raw*min(1.,.955/max(.001,float(abs(raw).max())))
    pcm=np.rint(y.clip(-1,1)*32767).astype('<i2').tobytes()
    name=f'{i:02}.wav'
    with wave.open(str(out/name),'wb') as f:
        f.setparams((1,2,24000,0,'NONE','none'))
        f.writeframes(pcm)
    clauses=[{k:a[k] for k in ('words','spans','durations','role','mood','focus') if k in a} for a in trace]
    records.append(dict(**case,wav=name,frames=len(y),rate=24000,block_samples=[len(b) for b in blocks],
                        pcm_sha256=hashlib.sha256(pcm).hexdigest(),clauses=clauses))
(out/'manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,default=lambda v:v.tolist()),encoding='utf8')
print(source,len(records),out)

