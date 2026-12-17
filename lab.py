"""Local A/B lab. No browser-supplied paths. A clean process loads each edit."""
import io, os, sys, json, wave, subprocess, hashlib, zipfile, math
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'model/chotu-ko-v13.pyz'
SRC=ROOT/'engine'
HOST='127.0.0.1:18779'
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[k]='1'

def parse(body):
    d=json.loads(body)
    if not isinstance(d,dict):raise ValueError()
    text=d['text'].strip()
    ctx=d.get('context','').strip()
    speed=float(d.get('speed',1))
    mode=d.get('mode','edit')
    if not 1<=len(text)<=400 or len(ctx)>160 or not .65<=speed<=1.5 or mode not in ('edit','original'):
        raise ValueError()
    opts={}
    if mode=='edit':
        for k,low,high in [('shape',0,1.5),('gliss',0,1)]:
            if k in d:
                value=float(d[k])
                if not low<=value<=high:raise ValueError()
                opts[k]=value
    return text,ctx,speed,mode,opts

def child():
    text,ctx,speed,mode,opts=parse(sys.stdin.buffer.read())
    sys.path.insert(0,str(BASE if mode=='original' else SRC))
    import numpy as np
    from v13 import release
    y=release.synth(*release.load_weights(BASE),text,speed,context=ctx,**opts)
    if not len(y) or not np.isfinite(y).all():raise ValueError('invalid output')
    buf=io.BytesIO()
    with wave.open(buf,'wb') as f:
        f.setparams((1,2,24000,0,'NONE','none'))
        f.writeframes(np.rint(y.clip(-1,1)*32767).astype('<i2').tobytes())
    sys.stdout.buffer.write(buf.getvalue())

def render(body):
    parse(body)
    p=subprocess.run([sys.executable,'-I','-B',str(ROOT/'lab.py'),'child'],cwd=ROOT,
                     input=body,stdout=subprocess.PIPE,timeout=90,check=True)
    if p.stdout[:4]!=b'RIFF':raise ValueError('expected WAV')
    return p.stdout

def build():
    # Preserve the original weights and notices. Replace only editable members.
    b=io.BytesIO()
    with zipfile.ZipFile(BASE) as old,zipfile.ZipFile(b,'w') as out:
        sources={p.relative_to(SRC).as_posix() for p in SRC.rglob('*.py')}
        for name in dict.fromkeys(old.namelist()+sorted(sources)):
            p=SRC/name
            if name.endswith('.py'):
                data=p.read_bytes()
            else:data=old.read(name)
            if name.endswith('.py'):compile(data,name,'exec')
            info=zipfile.ZipInfo(name,(2026,12,17,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            if name in ('weights/pred.npz','weights/wave.npz','weights/ref.npz'):out.writestr(info,data,compress_type=zipfile.ZIP_LZMA)
            else:out.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    data=b.getvalue()
    if len(data)>1000000:raise ValueError(f'{len(data)} bytes exceeds 1 MB')
    (ROOT/'candidate.pyz').write_bytes(data)
    print('candidate.pyz',len(data),hashlib.sha256(data).hexdigest())

def check():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()=='b34ecc4dc53e5e4d275040851cfbc078f4ca79dc09392974be1ebb85fc46e0d0'
    for d in json.loads((ROOT/'cases.json').read_text('utf8')):
        a,b=[render(json.dumps(dict(d,mode=mode)).encode()) for mode in ('original','edit')]
        with wave.open(io.BytesIO(b),'rb') as f:
            assert f.getframerate()==24000 and f.getnchannels()==1 and f.getsampwidth()==2 and f.getnframes()
            print(d['id'],round(f.getnframes()/24000,3),'same' if a==b else 'changed',hashlib.sha256(b).hexdigest()[:12])
    build()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def reply(self,body,mime):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; media-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header('Content-Length',str(len(body)))
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.headers.get('Host')!=HOST:return self.send_error(403)
        if self.path=='/':return self.reply((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/app.js':return self.reply((ROOT/'app.js').read_bytes(),'text/javascript; charset=utf-8')
        if self.path=='/style.css':return self.reply((ROOT/'style.css').read_bytes(),'text/css; charset=utf-8')
        if self.path=='/cases.json':return self.reply((ROOT/'cases.json').read_bytes(),'application/json')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/speak' or self.headers.get('Host')!=HOST or self.headers.get('Origin')!='http://'+HOST or self.headers.get_content_type()!='application/json':
            return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 1<=n<=8192:raise ValueError()
            self.connection.settimeout(5)
            data=render(self.rfile.read(n))
        except (TimeoutError,OverflowError,ValueError,KeyError,TypeError,AttributeError,subprocess.SubprocessError):
            return self.send_error(400)
        self.reply(data,'audio/wav')

if __name__=='__main__':
    if hashlib.sha256(BASE.read_bytes()).hexdigest()!='b34ecc4dc53e5e4d275040851cfbc078f4ca79dc09392974be1ebb85fc46e0d0':
        raise SystemExit('V13 checksum mismatch')
    cmd=sys.argv[1] if len(sys.argv)>1 else 'serve'
    if cmd=='child':child()
    elif cmd=='check':check()
    elif cmd=='build':build()
    elif cmd=='serve':
        with HTTPServer(('127.0.0.1',18779),Handler) as http:
            print('http://'+HOST+'/',flush=True)
            http.serve_forever()
    else:raise SystemExit('lab.py [serve|check|build]')

