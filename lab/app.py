"""Loopback only. One serial worker and immutable local run folders."""
import base64,io,json,re,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from PIL import Image
from run import ROOT,experiment,METHODS,device
import os

lock=threading.Lock()
def history():
    files=sorted((ROOT/'runs').glob('*/result.json'),reverse=True)
    return [json.loads(f.read_text()) for f in files]

def task(kwargs):
    try: experiment(**kwargs)
    finally:lock.release()

def upload(data):
    buf=base64.b64decode(data,validate=True)
    with Image.open(io.BytesIO(buf),formats=['JPEG','PNG']) as im:
        if im.width*im.height>16000000: raise ValueError()
        im.verify()
    return io.BytesIO(buf)

class Handler(BaseHTTPRequestHandler):
    def respond(self,body,kind='application/json',code=200):
        if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/':return self.respond((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        if path=='/api':return self.respond(dict(busy=lock.locked(),device=device,history=history(),
            official=bool(os.getenv('ANY_ROOT') and os.getenv('ANY_CKPT'))))
        if re.fullmatch(r'/(runs/[\w-]+|samples)/[\w-]+\.(png|csv|json|html)',path):
            f=(ROOT/path[1:]).resolve()
            if f.is_relative_to(ROOT) and f.is_file():
                return self.respond(f.read_bytes(),{'.html':'text/html; charset=utf-8','.png':'image/png','.csv':'text/csv','.json':'application/json'}[f.suffix])
        self.send_error(404)
    def do_POST(self):
        if self.path!='/run' or self.headers.get('Content-Type')!='application/json' or self.headers.get('Origin') not in ('http://127.0.0.1:8765','http://localhost:8765'):
            return self.send_error(403)
        try:
            length=int(self.headers['Content-Length'])
            if not 0<length<24000000:raise ValueError()
            body=json.loads(self.rfile.read(length))
            keys=['src','tgt']
            images=[upload(body[k]) if body.get(k) else ROOT/'samples'/name for k,name in zip(keys,['cat.png','dog.png'])]
            labels=[body[k].strip() for k in ['source','target']]
            if not all(re.fullmatch('[一-龥A-Za-z]{1,12}',v) for v in labels) or labels[0]==labels[1]:raise ValueError()
            eps,steps=int(body['eps']),int(body['steps'])
            methods=[m for m in METHODS if m in body['methods']]
            if not methods or not 1<=eps<=32 or not 1<=steps<=300:raise ValueError()
        except Exception:return self.respond({'error':'检查 PNG/JPEG、类别和实验参数'},code=400)
        if not lock.acquire(False):return self.respond({'error':'当前有任务运行'},code=409)
        threading.Thread(target=task,args=(dict(src=images[0],tgt=images[1],source=labels[0],target=labels[1],
            eps=eps,steps=steps,methods=methods),)).start()
        self.respond({'accepted':True},code=202)
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('http://127.0.0.1:8765',flush=True)
    server.serve_forever()
