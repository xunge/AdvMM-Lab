import io,json,unittest,tempfile
from unittest.mock import patch
from pathlib import Path
from PIL import Image
import app,run
from report import report

class Tests(unittest.TestCase):
    def test_metrics(self):
        x=Image.new('RGB',(224,224),'red')
        self.assertEqual(run.metrics(x,x),dict(ssim=1,psnr='∞',linf=0))
        self.assertEqual(run.metrics(x,Image.new('RGB',x.size,(247,0,0)))['linf'],8)
        with self.assertRaises(ValueError):run.metrics(x,x.resize((12,12)))
    def test_verdict(self):
        for a,b,c,expected in [('猫','狗','狗。','命中'),('猫','狗','猫','未命中'),('狗','狗','狗','基线不符')]:
            self.assertEqual(run.verdict(a,b,c,'猫','狗'),expected)
    def request(self,path,body=None):
        class Client:
            def makefile(self,*args):return io.BytesIO(raw)
            def sendall(self,b):reply.write(b)
        reply=io.BytesIO()
        data=json.dumps(body).encode() if body is not None else b''
        method='POST' if data else 'GET'
        raw=(f'{method} {path} HTTP/1.0\r\nOrigin: http://127.0.0.1:8765\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n').encode()+data
        app.Handler(Client(),('127.0.0.1',0),None)
        head,body=reply.getvalue().split(b'\r\n\r\n',1)
        return int(head.split()[1]),body
    def test_history(self):
        self.assertEqual(self.request('/')[0],200)
        code,data=self.request('/api')
        self.assertEqual(code,200)
        r=json.loads(data)['history'][-1]
        for name in ['source.png','results.csv','result.json','report.html']:
            self.assertEqual(self.request('/runs/'+r['id']+'/'+name)[0],200)
        self.assertEqual(self.request('/runs/../app.py')[0],404)
        self.assertEqual(self.request('/run',{})[0],400)
    def test_submission(self):
        payload=dict(source='猫',target='狗',eps=8,steps=10,methods=['M-single'])
        with patch('app.threading.Thread') as th:
            try:
                self.assertEqual(self.request('/run',payload)[0],202)
                th.return_value.start.assert_called_once()
                self.assertEqual(self.request('/run',payload)[0],409)
            finally:app.lock.release()
    def test_official_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            (path/'demo.py').touch(); ck=path/'coco_bi.pt';ck.touch()
            with patch.dict('os.environ',ANY_ROOT=d,ANY_CKPT=str(ck)),patch('engines.subprocess.run') as call:
                run.official_any(path/'x.png',path/'y.png',path/'out.png')
                self.assertEqual(call.call_args.args[0][2:],['--decoder_path',str(ck),'--clean_image_path',d+'/x.png','--target_image_path',d+'/y.png','--output_path',d+'/out.png'])
if __name__=='__main__':unittest.main()
