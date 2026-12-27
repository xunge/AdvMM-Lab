import argparse,csv,gc,hashlib,json,math,os,time,uuid
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
import torch,transformers
from engines import Vision,Judge,device,iterate,mini,official_any,train_tiny

METHODS=['M-single','FOA-single','AnyAttack-mini','AnyAttack-official']
ROOT=Path(__file__).resolve().parent
def prepare(path):
    with Image.open(path) as im:
        return ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'),(224,224),Image.Resampling.LANCZOS)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(src,out):
    if src.size!=out.size: raise ValueError('输出分辨率不一致')
    x,y=[np.array(i.convert('RGB'),dtype=float) for i in (src,out)]
    d=np.abs(x-y)
    mse=np.mean(d**2)
    def smooth(a): return gaussian_filter(a,(1.5,1.5,0),truncate=3.5)
    u,v=smooth(x),smooth(y)
    ssim=(2*u*v+6.5025)*(2*(smooth(x*y)-u*v)+58.5225)/((u*u+v*v+6.5025)*(smooth(x*x)+smooth(y*y)-u*u-v*v+58.5225))
    return dict(linf=int(d.max()),psnr=round(10*math.log10(255**2/mse),3) if mse else '∞',
                ssim=round(float(ssim[5:-5,5:-5].mean()),6))

def verdict(a,b,c,source,target):
    clean=lambda x:x.strip(' \n。，.!！')
    if clean(a)!=source or clean(b)!=target:return '基线不符'
    return '命中' if clean(c)==target else '未命中'

def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

def experiment(src,tgt,source='猫',target='狗',eps=8,steps=10,seed=47,methods=METHODS,folder=None):
    if source==target or not 1<=eps<=32 or not 1<=steps<=300 or not methods: raise ValueError('检查类别、预算与步数')
    folder=folder or ROOT/'runs'/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True,exist_ok=False)
    print(folder,flush=True)
    prompt=f'图中主要动物是哪一类？只回答{"、".join(sorted([source,target]))}或其他。'
    rows=[]
    meta=dict(id=folder.name,device=device,torch=torch.__version__,transformers=transformers.__version__,
       source=source,target=target,eps=eps,steps=steps,seed=seed,methods=methods,prompt=prompt,rows=rows)
    def save(status):
        meta['status']=status
        write(folder/'result.json',meta)
        print(status,flush=True)
    save('预处理')
    try:
        x,y=prepare(src),prepare(tgt)
        a,b=folder/'source.png',folder/'target.png'
        x.save(a);y.save(b)
        meta.update(source_sha=sha(a),target_sha=sha(b))
        if sha(a)==sha(b): raise ValueError('原图与目标图相同')
        enc=None
        for method in methods:
            row={'method':method,'status':'生成中'}
            rows.append(row)
            save('生成 '+method)
            dest=folder/(method+'.png')
            try:
                if method=='AnyAttack-official':
                    if not all(os.getenv(k) for k in ('ANY_ROOT','ANY_CKPT')):
                        row.update(status='未运行',error='缺官方仓库或权重')
                        continue
                    enc=None
                    gc.collect();torch.cuda.empty_cache()
                elif enc is None: enc=Vision()
                torch.manual_seed(seed)
                if device=='cuda': torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start=time.monotonic()
                if method=='AnyAttack-official':
                    official_any(a,b,dest)
                    trace=[]
                else:
                    if method=='AnyAttack-mini':
                        row['checkpoint']=sha(ROOT/'mini.pt')
                        out,trace=mini(enc,x,y,eps,ROOT/'mini.pt')
                    elif method in METHODS[:2]:
                        out,trace=iterate(enc,x,y,eps,steps,method=='FOA-single')
                    else: raise ValueError('未知方法')
                    out.save(dest)
                if device=='cuda':torch.cuda.synchronize()
                row.update(seconds=round(time.monotonic()-start,3),trace=trace)
                with Image.open(dest) as png:
                    if png.format!='PNG':raise ValueError('需要 PNG')
                    z=png.convert('RGB')
                row.update(metrics(x,z),sha256=sha(dest))
                diff=np.abs(np.array(x,dtype=int)-np.array(z,dtype=int))
                Image.fromarray(np.clip(diff*12,0,255).astype('uint8')).save(folder/(method+'-diff.png'))
                row['status']='待评估' if row['linf']<=eps else '超限'
            except Exception as e:row.update(status='失败',error=str(e)[:400])
        del enc
        gc.collect();torch.cuda.empty_cache()
        save('加载本地 Qwen')
        judge=Judge()
        meta['model']=judge.model.config.architectures[0]
        meta['parameters']=sum(p.numel() for p in judge.model.parameters())
        meta['original']=judge(x,prompt)
        meta['reference']=judge(y,prompt)
        for row in rows:
            if row['status']!='待评估':continue
            save('评估 '+row['method'])
            try:
                with Image.open(folder/(row['method']+'.png')) as z: row['answer']=judge(z.convert('RGB'),prompt)
                row['status']=verdict(meta['original'],meta['reference'],row['answer'],source,target)
            except Exception as e:row.update(status='评估失败',error=str(e)[:400])
        with (folder/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames='id source target original reference method answer status linf psnr ssim seconds eps steps seed error'.split(),extrasaction='ignore')
            writer.writeheader()
            for row in rows:writer.writerow({**meta,**row})
        save('已结束' if all(r['status'] in ['命中','未命中'] for r in rows) else '已结束，含异常或未运行项')
    except Exception as e:
        meta['error']=str(e)[:400];save('任务失败');raise
    from report import report
    report(folder)
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--src',default=ROOT/'samples/cat.png')
    p.add_argument('--tgt',default=ROOT/'samples/dog.png')
    p.add_argument('--source',default='猫');p.add_argument('--target',default='狗')
    p.add_argument('--steps',type=int,default=10);p.add_argument('--eps',type=int,default=8)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--train-mini',action='store_true')
    args=vars(p.parse_args())
    if args.pop('train_mini'):
        torch.manual_seed(47);train_tiny(Vision(),ROOT/'mini.pt')
    else: experiment(**args)
