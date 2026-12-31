from hsi_research_v2 import common as corrected
import argparse, hashlib, json, random, time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.linalg import sqrtm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset


def seed_all(seed):
    corrected.seed_all(seed)


class PixelPatchDataset(Dataset):
    def __init__(self, cube, coords, labels, radius=3, augment=False):
        self.cube=cube; self.coords=coords; self.labels=labels; self.r=radius; self.augment=augment
    def __len__(self): return len(self.coords)
    def __getitem__(self, i):
        y,x=self.coords[i]; r=self.r
        p=torch.from_numpy(self.cube[:,y-r:y+r+1,x-r:x+r+1].copy()).float()
        if self.augment:
            if random.random()<.5: p=torch.flip(p,(-1,))
            if random.random()<.5: p=torch.flip(p,(-2,))
        return p, int(self.labels[i])


class HSIEncoder(nn.Module):
    def __init__(self,bands=102,classes=9,feat=128):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(bands,64,1,bias=False),nn.BatchNorm2d(64),nn.GELU())
        self.body=nn.Sequential(
            nn.Conv2d(64,64,3,padding=1,groups=8,bias=False),nn.BatchNorm2d(64),nn.GELU(),
            nn.Conv2d(64,feat,3,padding=1,bias=False),nn.BatchNorm2d(feat),nn.GELU(),
            nn.Conv2d(feat,feat,3,padding=1,groups=8,bias=False),nn.BatchNorm2d(feat),nn.GELU())
        self.head=nn.Linear(feat,classes)
    def encode_map(self,x): return self.body(self.stem(x))
    def forward(self,x): return self.head(self.encode_map(x).mean((-2,-1)))
    def descriptor(self,x):
        z=self.encode_map(x)
        return torch.cat([z.mean((-2,-1)),z.std((-2,-1),unbiased=False)],1)


def split_coords(gt, y0,y1,r,seed,cap_per_class=None,holdout=.1):
    rng=np.random.default_rng(seed); fit=[]; hold=[]
    for c in range(1,10):
        ys,xs=np.where(gt==c); keep=(ys>=y0+r)&(ys<y1-r)&(xs>=r)&(xs<gt.shape[1]-r)
        a=np.stack([ys[keep],xs[keep]],1); rng.shuffle(a)
        if cap_per_class: a=a[:cap_per_class]
        n=max(1,int(round(len(a)*holdout)))
        hold.extend([(int(y),int(x),c-1) for y,x in a[:n]])
        fit.extend([(int(y),int(x),c-1) for y,x in a[n:]])
    rng.shuffle(fit); rng.shuffle(hold)
    all_rows = np.asarray(fit+hold, dtype=np.int64)
    ti, vi, protocol = corrected.spatial_block_split(all_rows[:,:2]-r, 2*r+1, 64, seed, holdout, labels=all_rows[:,2])
    protocol["class_counts"] = corrected.require_classes(all_rows[:,2], ti, vi, 9)
    global LAST_SPLIT_PROTOCOL
    LAST_SPLIT_PROTOCOL = protocol
    return all_rows[ti].tolist(), all_rows[vi].tolist()


def external_coords(gt,y0,y1,r):
    ys,xs=np.where(gt>0); keep=(ys>=y0+r)&(ys<y1-r)&(xs>=r)&(xs<gt.shape[1]-r)
    return [(int(y),int(x),int(gt[y,x]-1)) for y,x in zip(ys[keep],xs[keep])]


def run_eval(model,loader,device):
    model.eval(); yy=[]; pp=[]
    with torch.no_grad():
        for x,y in loader:
            pred=model(x.to(device,non_blocking=True)).argmax(1).cpu().numpy()
            pp.extend(pred.tolist()); yy.extend(y.numpy().tolist())
    yy=np.asarray(yy); pp=np.asarray(pp)
    return dict(oa=float(accuracy_score(yy,pp)),aa=float(balanced_accuracy_score(yy,pp)),kappa=float(cohen_kappa_score(yy,pp)),confusion=confusion_matrix(yy,pp,labels=list(range(9))).tolist(),count=int(len(yy)),classes_present=sorted((np.unique(yy)+1).tolist()))


def descriptors(model,x,device,batch=8):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(x),batch): out.append(model.descriptor(x[i:i+batch].to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def fid(a,b):
    return corrected.frechet(a,b)


def kid(a,b,seed=13,repeats=100,subset=100):
    rng=np.random.default_rng(seed); vals=[]; d=a.shape[1]; subset=min(subset,len(a),len(b))
    for _ in range(repeats):
        x=a[rng.choice(len(a),subset,False)]; y=b[rng.choice(len(b),subset,False)]
        kxx=(x@x.T/d+1)**3; kyy=(y@y.T/d+1)**3; kxy=(x@y.T/d+1)**3
        v=(kxx.sum()-np.trace(kxx))/(subset*(subset-1))+(kyy.sum()-np.trace(kyy))/(subset*(subset-1))-2*kxy.mean(); vals.append(v)
    return float(np.mean(vals)),float(np.std(vals,ddof=1))


def pr(a,b,k=3):
    def d2(x,y):
        return np.maximum((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T,0)
    aa=d2(a,a); bb=d2(b,b); ab=d2(a,b)
    ra=np.partition(aa,k,axis=1)[:,k]; rb=np.partition(bb,k,axis=1)[:,k]
    precision=float(np.mean(np.any(ab <= ra[:,None],axis=0)))
    recall=float(np.mean(np.any(ab <= rb[None,:],axis=1)))
    return precision,recall


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--outdir',required=True); ap.add_argument('--epochs',type=int,default=15); ap.add_argument('--seed',type=int,default=13); ap.add_argument('--cap-per-class',type=int,default=4000); ap.add_argument('--batch-size',type=int,default=256); args=ap.parse_args()
    seed_all(args.seed); tick=time.time(); root=Path(args.root).resolve(); out=Path(args.outdir).resolve()
    allowed = root / "diagnostics/c119_corrected_pipeline_20260922"
    if allowed not in out.parents: raise ValueError("Output must be a new child directory under C119")
    out.mkdir(parents=True,exist_ok=False)
    raw=sio.loadmat(root/'data/hud_benchmarks/raw/PaviaC_data.mat')['data'].astype(np.float32)
    gt=sio.loadmat(root/'data/hud_benchmarks/raw/Pavia_gt.mat')['pavia_gt'].astype(np.int64)
    teacher=np.load(root/'diagnostics/v125_capacity_teacherfix_20260910/teacher.npz')
    cube=np.clip((raw-teacher['low'][:,None,None])/np.maximum(teacher['high']-teacher['low'],1e-6)[:,None,None],0,1).astype(np.float32)
    fit,hold=split_coords(gt,0,580,3,args.seed,args.cap_per_class,.1); ext=external_coords(gt,644,838,3)
    (out/"split_protocol.json").write_text(json.dumps(LAST_SPLIT_PROTOCOL,indent=2))
    def unpack(a): return [(y,x) for y,x,_ in a],[c for _,_,c in a]
    fc,fl=unpack(fit); hc,hl=unpack(hold); ec,el=unpack(ext)
    train=DataLoader(PixelPatchDataset(cube,fc,fl,3,True),batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=True)
    internal=DataLoader(PixelPatchDataset(cube,hc,hl,3,False),batch_size=args.batch_size*2,shuffle=False,num_workers=0,pin_memory=True)
    external=DataLoader(PixelPatchDataset(cube,ec,el,3,False),batch_size=args.batch_size*2,shuffle=False,num_workers=0,pin_memory=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=HSIEncoder().to(device)
    cnt=np.bincount(np.asarray(fl),minlength=9); weights=np.sqrt(cnt.sum()/np.maximum(cnt,1)); weights=weights/weights.mean(); weights=torch.tensor(weights,dtype=torch.float32,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=3e-5)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); hist=[]; best=-1.; best_state=None
    for ep in range(args.epochs):
        model.train(); total=0.; n=0
        for x,y in train:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                logits=model(x); loss=F.cross_entropy(logits,y,weight=weights,label_smoothing=.02)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); total+=float(loss.detach())*len(y); n+=len(y)
        sched.step(); met=run_eval(model,internal,device); hist.append(dict(epoch=ep+1,loss=total/n,lr=opt.param_groups[0]['lr'],**{k:v for k,v in met.items() if k!='confusion'}))
        print(f"epoch={ep+1}/{args.epochs} loss={total/n:.4f} internal_OA={met['oa']:.4f} AA={met['aa']:.4f}",flush=True)
        if met['aa']>best: best=met['aa']; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); extmet=run_eval(model,external,device); intmet=run_eval(model,internal,device)
    ckpt=out/'hsi_ssnet_seed13.pt'; torch.save(dict(model=best_state,bands=102,classes=9,feature='global_mean_std_256',train_rows=[0,580],validation_rows=[644,838],seed=args.seed),ckpt)
    banks=torch.load(root/'diagnostics/v195_native64_preparation_20260913/validated_data/raw_data.pt',map_location='cpu',weights_only=True)
    c85=torch.load(root/'diagnostics/c85_final256_review_20260921/samples.pt',map_location='cpu',weights_only=False)['hsi'].float()
    real=descriptors(model,banks['validation'].float(),device); gen=descriptors(model,c85,device)
    f=fid(real,gen); km,ks=kid(real,gen,args.seed); precision,recall=pr(real,gen,3)
    rng=np.random.default_rng(args.seed); perm=rng.permutation(len(real)); h=len(real)//2; calibration=fid(real[perm[:h]],real[perm[h:2*h]])
    result=dict(execution_complete=True,evaluator='PaviaCenter-HSI-SSNet',selection_metric='spatial_block_holdout_AA',training=dict(fit_count=len(fit),internal_holdout_count=len(hold),external_validation_count=len(ext),epochs=args.epochs,parameters=sum(p.numel() for p in model.parameters()),best_internal=intmet,external_spatial_validation=extmet),descriptor=dict(dimension=int(real.shape[1]),real_count=len(real),generated_count=len(gen),checkpoint_sha256=sha(ckpt)),c85=dict(hsi_fid=f,kid_mean=km,kid_std=ks,precision=precision,recall=recall),calibration=dict(real_validation_half_fid=calibration),seconds=time.time()-tick)
    np.savez_compressed(out/'features.npz',real_validation=real.astype(np.float32),c85=gen.astype(np.float32)); (out/'training_history.json').write_text(json.dumps(hist,indent=2),encoding='utf-8'); (out/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result),flush=True)

if __name__=='__main__': main()

