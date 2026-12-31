"""Train-only-teacher, unconditional abundance DiT capacity experiment.

Architecture follows the published adaLN-Zero equations, implemented with native
PyTorch SDPA. No class embedding, RGB VAE, learned variance or output selection.
Commands: prepare, check, profile, train, report. No action on import.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.ndimage as ndi
from scipy.stats import wasserstein_distance
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/v125_capacity_20260910'
SIZES = {'small': (6,160,5), 'medium': (12,384,12), 'large': (16,576,18)}
SPLITS = {'train': (0,580), 'validation': (644,838), 'test': (902,1096)}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def emit(event, **kw):
    data = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), event=event, **kw)
    print(json.dumps(data), flush=True)
    write_json(OUT/'status.json', data)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ln2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, width*3)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, width*4), nn.GELU(approximate='tanh'), nn.Linear(width*4,width))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(width,width*6))

    def forward(self, x, c):
        shift, scale, gate, shift2, scale2, gate2 = self.condition(c).chunk(6, -1)
        h = self.ln1(x)*(1+scale[:,None])+shift[:,None]
        n,l,w = h.shape
        q,k,v = self.qkv(h).reshape(n,l,3,self.heads,w//self.heads).permute(2,0,3,1,4).unbind(0)
        h = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,l,w)
        x = x + gate[:,None]*self.proj(h)
        return x + gate2[:,None]*self.ff(self.ln2(x)*(1+scale2[:,None])+shift2[:,None])


class AbundanceDiT(nn.Module):
    def __init__(self, size):
        super().__init__()
        depth,width,heads = SIZES[size]
        self.embed = nn.Conv2d(9,width,4,4)
        self.time_mlp = nn.Sequential(nn.Linear(256,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks = nn.ModuleList([Block(width,heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width,elementwise_affine=False,eps=1e-6)
        self.condition = nn.Sequential(nn.SiLU(),nn.Linear(width,width*2))
        self.out = nn.Linear(width,4*4*9)
        yy,xx = torch.meshgrid(torch.arange(16),torch.arange(16),indexing='ij')
        freq = torch.exp(-math.log(10000)*torch.arange(width//4)/(width//4))
        pos = [axis.flatten()[:,None]*freq[None] for axis in (xx,yy)]
        self.register_buffer('position',torch.cat([f for p in pos for f in (p.sin(),p.cos())],-1)[None])
        for mod in self.modules():
            if isinstance(mod,nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.xavier_uniform_(self.embed.weight.flatten(1))
        nn.init.zeros_(self.embed.bias)
        for mod in (self.time_mlp[0], self.time_mlp[2]):
            nn.init.normal_(mod.weight,std=.02)
        for mod in [b.condition[-1] for b in self.blocks]+[self.condition[-1],self.out]:
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    @staticmethod
    def unpatchify(x):
        return x.reshape(-1,16,16,4,4,9).permute(0,5,1,3,2,4).reshape(-1,9,64,64)

    def forward(self,x,t):
        freq = torch.exp(-math.log(10000)*torch.arange(128,device=x.device)/128)
        phase = t.float()[:,None]*freq[None]
        c = self.time_mlp(torch.cat([phase.cos(),phase.sin()],-1))
        h = self.embed(x).flatten(2).transpose(1,2)+self.position
        for block in self.blocks:
            h = block(h,c)
        shift,scale = self.condition(c).chunk(2,-1)
        return self.unpatchify(self.out(self.norm(h)*(1+scale[:,None])+shift[:,None]))


def schedule(device='cpu', steps=250):
    abar = torch.cumprod(1-torch.linspace(.0001,.02,1000,dtype=torch.float64),0)
    mapping = torch.linspace(0,999,steps,dtype=torch.float64).round().long()
    selected = abar[mapping]
    prev = torch.cat([torch.ones(1,dtype=torch.float64),selected[:-1]])
    beta = 1-selected/prev
    c0 = beta*prev.sqrt()/(1-selected)
    ct = (1-prev)*(1-beta).sqrt()/(1-selected)
    var = beta*(1-prev)/(1-selected)
    return [v.to(device) for v in (abar.float(),mapping,selected.float(),c0.float(),ct.float(),var.float())]


def coords(rows,stride):
    return [(y,x) for y in range(rows[0],rows[1]-63,stride) for x in range(0,715-63,stride)]


def prepare():
    from sklearn.decomposition import NMF
    from threadpoolctl import threadpool_limits
    import warnings
    if (OUT/'data.pt').exists():
        raise RuntimeError('Prepared data exists; refusing to overwrite frozen teacher.')
    start=time.perf_counter()
    rawpath=ROOT/'data/hud_benchmarks/raw/PaviaC_data.mat'
    raw=sio.loadmat(rawpath)['data']
    assert raw.shape==(102,1096,715)
    train=raw[:,0:580].transpose(1,2,0).reshape(-1,102).astype(np.float32)
    low,high=np.percentile(train,[.5,99.5],axis=0).astype(np.float32)
    span=np.maximum(high-low,1e-6)
    train=np.clip((train-low)/span,0,1)
    valid=np.clip((raw[:,644:838].transpose(1,2,0).reshape(-1,102).astype(np.float32)-low)/span,0,1)
    del raw
    fitidx=np.random.default_rng(13).choice(len(train),30000,replace=False)
    nmf=NMF(n_components=9,init='nndsvda',random_state=13,max_iter=400,tol=1e-4)
    emit('teacher_fit_start',fit_pixels=30000,training_pixels=len(train))
    with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as warning_list:
        wfit=nmf.fit_transform(train[fitidx])
        def simplex(w):
            return w/np.maximum(w.sum(1,keepdims=True),1e-12)
        afit=simplex(wfit)
        endmembers=np.linalg.solve(afit.T@afit+1e-4*np.eye(9),afit.T@train[fitidx]).astype(np.float32)
        emit('teacher_transform_start',nmf_iterations=int(nmf.n_iter_))
        atrain=simplex(nmf.transform(train)).reshape(580,715,9)
        aval=simplex(nmf.transform(valid)).reshape(194,715,9)
    assert np.isfinite(atrain).all() and np.isfinite(aval).all()
    assert np.max(np.abs(atrain.sum(-1)-1))<1e-5
    log=np.log(np.maximum(atrain,1e-7)); log-=log.mean(-1,keepdims=True)
    mean=log.mean((0,1)); std=np.maximum(log.std((0,1)),1e-4)
    banks={}
    for name,a,offset,stride in [('train',atrain,0,16),('validation',aval,644,64)]:
        banks[name]=torch.from_numpy(np.stack([a[y-offset:y-offset+64,x:x+64].transpose(2,0,1) for y,x in coords(SPLITS[name],stride)]).copy())
    assert len(banks['train'])==1353 and len(banks['validation'])==33
    torch.save(dict(**banks,mean=torch.from_numpy(mean),std=torch.from_numpy(std),E=torch.from_numpy(endmembers)),OUT/'data.pt')
    np.savez(OUT/'teacher.npz',low=low,high=high,nmf_components=nmf.components_,E=endmembers,fit_pixel_indices=fitidx,log_mean=mean,log_std=std)
    manifest=dict(raw_sha256=sha(rawpath),source_sha256=sha(Path(__file__)),splits=SPLITS,
        guard_rows=[[580,644],[838,902]],coordinates={k:coords(v,16 if k=='train' else 64) for k,v in SPLITS.items()},
        fit_pixel_row_min=int((fitidx//715).min()),fit_pixel_row_max=int((fitidx//715).max()),
        teacher_fit_validation_or_test_pixels=0,normalization_fit='all train pixels only',
        test_values_policy='Raw MAT loaded for slicing, but no test spectral transformation, statistics, training, selection or evaluation.',
        nmf_iterations=int(nmf.n_iter_),warnings=[str(w.message) for w in warning_list],
        fit_reconstruction_l1=float(np.abs(afit@endmembers-train[fitidx]).mean()),
        validation_reconstruction_l1=float(np.abs(aval.reshape(-1,9)@endmembers-valid).mean()),
        endmember_min=float(endmembers.min()),seconds=time.perf_counter()-start,
        data_sha256=sha(OUT/'data.pt'),teacher_sha256=sha(OUT/'teacher.npz'))
    write_json(OUT/'teacher_manifest.json',manifest)
    emit('teacher_ready',seconds=manifest['seconds'],warnings=manifest['warnings'])


def normalized(a,data):
    log=a.clamp_min(1e-7).log(); log-=log.mean(1,keepdim=True)
    return (log-data['mean'][None,:,None,None])/data['std'][None,:,None,None]


def check():
    torch.manual_seed(771)
    ab,mapping,selected,c0,ct,var=schedule()
    assert len(mapping.unique())==250 and mapping[0]==0 and mapping[-1]==999
    prev=torch.cat([torch.ones(1),selected[:-1]])
    assert torch.allclose(torch.cumprod(selected/prev,0),ab[mapping],atol=2e-6)
    assert var[0]==0 and (var>=0).all()
    clean=torch.randn(2,9,64,64); eps=torch.randn_like(clean)
    for t in [0,200,600,999]:
        noisy=ab[t].sqrt()*clean+(1-ab[t]).sqrt()*eps
        recovered=(noisy-(1-ab[t]).sqrt()*eps)/ab[t].sqrt()
        assert torch.allclose(clean,recovered,atol=4e-5)
    # Unpatchify independently tested using an ordered channel/spatial tensor.
    ordered=torch.arange(9*64*64).reshape(1,9,64,64)
    tokens=ordered.reshape(1,9,16,4,16,4).permute(0,2,4,3,5,1).reshape(1,256,144)
    assert torch.equal(ordered,AbundanceDiT.unpatchify(tokens))
    cards={}
    for size,spec in SIZES.items():
        model=AbundanceDiT(size)
        count=sum(p.numel() for p in model.parameters())
        cards[size]=dict(depth=spec[0],width=spec[1],heads=spec[2],head_dim=32,mlp_ratio=4,
            trainable_parameters=count,tokens=256,patch=4,input_channels=9,output_channels=9)
        if size=='small':
            out=model(clean,torch.tensor([200,600]))
            assert out.shape==clean.shape and out.abs().max()==0
            (out-eps).square().mean().backward()
            assert model.out.weight.grad.abs().sum()>0
        del model
    write_json(OUT/'model_cards.json',cards)
    write_json(OUT/'checks.json',dict(status='passed',checks=['respacing preserves cumulative alpha','oracle epsilon reconstructs x0 at four noise levels','unpatchify ordering','zero initialization and output gradient'],terminal_alpha_bar=float(ab[-1])))
    emit('checks_passed',models=cards)


def setup(size,seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model=AbundanceDiT(size).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0,betas=(.9,.999))
    return model,ema,opt


def update(model,ema,opt,clean,generator,ab,micro=4):
    # Same full-batch RNG stream across all widths; model init has separate seed.
    n=len(clean)
    t=torch.randint(0,1000,(n,),device='cuda',generator=generator)
    noise=torch.randn(clean.shape,device='cuda',generator=generator)
    at=ab[t,None,None,None]
    noisy=at.sqrt()*clean+(1-at).sqrt()*noise
    opt.zero_grad(set_to_none=True)
    loss_total=0.
    for start in range(0,n,micro):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(noisy[start:start+micro],t[start:start+micro])
            loss=F.mse_loss(pred.float(),noise[start:start+micro])/ (n/micro)
        loss.backward(); loss_total+=float(loss.detach())
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),.001)
    if not math.isfinite(loss_total): raise RuntimeError('Nonfinite loss')
    return loss_total,float(norm)


def profile():
    rows=[]
    for size in SIZES:
        model,ema,opt=setup(size,991)
        rng=torch.Generator(device='cuda').manual_seed(77)
        clean=torch.randn(16,9,64,64,device='cuda',generator=rng)
        ab=schedule('cuda')[0]
        torch.cuda.reset_peak_memory_stats()
        for _ in range(10): update(model,ema,opt,clean,rng,ab)
        torch.cuda.synchronize(); started=time.perf_counter()
        for _ in range(30): update(model,ema,opt,clean,rng,ab)
        torch.cuda.synchronize()
        row=dict(size=size,parameters=sum(p.numel() for p in model.parameters()),
            seconds_per_update=(time.perf_counter()-started)/30,
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
            effective_batch=16,micro_batch=4,precision='bf16 autocast; FP32 weights, optimizer and EMA',warmup=10,timed=30)
        assert row['peak_reserved_GiB']<10,'Reserved memory exceeds declared limit'
        rows.append(row); write_json(OUT/'profile.json',rows); emit('profile_model_done',**row)
        del model,ema,opt,clean,ab; torch.cuda.empty_cache()


@torch.no_grad()
def denoise_validation(model,clean,seed):
    gen=torch.Generator(device='cuda').manual_seed(seed)
    ab=schedule('cuda')[0]; rows={}
    for t in [50,250,500,750,999]:
        noise=torch.randn(clean.shape,device='cuda',generator=gen)
        noisy=ab[t].sqrt()*clean+(1-ab[t]).sqrt()*noise
        errors=[]
        for i in range(0,len(clean),4):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(noisy[i:i+4],torch.full((len(noisy[i:i+4]),),t,device='cuda'))
            errors.append((pred.float()-noise[i:i+4]).square().mean((1,2,3)))
        rows[str(t)]=float(torch.cat(errors).mean())
    return rows


@torch.no_grad()
def sample(model,data,n,seed):
    gen=torch.Generator(device='cuda').manual_seed(seed)
    _,mapping,ab,c0,ct,var=schedule('cuda')
    arrays=[]
    for start in range(0,n,4):
        x=torch.randn(min(4,n-start),9,64,64,device='cuda',generator=gen)
        for j in reversed(range(len(mapping))):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                eps=model(x,mapping[j].expand(len(x)))
            clean=(x-(1-ab[j]).sqrt()*eps.float())/ab[j].sqrt()
            x=c0[j]*clean+ct[j]*x
            if j: x+=var[j].sqrt()*torch.randn(x.shape,device='cuda',generator=gen)
        logits=x*data['std'][None,:,None,None]+data['mean'][None,:,None,None]
        a=logits.softmax(1)
        assert torch.isfinite(a).all() and (a.sum(1)-1).abs().max()<1e-5
        arrays.append(a.cpu().numpy())
    return np.concatenate(arrays)


def features(a):
    labels=a.argmax(1); largest=[]; boundary=[]; fractions=[]
    for lab in labels:
        maximum=0
        for k in range(9):
            cc,_=ndi.label(lab==k)
            counts=np.bincount(cc.ravel())[1:]
            maximum=max(maximum,int(counts.max()) if len(counts) else 0)
        largest.append(maximum/lab.size)
        boundary.append(float(((lab[1:]!=lab[:-1]).sum()+(lab[:,1:]!=lab[:,:-1]).sum())/(2*64*63)))
        fractions.append(np.bincount(lab.ravel(),minlength=9)/lab.size)
    fractions=np.array(fractions)
    cropped=a[:,:,4:-4,4:-4]
    phase=np.stack([cropped[:,:,i::4,j::4].mean((2,3)) for i in range(4) for j in range(4)],-1)
    return dict(largest=largest,boundary=boundary,material=fractions.mean(0).tolist(),
        largest_mean=float(np.mean(largest)),boundary_mean=float(np.mean(boundary)),
        active_materials=float((fractions>=.01).sum(1).mean()),
        diversity=float(a.mean((2,3)).std(0).mean()),phase4=float(phase.std(-1).mean()))


def metrics(a,real):
    gen,ref=features(a),features(real)
    p,q=np.array(gen['material']),np.array(ref['material']); m=(p+q)/2
    def kl(x,y):
        mask=x>0; return (x[mask]*np.log(x[mask]/y[mask])).sum()
    return dict(**gen,largest_W1=float(wasserstein_distance(gen['largest'],ref['largest'])),
        boundary_W1=float(wasserstein_distance(gen['boundary'],ref['boundary'])),
        material_JS=float((kl(p,m)+kl(q,m))/2),
        diversity_ratio=gen['diversity']/max(ref['diversity'],1e-12),
        active_ratio=gen['active_materials']/max(ref['active_materials'],1e-12))


def train(size,seed,steps,samples,resume=False):
    folder=OUT/f'{size}_seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'last.pt'
    if checkpoint.exists() and not resume: raise RuntimeError('Checkpoint exists; use --resume')
    data={k:v.cuda() for k,v in torch.load(OUT/'data.pt',weights_only=True).items()}
    model,ema,opt=setup(size,seed)
    trainbank=normalized(data['train'],data); valbank=normalized(data['validation'],data)
    gen=torch.Generator(device='cuda').manual_seed(seed+200000)
    ab=schedule('cuda')[0]; first=0; cumulative=0.
    datahash=sha(OUT/'data.pt')
    if resume:
        state=torch.load(checkpoint,map_location='cuda',weights_only=True)
        assert state['data_sha256']==datahash and state['size']==size and state['seed']==seed
        model.load_state_dict(state['model']); ema.load_state_dict(state['ema']); opt.load_state_dict(state['optimizer'])
        gen.set_state(state['generator'].cpu()); first=state['step']; cumulative=state['training_seconds']
    assert steps>first
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started=time.perf_counter()
    def save(step):
        torch.cuda.synchronize()
        state=dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
            generator=gen.get_state(),step=step,seed=seed,size=size,data_sha256=datahash,
            source_sha256=sha(Path(__file__)),training_seconds=cumulative+time.perf_counter()-started)
        tmp=checkpoint.with_suffix('.tmp'); torch.save(state,tmp); tmp.replace(checkpoint)
    with (folder/'learning_curves.csv').open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','epsilon_mse','gradient_norm','training_seconds'])
        if first==0: writer.writeheader()
        for step in range(first+1,steps+1):
            indices=torch.randint(len(trainbank),(16,),device='cuda',generator=gen)
            clean=trainbank[indices]
            # Batchwise D4 transform, shared random stream for all sizes.
            rotation=int(torch.randint(4,(),device='cuda',generator=gen))
            clean=clean.rot90(rotation,(-2,-1))
            if bool(torch.randint(2,(),device='cuda',generator=gen)): clean=clean.flip(-1)
            loss,gradient=update(model,ema,opt,clean,gen,ab)
            if step==1 or step%50==0:
                if torch.cuda.max_memory_reserved()>10*2**30:
                    save(step)
                    raise RuntimeError('Training peak reserved memory exceeds 10 GiB')
                row=dict(step=step,epsilon_mse=loss,gradient_norm=gradient,training_seconds=cumulative+time.perf_counter()-started)
                writer.writerow(row); f.flush(); emit('training',size=size,seed=seed,**row)
            if step%500==0 or step==steps: save(step)
    torch.cuda.synchronize(); training_seconds=cumulative+time.perf_counter()-started
    training_peak=torch.cuda.max_memory_reserved()/2**30
    model.eval()
    validation=denoise_validation(ema,valbank,7013)
    raw_validation=denoise_validation(model,valbank,7013)
    emit('sampling',size=size,seed=seed,step=steps,samples=samples)
    start=time.perf_counter(); a=sample(ema,data,samples,20261000+seed)
    torch.cuda.synchronize(); sampling_seconds=time.perf_counter()-start
    np.savez(folder/f'samples_step{steps}.npz',abundance=a)
    m=metrics(a,data['validation'].cpu().numpy())
    result=dict(size=size,seed=seed,steps=steps,samples=samples,parameters=sum(p.numel() for p in model.parameters()),
        training_seconds=training_seconds,sampling_seconds=sampling_seconds,peak_reserved_GiB=training_peak,
        validation_epsilon_mse_ema=validation,validation_epsilon_mse_raw=raw_validation,metrics=m,
        status='pilot_complete_single_seed_not_final_model_selection',source_sha256=sha(Path(__file__)),data_sha256=datahash)
    write_json(folder/f'result_step{steps}.json',result)
    emit('run_complete',size=size,seed=seed,steps=steps,training_seconds=training_seconds,largest_W1=m['largest_W1'])


def report():
    from PIL import Image,ImageDraw
    data=torch.load(OUT/'data.pt',weights_only=True)
    real=data['validation'].numpy()
    palette=np.array([[31,119,180],[255,127,14],[44,160,44],[214,39,40],[148,103,189],[140,86,75],[227,119,194],[127,127,127],[188,189,34]],dtype=np.uint8)
    rows=[]; groups=[('Validation reference',real)]
    for path in sorted(OUT.glob('*_seed*/result_step*.json')):
        row=json.loads(path.read_text()); rows.append(row)
        a=np.load(path.parent/f"samples_step{row['steps']}.npz")['abundance']
        groups.append((f"{row['size']}  {row['parameters']/1e6:.2f}M  step{row['steps']}",a))
    canvas=Image.new('RGB',(8*132,len(groups)*170),'white'); draw=ImageDraw.Draw(canvas)
    for r,(label,a) in enumerate(groups):
        draw.text((4,r*170+3),label,fill='black')
        for i in range(min(8,len(a))):
            im=Image.fromarray(palette[a[i].argmax(0)]).resize((128,128),Image.Resampling.NEAREST)
            canvas.paste(im,(i*132,r*170+28))
    canvas.save(OUT/'capacity_comparison.png')
    # Common display scaling from training quantiles; expose the AE ceiling.
    teacher=np.load(OUT/'teacher.npz')
    raw=sio.loadmat(ROOT/'data/hud_benchmarks/raw/PaviaC_data.mat')['data']
    bands=[46,27,10]
    real_rgb=[]
    for y,x in coords(SPLITS['validation'],64)[:8]:
        rgb=raw[bands,y:y+64,x:x+64].transpose(1,2,0).astype(np.float32)
        real_rgb.append((rgb-teacher['low'][bands])/np.maximum(teacher['high'][bands]-teacher['low'][bands],1e-6))
    del raw
    E=data['E'].numpy()[:,bands]
    rgb_groups=[('Real validation (bands 46,27,10; train scaling)',real_rgb)]
    rgb_groups += [(name,np.einsum('nkhw,kc->nhwc',a[:8],E)) for name,a in groups]
    rgbcanvas=Image.new('RGB',(8*132,len(rgb_groups)*170),'white'); draw=ImageDraw.Draw(rgbcanvas)
    for r,(label,images) in enumerate(rgb_groups):
        draw.text((4,r*170+3),label,fill='black')
        for i,rgb in enumerate(images):
            im=Image.fromarray((np.clip(rgb,0,1)*255).astype(np.uint8)).resize((128,128),Image.Resampling.NEAREST)
            rgbcanvas.paste(im,(i*132,r*170+28))
    rgbcanvas.save(OUT/'capacity_rgb_comparison.png')
    write_json(OUT/'pilot_summary.json',dict(reference=features(real),runs=rows,
        limitations=['single training seed','1000 updates is an early pilot, not convergence evidence','32 generated patches and one spatial validation strip','no U-Net superiority comparison; historical V124 uses different teacher/recipe'],
        training_started=True,test_evaluated=False))
    emit('report_ready',runs=len(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','check','profile','train','report'])
    parser.add_argument('--size',choices=list(SIZES),default='medium')
    parser.add_argument('--seed',type=int,default=13)
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args(); OUT=args.out.resolve(); OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if args.command in ['profile','train']:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        torch.backends.cuda.matmul.allow_tf32=True
    if args.command=='train': train(args.size,args.seed,args.steps,args.samples,args.resume)
    else: globals()[args.command]()
