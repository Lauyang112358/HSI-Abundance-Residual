"""Bounded equal-update U-Net/DiT noise-prediction baseline; no pretrained weights."""
import argparse
import copy
import csv
import gc
import importlib.metadata
import inspect
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import diffusers
import v125_capacity as base
import standard32_components as C
from v126_run_diagnostic import panel

ROOT=base.ROOT;OUT=ROOT/'diagnostics/v151_standard32_20260912'
DATA32=ROOT/'diagnostics/hud32_pool_20260912/data32.pt'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def emit(event,**kw):
    r=dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S'),**kw)
    base.write_json(OUT/'status.json',r);print(json.dumps(r),flush=True)
def settings():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def prepare():
    assert read(ROOT/'diagnostics/v150_heldout_restart_20260912/integrity_audit.json')['passed']
    pool=read(DATA32.parent/'complete.json');assert base.sha(DATA32)==pool['sha256']
    data=torch.load(DATA32,weights_only=True,map_location='cpu');a=data['train']
    assert a.shape==(1505,9,32,32) and data['validation'].shape==(132,9,32,32)
    loga=(a+1e-6).log();mean=loga.mean((0,2,3));std=loga.std((0,2,3),unbiased=False);assert (std>0).all()
    sources={n:base.sha(ROOT/n) for n in ['v151_standard32.py','standard32_components.py','hud32_models.py','v125_capacity.py','v126_run_diagnostic.py']}
    lib=Path(diffusers.__file__).parent
    libraries={str(p.relative_to(lib)):base.sha(p) for p in sorted(lib.rglob('*.py'))}
    cfg=dict(sources=sources,diffusers_sources=libraries,versions={n:importlib.metadata.version(n) for n in ['torch','diffusers','huggingface-hub','numpy','sympy']},
        data_path=str(DATA32),data_sha256=pool['sha256'],mean=mean.tolist(),std=std.tolist(),log_epsilon=1e-6,
        normalization='Mean/std of log(A+1e-6), full1505 training only; softmax inverse; no intermediate simplex projection or output filtering.',
        unet_config=json.loads(json.dumps(C.UNET)),scheduler=C.SCHED,parameter_counts={'unet':32541881,'dit':32572944},
        order=['unet','dit'],initialization_seed=15113,training_noise_seed=15113,batch_order_seed=151000,
        updates_each=8000,batch=16,micro=4,learning_rate=1e-4,warmup_steps=500,optimizer='AdamW',weight_decay=0.,betas=[.9,.999],
        ema=.999,clip=2.,objective='Uniform t0..999, epsilon MSE; no edge/rollout/auxiliary loss.',
        initial_output='Both output heads explicitly zero; remaining architecture-specific initialization retained.',
        precision='bf16 forward,FP32loss/optimizer;TF32off,cudnn benchmarkoff/deterministicon',
        milestones=[2000,4000,6000,8000],sampling_seeds=[12680013,12680014,12680015],sampling_steps=250,
        sample_count=32,outputs_per_model=384,final_outputs_per_model=192,
        budget='8000 updates each,16000 total; no automatic extension. Equal updates/exposure not equal GPUtime. One initial training seed; not a final architecture superiority result.',
        scope='Same32x32 fullpool/log representation/epsilon objective/scheduler for both fresh architectures. Different resolution, data size and objective from prior64 candidate; cannot attribute that cross-experiment change to architecture.',
        test_used=False,official_hud_reproduction=False)
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==cfg
    return cfg,data

def tensors(cfg,data):
    mean=torch.tensor(cfg['mean'],device='cuda').view(1,9,1,1);std=torch.tensor(cfg['std'],device='cuda').view(1,9,1,1)
    return C.encode(data['train'].cuda(),mean,std),mean,std

def optimizer(net):return torch.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.999),weight_decay=0.)

def update(net,opt,bank,rng,step):
    for g in opt.param_groups:g['lr']=1e-4*min(step/500,1.)
    ids=C.batch_indices(step);z=bank[ids.cuda()]
    t=torch.randint(1000,(16,),device='cuda',generator=rng)
    noise=torch.randn(z.shape,device='cuda',generator=rng)
    # Standard forward expression independently checked against official add_noise in preflight.
    alpha=update.alpha[t,None,None,None];x=alpha.sqrt()*z+(1-alpha).sqrt()*noise
    opt.zero_grad(set_to_none=True);total=0.
    for i in range(0,16,4):
        eps=C.predict(net,x[i:i+4],t[i:i+4]);loss=(eps-noise[i:i+4]).square().mean()/4
        assert torch.isfinite(loss);loss.backward();total+=float(loss.detach())
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
    return ids,total,float(norm)

def preflight(cfg,data):
    bank,mean,std=tensors(cfg,data);s=C.scheduler()
    update.alpha=s.alphas_cumprod.cuda()
    original=data['train'][:16].cuda();roundtrip=C.decode(C.encode(original,mean,std),mean,std)
    assert float((roundtrip-original).abs().max())<1e-5
    for j,t in enumerate(s.timesteps):assert int(s.previous_timestep(t))==(int(s.timesteps[j+1]) if j<249 else -1)
    z=bank[:4].double();noise=torch.randn_like(z);tt=torch.tensor([0,48,500,999],device='cuda')
    q=s.add_noise(z,noise,tt);alpha=s.alphas_cumprod.cuda().double()[tt,None,None,None]
    torch.testing.assert_close(q,alpha.sqrt()*z+(1-alpha).sqrt()*noise,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close((q-(1-alpha).sqrt()*noise)/alpha.sqrt(),z,rtol=1e-9,atol=1e-9)
    # Exact epsilon oracle must return the clean standardized log image; clipping disabled.
    for i,t in enumerate(tt):
        ss=C.scheduler();ss.set_timesteps(timesteps=[int(t)],device='cuda')
        pred=ss.step(noise[i:i+1],t,q[i:i+1],generator=torch.Generator(device='cuda').manual_seed(151)).pred_original_sample
        torch.testing.assert_close(pred,z[i:i+1],rtol=1e-4,atol=1e-4)
    visits=torch.zeros(1505,dtype=torch.int64)
    for step in range(1,8001):visits.index_add_(0,C.batch_indices(step),torch.ones(16,dtype=torch.int64))
    assert int(visits.sum())==128000 and int(visits.max()-visits.min())<=1
    checks=[]
    for kind in cfg['order']:
        net=C.model(kind).cuda();assert sum(p.numel() for p in net.parameters())==cfg['parameter_counts'][kind]
        opt=optimizer(net);rng=torch.Generator(device='cuda').manual_seed(cfg['training_noise_seed'])
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        for step in range(1,4):ids,loss,norm=update(net,opt,bank,rng,step)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        assert all(torch.isfinite(p).all() for p in net.parameters())
        fixed=bank[:2];t=torch.tensor([0,999],device='cuda');net.eval()
        with torch.no_grad():expected=C.predict(net,fixed,t)
        # Real torch serialization and fresh optimizer/model restoration, not just shape checks.
        p=OUT/f'preflight_{kind}.pt';torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),generator=rng.get_state()),p)
        saved=torch.load(p,map_location='cpu',weights_only=True)
        restored=C.model(kind).cuda().eval();restored.load_state_dict(saved['model']);ropt=optimizer(restored);ropt.load_state_dict(saved['optimizer'])
        rr=torch.Generator(device='cuda');rr.set_state(saved['generator']);assert torch.equal(rr.get_state(),rng.get_state())
        assert all(torch.equal(a,b) for a,b in zip(net.parameters(),restored.parameters()))
        with torch.no_grad():torch.testing.assert_close(C.predict(restored,fixed,t),expected,rtol=0,atol=0)
        for key,state in opt.state_dict()['state'].items():
            for name,v in state.items():torch.testing.assert_close(v.cpu(),ropt.state_dict()['state'][key][name].cpu(),rtol=0,atol=0)
        reserved=torch.cuda.max_memory_reserved();assert reserved<10*2**30
        checks.append(dict(kind=kind,parameters=cfg['parameter_counts'][kind],three_update_seconds=seconds,
            epsilon_mse=loss,gradient_norm=norm,peak_reserved_bytes=reserved,serialized_model_optimizer_rng_restore_exact=True))
        del net,opt,restored,ropt,saved;gc.collect();torch.cuda.empty_cache()
    base.write_json(OUT/'preflight.json',dict(passed=True,sources=cfg['sources'],roundtrip_max_error=float((roundtrip-original).abs().max()),
        forward_and_oracle_epsilon_pass=True,sampling_mapping_pass=True,full_budget_visits_min=int(visits.min()),full_budget_visits_max=int(visits.max()),
        models=checks,preflight_states_discarded_from_training=True,test_used=False))
    base.write_json(OUT/'protocol.json',cfg);emit('preflight_passed',models=checks)

def measure(folder,kind,net,ema,mean,std,E,step,seed):
    marker=folder/f'visual_step{step}_seed{seed}.json'
    if marker.exists():
        m=read(marker)
        for w in ['raw','ema']:assert base.sha(Path(m[w]['path']))==m[w]['sha256']
        return
    m=dict(step=step,seed=seed,kind=kind,test_used=False)
    for w,model in [('raw',net),('ema',ema)]:
        torch.cuda.synchronize();start=time.perf_counter();a,maximum=C.sample(model,mean,std,seed)
        seconds=time.perf_counter()-start;p=folder/f'{w}_step{step}_seed{seed}.npz';np.savez_compressed(p,abundance=a)
        panel(p.with_name(p.stem+'_all32.png'),[(f'{kind} {w} step{step} seed{seed}; {i+1}-{i+8}; unpaired32px; no filtering',a[i:i+8]) for i in range(0,32,8)],E)
        m[w]=dict(path=str(p),sha256=base.sha(p),shape=list(a.shape),seconds=seconds,terminal_abs_standardized_log_max=maximum)
        emit('sampled',kind=kind,step=step,seed=seed,weights=w,seconds=seconds)
    base.write_json(marker,m)

def train(cfg,data,kind):
    folder=OUT/kind;folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        d=read(folder/'complete.json');assert base.sha(folder/'checkpoint_step8000.pt')==d['checkpoint_sha256'];return
    net=C.model(kind,cfg['initialization_seed']).cuda();ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=optimizer(net);rng=torch.Generator(device='cuda').manual_seed(cfg['training_noise_seed']);bank,mean,std=tensors(cfg,data)
    update.alpha=C.scheduler().alphas_cumprod.cuda();step0=0;seconds=0.;visits=torch.zeros(1505,dtype=torch.int64)
    def save(step,path):
        tmp=path.with_suffix('.tmp');torch.save(dict(config=cfg,kind=kind,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
            generator=rng.get_state(),step=step,training_seconds=seconds,visits=visits),tmp);tmp.replace(path)
    if (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',weights_only=True,map_location='cuda');assert state['config']==cfg and state['kind']==kind
        net.load_state_dict(state['model']);ema.load_state_dict(state['ema']);opt.load_state_dict(state['optimizer']);rng.set_state(state['generator'].cpu())
        step0=state['step'];seconds=state['training_seconds'];visits=state['visits'].cpu();del state
    elif not (folder/'initial.pt').exists():save(0,folder/'initial.pt')
    else:
        initial=torch.load(folder/'initial.pt',weights_only=True,map_location='cpu');assert initial['config']==cfg
        assert all(torch.equal(v.cpu(),initial['model'][k]) for k,v in net.state_dict().items());del initial
    fields=['step','epsilon_mse','gradient_norm','training_seconds'];curve=folder/'learning_curves.csv'
    old=list(csv.DictReader(curve.open())) if curve.exists() else []
    with curve.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in old if int(r['step'])<=step0)
    def measurements(step):
        cp=folder/f'checkpoint_step{step}.pt'
        if not cp.exists():save(step,cp)
        seeds=cfg['sampling_seeds'] if step==8000 else cfg['sampling_seeds'][:1]
        for seed in seeds:measure(folder,kind,net,ema,mean,std,data['E'].numpy(),step,seed)
    if step0 in cfg['milestones']:measurements(step0)
    emit('stage_start',kind=kind,step=step0,end=8000);torch.cuda.reset_peak_memory_stats()
    with curve.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        for step in range(step0+1,8001):
            net.train();torch.cuda.synchronize();start=time.perf_counter();ids,loss,norm=update(net,opt,bank,rng,step)
            visits.index_add_(0,ids,torch.ones(16,dtype=torch.int64))
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
            torch.cuda.synchronize();seconds+=time.perf_counter()-start
            if step==step0+1 or step%100==0:
                row=dict(step=step,epsilon_mse=loss,gradient_norm=norm,training_seconds=seconds);w.writerow(row);f.flush();emit('training',kind=kind,**row)
            if step%500==0:
                assert int(visits.sum())==step*16 and int(visits.max()-visits.min())<=1
                save(step,folder/'last.pt')
            if step in cfg['milestones']:measurements(step)
            if torch.cuda.max_memory_reserved()>10*2**30:raise RuntimeError('memory_guard')
    pair=None
    if kind=='dit':
        other=torch.load(OUT/'unet/checkpoint_step8000.pt',weights_only=True,map_location='cpu')
        pair=torch.equal(rng.get_state().cpu(),other['generator'].cpu()) and torch.equal(visits,other['visits']);assert pair;del other
    base.write_json(folder/'complete.json',dict(execution_complete=True,kind=kind,updates=8000,parameters=cfg['parameter_counts'][kind],
        training_seconds=seconds,peak_reserved_bytes=torch.cuda.max_memory_reserved(),checkpoint_sha256=base.sha(folder/'checkpoint_step8000.pt'),
        main_rng_and_visits_pair=pair,visits_min=int(visits.min()),visits_max=int(visits.max()),outputs=384,final_outputs=192,
        visual_review_pending=True,test_used=False))
    emit('stage_complete',kind=kind,training_seconds=seconds)
    del net,ema,opt,bank;gc.collect();torch.cuda.empty_cache()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args();settings();cfg,data=prepare()
    if args.preflight_only:preflight(cfg,data);return
    check=read(OUT/'preflight.json');assert check['passed'] and check['sources']==cfg['sources']
    lock=OUT/'run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        for kind in cfg['order']:train(cfg,data,kind)
        base.write_json(OUT/'queue_complete.json',dict(execution_complete=True,updates=16000,outputs=768,final_outputs=384,
            visual_review_pending=True,test_used=False));emit('queue_complete')
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
