"""Bounded author UnmixDiff diffusion-recipe adapter, with immutable source.

Not a full paper reproduction: shared local teacher, 9 channels, 32px, N8.
The author network, p_losses, p_sample, initialization and Adam are retained.
"""
import argparse
import csv
import importlib.util
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import v151_standard32 as R
import v155_learnability as L

OUT=R.ROOT/'diagnostics/v158_reference_recipe_20260912'
SOURCE=R.ROOT/'diagnostics/v152_reference_audit_20260912/unmixdiff_source/diffusionmodel__networks.py'
CONFIG=dict(in_channel=9,out_channel=9,inner_channel=64,norm_groups=32,channel_mults=[1,2,4,8,8],attn_res=[16],res_blocks=2,dropout=.2,image_size=32)
SCHEDULE=dict(schedule='linear',n_timestep=2000,linear_start=1e-6,linear_end=1e-2)

def emit(event,**kwargs):
    r=dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S'),**kwargs)
    R.base.write_json(OUT/'status.json',r);print(json.dumps(r),flush=True)

def module():
    spec=importlib.util.spec_from_file_location('v158_author_networks',SOURCE)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def prepare():
    R.settings();cfg,data=R.prepare();OUT.mkdir(exist_ok=True)
    original=R.read(R.ROOT/'diagnostics/model_size_literature_20260910/parameter-counts.json')['models'][0]
    assert R.base.sha(SOURCE)==original['source_sha256']
    author=module()
    with torch.device('meta'):count=sum(p.numel() for p in author.UNet(**CONFIG).parameters())
    p=dict(experiment='V158',author_commit=original['commit'],author_source=str(SOURCE),author_sha256=R.base.sha(SOURCE),
        adapter_sha256=R.base.sha(Path(__file__)),data_sha256=cfg['data_sha256'],support_indices=R.read(L.OUT/'protocol.json')['support_indices'],
        network=CONFIG,schedule=SCHEDULE,parameters=count,updates=8000,batch=8,learning_rate=1e-4,seed=15813,
        sampling_seeds=[12680013,12680014,12680015],sample_count=32,sampling_microbatch=8,
        milestones=[2000,4000,6000,8000],interim_count=8,optimizer='Author Adam defaults beta(.9,.999), eps1e-8,wd0; no warmup, no gradient clipping, no EMA',
        objective='Call author GaussianDiffusion.p_losses unchanged, epsilon L1 sum divided by B*C*H*W; batch-shared interval and per-example continuous noise level.',
        precision='FP32 forward/loss/optimizer; TF32off; deterministic cudnn; matches author absence of AMP',
        representation='2*A-1; inverse (z+1)/2; author x0 clipping at every adjacent step. No final softmax, renormalization, filtering, contrast stretch.',
        initialization='Author CPU orthogonal initialization; original output head is not zeroed.',
        adaptations=['Original256px/5channels ->32px/9channels; same channel multipliers and attention resolution16. This relocates attention to a different level and changes parameter count.',
          'Local fixed teacher eight supports, batch8 visits each once/update in a seeded permutation; original complete data/AE not reproduced.',
          'Sampling uses author p_sample for all2000 steps but returns full batch rather than original p_sample_loop ret_img[-1]; avoids discarded outputs and intermediate retention.',
          'Isolated deterministic sampling RNG; checkpoint all training RNG including NumPy and dropout; full32 output batch split8 for VRAM.',
          'Fixed8000 update diagnostic;64k presentations vs V155128k; not matched capacity/compute/exposure. No claims of single-factor causation.'],
        gate='Raw96 outputs: >=90% nearest-support abundance MSE<1e-3 AND all96 visual review; report unnormalized abundance sums and HSI/edge errors; not generalization.',
        budget=dict(max_updates=8000,max_training_seconds=5400,max_sampling_seconds_per_event=1800,max_reserved_gib=10.5,extensions=0),
        interpretation='Reference success enables ablations. Reference failure at this budget does not refute author paper or uniquely identify data/architecture cause.',test_used=False)
    if (OUT/'protocol.json').exists():assert R.read(OUT/'protocol.json')==p
    else:R.base.write_json(OUT/'protocol.json',p)
    return data,p

def build(initialize=True):
    author=module();torch.manual_seed(15813);np.random.seed(15813)
    net=author.UNet(**CONFIG)
    if initialize:author.init_weights(net,init_type='orthogonal')
    d=author.GaussianDiffusion(net,image_size=32,channels=9,loss_type='l1',conditional=False).cuda()
    d.set_loss('cuda');d.set_new_noise_schedule(SCHEDULE,'cuda');return d

def rng_state():
    name,keys,pos,has,cached=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=dict(name=name,keys=keys.tolist(),pos=pos,has=has,cached=cached))

def restore_rng(s):
    torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda']);n=s['numpy']
    np.random.set_state((n['name'],np.asarray(n['keys'],dtype=np.uint32),n['pos'],n['has'],n['cached']))

def step(d,opt,bank,index):
    d.train();ids=torch.randperm(8,generator=torch.Generator().manual_seed(158000+index))
    opt.zero_grad(set_to_none=True);loss=d({'Abu':bank[ids.cuda()]})/bank.numel()
    assert torch.isfinite(loss);loss.backward()
    norms=torch.stack([g.grad.detach().norm() for g in d.parameters() if g.grad is not None]);norm=norms.norm()
    assert torch.isfinite(norm);opt.step();return float(loss.detach()),float(norm)

@torch.no_grad()
def sample(d,seed,count=32):
    was=d.training;d.eval();started=time.perf_counter();arrays=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed);initial=torch.randn(count,9,32,32,device='cuda')
        for start in range(0,count,8):
            x=initial[start:start+8]
            for t in range(1999,-1,-1):
                x=d.p_sample(x,t)
                assert torch.isfinite(x).all()
            arrays.append(((x+1)/2).cpu().numpy())
    d.train(was);a=np.concatenate(arrays)
    assert a.shape==(count,9,32,32) and np.isfinite(a).all() and a.min()>=-1e-5 and a.max()<=1+1e-5
    return a,time.perf_counter()-started

def preflight(data,p):
    emit('preflight_initializing');d=build();assert sum(q.numel() for q in d.parameters())==p['parameters']
    target=data['train'][p['support_indices']].cuda();bank=target*2-1
    torch.testing.assert_close((bank+1)/2,target,atol=3e-8,rtol=0)
    # Independent NumPy schedule and posterior coefficients.
    beta=np.linspace(1e-6,1e-2,2000);alpha=np.cumprod(1-beta);prev=np.r_[1,alpha[:-1]]
    for name,expected in dict(alphas_cumprod=alpha,posterior_mean_coef1=beta*np.sqrt(prev)/(1-alpha),posterior_mean_coef2=(1-prev)*np.sqrt(1-beta)/(1-alpha)).items():
        np.testing.assert_allclose(getattr(d,name).cpu().numpy(),expected,rtol=1e-6,atol=1e-8)
    # Actual author q_sample and p_losses: same RNG, independent explicit L1 formula.
    d.eval();before=rng_state();loss=d({'Abu':bank})/bank.numel();restore_rng(before)
    t=np.random.randint(1,2001);level=torch.tensor(np.random.uniform(d.sqrt_alphas_cumprod_prev[t-1],d.sqrt_alphas_cumprod_prev[t],size=8),dtype=torch.float32,device='cuda').view(8,1)
    noise=torch.randn_like(bank);x=level[:,:,None,None]*bank+(1-level[:,:,None,None]**2).sqrt()*noise
    with torch.no_grad():expected=(d.denoise_fn(x,level)-noise).abs().mean()
    torch.testing.assert_close(loss,expected,rtol=1e-6,atol=1e-6);del loss,expected
    # End-to-end singleton oracle through actual author p_sample, full batch retained.
    class Oracle(torch.nn.Module):
        def forward(self,x,level):
            return (d.sqrt_recip_alphas_cumprod[self.t]*x-bank)/d.sqrt_recipm1_alphas_cumprod[self.t]
    original=d.denoise_fn;oracle=Oracle();d.denoise_fn=oracle
    with torch.no_grad():
        x=torch.randn_like(bank)
        for t in range(1999,-1,-1):oracle.t=t;x=d.p_sample(x,t)
    oracle_a=((x+1)/2).cpu().numpy();maxerr=float(abs(oracle_a-target.cpu().numpy()).max());assert maxerr<2e-5
    np.savez_compressed(OUT/'oracle8.npz',abundance=oracle_a)
    R.panel(OUT/'oracle8.png',[('Author sampler singleton targets8; diagnostic oracle, not trained outputs',oracle_a)],data['E'].numpy());d.denoise_fn=original
    opt=torch.optim.Adam(d.parameters(),lr=1e-4);torch.cuda.reset_peak_memory_stats();times=[]
    for index in range(1,9):
        torch.cuda.synchronize();tick=time.perf_counter();value,norm=step(d,opt,bank,index);torch.cuda.synchronize();times.append(time.perf_counter()-tick)
    # Save and restore actual checkpoint, including dropout and numpy noise RNG.
    statepath=OUT/'preflight_state.pt';torch.save(dict(model=d.state_dict(),optimizer=opt.state_dict(),rng=rng_state()),statepath)
    saved=torch.load(statepath,map_location='cpu',weights_only=True)
    first=step(d,opt,bank,9);fingerprint=[q.detach().cpu().clone() for q in d.parameters()];after=rng_state()
    d.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);second=step(d,opt,bank,9)
    assert first==second and all(torch.equal(a,b.cpu()) for a,b in zip(fingerprint,d.parameters()))
    assert torch.equal(after['cuda'],rng_state()['cuda']) and after['numpy']==rng_state()['numpy'];del saved,fingerprint
    d.eval();x=bank[:8];torch.cuda.synchronize();tick=time.perf_counter()
    with torch.no_grad():
        for t in range(999,949,-1):x=d.p_sample(x,t)
    torch.cuda.synchronize();sample_step=(time.perf_counter()-tick)/50
    result=dict(passed=True,protocol_sha256=R.base.sha(OUT/'protocol.json'),parameters=p['parameters'],roundtrip_pass=True,independent_schedule_pass=True,
        author_loss_formula_pass=True,full_batch_oracle_max_error=maxerr,finite_updates=9,serialized_next_update_bitwise_equal=True,
        training_seconds_per_update=float(np.median(times[2:])),estimated8000_training_seconds=float(np.median(times[2:])*8000),
        estimated32_sampling_seconds=sample_step*2000*4,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        preflight_weights_discarded=True,oracle_visual_pending=True)
    assert result['peak_reserved_gib']<p['budget']['max_reserved_gib']
    R.base.write_json(OUT/'preflight.json',result);emit('preflight_complete',**result)

def train(data,p):
    pre=R.read(OUT/'preflight.json');assert pre['passed'] and pre['protocol_sha256']==R.base.sha(OUT/'protocol.json')
    assert R.read(OUT/'preflight_visual_review.json')['passed']
    emit('initializing_training');d=build();opt=torch.optim.Adam(d.parameters(),lr=1e-4)
    bank=(data['train'][p['support_indices']]*2-1).cuda();seconds=0.;start=0
    def save(index,path):
        temp=path.with_suffix('.tmp');torch.save(dict(protocol=p,model=d.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),step=index,training_seconds=seconds,visits=[index]*8),temp);temp.replace(path)
    if (OUT/'last.pt').exists():
        s=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True);assert s['protocol']==p
        d.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);restore_rng(s['rng']);start=s['step'];seconds=s['training_seconds'];del s
    else:save(0,OUT/'initial.pt')
    def measure(index):
        event_started=time.perf_counter();cp=OUT/f'checkpoint_step{index}.pt'
        if not cp.exists():save(index,cp)
        for seed in p['sampling_seeds'] if index==8000 else p['sampling_seeds'][:1]:
            marker=OUT/f'visual_step{index}_seed{seed}.json'
            if marker.exists():continue
            count=32 if index==8000 else 8;emit('sampling_started',step=index,seed=seed,count=count)
            before=rng_state();a,elapsed=sample(d,seed,count);after=rng_state()
            assert torch.equal(before['cpu'],after['cpu']) and torch.equal(before['cuda'],after['cuda']) and before['numpy']==after['numpy']
            path=OUT/f'raw_step{index}_seed{seed}.npz';np.savez_compressed(path,abundance=a)
            R.panel(path.with_name(path.stem+f'_all{count}.png'),[(f'V158 author-recipe adapted raw step{index}; seed{seed}; {i+1}-{i+8}; no filtering',a[i:i+8]) for i in range(0,count,8)],data['E'].numpy())
            values,ids=L.nearest(a,data['train'][p['support_indices']]);sums=a.sum(1)
            r=dict(step=index,seed=seed,count=count,path=str(path),sha256=R.base.sha(path),sampling_seconds=elapsed,
                nearest_mse=float(values.mean()),passed_samples=int((values<1e-3).sum()),occupancy=torch.bincount(ids,minlength=8).tolist(),
                abundance_sum_min=float(sums.min()),abundance_sum_max=float(sums.max()),abundance_sum_mae=float(abs(sums-1).mean()),training_rng_preserved=True)
            R.base.write_json(marker,r);emit('sampling_complete',**r)
            assert time.perf_counter()-event_started<p['budget']['max_sampling_seconds_per_event']
    if start in p['milestones']:measure(start)
    curve=OUT/'learning_curves.csv';fields=['step','epsilon_l1','gradient_norm','training_seconds']
    rows=list(csv.DictReader(curve.open())) if curve.exists() else []
    with curve.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in rows if int(r['step'])<=start)
    torch.cuda.reset_peak_memory_stats();emit('training_started',step=start,end=8000,parameters=p['parameters'])
    with curve.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        for index in range(start+1,8001):
            torch.cuda.synchronize();tick=time.perf_counter();loss,norm=step(d,opt,bank,index);torch.cuda.synchronize();seconds+=time.perf_counter()-tick
            if index%100==0 or index==start+1:
                r=dict(step=index,epsilon_l1=loss,gradient_norm=norm,training_seconds=seconds);w.writerow(r);f.flush();emit('training',**r)
            if index%500==0:save(index,OUT/'last.pt')
            if index in p['milestones']:measure(index)
            assert seconds<p['budget']['max_training_seconds'] and torch.cuda.max_memory_reserved()/2**30<p['budget']['max_reserved_gib']
    assert R.base.sha(SOURCE)==p['author_sha256'] and R.base.sha(Path(__file__))==p['adapter_sha256']
    R.base.write_json(OUT/'complete.json',dict(execution_complete=True,updates=8000,training_seconds=seconds,parameters=p['parameters'],visits=[8000]*8,
        checkpoint_sha256=R.base.sha(OUT/'checkpoint_step8000.pt'),final_count=96,saved_count=120,visual_review_pending=True,integrity_audit_pending=True,test_used=False))
    emit('execution_complete_review_pending',training_seconds=seconds)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');args=ap.parse_args();data,p=prepare()
    lock=OUT/'run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        if args.preflight:preflight(data,p)
        else:train(data,p)
    except Exception as error:R.base.write_json(OUT/'failure.json',dict(error=repr(error)));raise
    finally:lock.unlink(missing_ok=True)
