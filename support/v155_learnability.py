"""Finite-support epsilon oracle, then a fresh same-recipe U-Net fit on eight tiles."""
import argparse
import copy
import csv
import gc
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import v151_standard32 as R
import standard32_components as C

BASEOUT=R.OUT
OUT=R.ROOT/'diagnostics/v155_learnability_20260912'
TIMES=[0,10,48,100,250,500,750,999]

def indices(step,n=8):
    assert n==8
    return torch.cat([torch.randperm(8,generator=torch.Generator().manual_seed(151000+2*(step-1)+j)) for j in range(2)])

def prepare():
    R.OUT=BASEOUT;cfg,data=R.prepare()
    score=data['train'].var((2,3),unbiased=False).mean(1)
    ranks=[int(q*1504) for q in [.05,.2,.35,.5,.65,.8,.9,.98]]
    ids=torch.argsort(score,stable=True)[ranks].tolist();assert len(set(ids))==8
    p=dict(experiment='V155',sources={str(R.ROOT/n):R.base.sha(R.ROOT/n) for n in ['v155_learnability.py','v151_standard32.py','standard32_components.py','v126_run_diagnostic.py','hud32_models.py']},
        base_protocol_sha256=R.base.sha(BASEOUT/'protocol.json'),data_sha256=cfg['data_sha256'],
        support_indices=ids,support_selection='Eight predeclared quantiles of training abundance spatial variance; no generated-output selection.',
        mean=cfg['mean'],std=cfg['std'],log_epsilon=1e-6,normalization='Keep V151 full-training moments fixed; only support changes1505to8.',
        parameters=32541881,seed=15113,updates=8000,batch=16,micro=4,learning_rate=1e-4,warmup_steps=500,
        optimizer='AdamW beta(.9,.999) wd0',ema=.999,clip=2.,precision=cfg['precision'],scheduler=cfg['scheduler'],
        milestones=[2000,4000,6000,8000],sampling_seeds=[12680013,12680014,12680015],sampling_steps=250,
        oracle='Uniform empirical prior over the8known clean log coordinates. Exact Gaussian forward conditional posterior mean of z0, converted to epsilon. Not a trained model or new-image generator.',
        oracle_formula='w_i=softmax(-||x_t-sqrt(alpha_bar)*z_i||^2/(2*(1-alpha_bar))); eps=(x_t-sqrt(alpha_bar)*sum_i(w_i*z_i))/sqrt(1-alpha_bar).',
        oracle_sampling_steps=[250,1000],oracle_seed=12680013,oracle_count_each=32,
        oracle_gate='Every terminal sample nearest-support abundance MSE <1e-5, all finite/simplex. Also inspect all64 oracle outputs and8support targets before neural training.',
        neural_gate='Predeclared numerical fit screen: >=90% of all96raw or all96EMA terminal samples have nearest-support abundance MSE<1e-3; report raw/EMA separately, support occupancy and spectral/edge errors; full visual inspection still required. This is intentional memorization, not generalization.',
        budget='One fresh8000update run only; no extension. Expected25min training plus7-10min sampling/audit. Abort on nonfinite or >10GiB GPU reservation.',
        hypothesis='If oracle passes but neural8 fails, prioritize finite-budget network/optimization ability to fit. If neural8 passes while full1505 fails, prioritize task scale/coverage/optimization; does not uniquely prove data shortage or overfitting.',
        historical_distinction='V130 was4tiles64pxDiT, affine clean-A regression, different loop. V155 tests32pxU-Net epsilon objective plus exact finite-support reference.',test_used=False)
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():assert R.read(OUT/'protocol.json')==p
    else:R.base.write_json(OUT/'protocol.json',p)
    return cfg,data,p

def inputs(cfg,data,p):
    a=data['train'][p['support_indices']].cuda()
    m=torch.tensor(cfg['mean'],device='cuda').view(1,9,1,1);s=torch.tensor(cfg['std'],device='cuda').view(1,9,1,1)
    return a,C.encode(a,m,s),m,s

class Oracle(torch.nn.Module):
    def __init__(self,bank):
        super().__init__();self.register_buffer('bank',bank.flatten(1).double());self.register_buffer('alpha',C.scheduler().alphas_cumprod.cuda().double())
    def forward(self,x,t):
        # Override outer bf16 autocast: posterior weights are sensitive to squared distances.
        with torch.autocast('cuda',enabled=False):
            xx=x.double().flatten(1);a=self.alpha[t.long()].view(-1,1);sig=(1-a).sqrt()
            distances=(xx[:,None,:]-a.sqrt()[:,:,None]*self.bank[None,:,:]).square().sum(2)
            weights=(-distances/(2*(1-a))).softmax(1)
            clean=weights@self.bank
            eps=(xx-a.sqrt()*clean)/sig
        return eps.reshape_as(x).float()

def nearest(a,target):
    x=torch.as_tensor(a).double();y=torch.as_tensor(target).double()
    dist=(x[:,None]-y[None]).square().mean((2,3,4));value,idx=dist.min(1)
    return value,idx

def oracle_preflight(cfg,data,p):
    a,bank,m,s=inputs(cfg,data,p);net=Oracle(bank).eval()
    t=torch.tensor([0,48,500,999],device='cuda');noise=torch.randn_like(bank[:4]);alpha=C.scheduler().alphas_cumprod.cuda()[t,None,None,None]
    xt=alpha.sqrt()*bank[:4]+(1-alpha).sqrt()*noise
    # Independent direct posterior formula on CPU for four known noisy states.
    aa=alpha.cpu().double();xx=xt.cpu().double();bb=bank.cpu().double()
    d=(xx[:,None]-aa.sqrt()[:,None]*bb[None]).square().sum((2,3,4))
    weights=torch.softmax(-d/(2*(1-aa[:,0,0,0,None])),1)
    clean=torch.einsum('nk,kchw->nchw',weights,bb)
    expected=(xx-aa.sqrt()*clean)/(1-aa).sqrt()
    with torch.no_grad():actual=C.predict(net,xt,t).cpu()
    torch.testing.assert_close(actual.double(),expected,atol=2e-5,rtol=2e-5)
    # Uniform one-point limiting case must yield the exact target for every t.
    one=Oracle(bank[:1]).eval()
    with torch.no_grad():e=C.predict(one,xt,t);recovered=(xt-(1-alpha).sqrt()*e)/alpha.sqrt()
    torch.testing.assert_close(recovered,bank[:1].expand(4,-1,-1,-1),atol=1e-4,rtol=1e-4)
    original_scheduler=C.scheduler;records=[]
    try:
        for steps in p['oracle_sampling_steps']:
            def scheduler(device='cuda',steps=steps):
                ss=original_scheduler(device);ss.set_timesteps(steps,device=device);return ss
            C.scheduler=scheduler
            start=time.perf_counter();result,_=C.sample(net,m,s,p['oracle_seed'])
            vals,ids=nearest(result,a.cpu());path=OUT/f'oracle_steps{steps}.npz';np.savez_compressed(path,abundance=result)
            R.panel(OUT/f'oracle_steps{steps}_all32.png',[(f'Exact empirical8 oracle steps{steps}; memory diagnostic only; {i+1}-{i+8}',result[i:i+8]) for i in range(0,32,8)],data['E'].numpy())
            rec=dict(steps=steps,seconds=time.perf_counter()-start,max_nearest_abundance_mse=float(vals.max()),
                nearest_support_indices=ids.tolist(),support_occupancy=torch.bincount(ids,minlength=8).tolist(),path=str(path),sha256=R.base.sha(path))
            records.append(rec);assert float(vals.max())<1e-5,rec
    finally:C.scheduler=original_scheduler
    R.panel(OUT/'support8.png',[('Fixed8 training targets: intentional memorization sanity check, no test use',a.cpu().numpy())],data['E'].numpy())
    initial=torch.load(BASEOUT/'unet/initial.pt',map_location='cpu',weights_only=True)
    network=C.model('unet',15113).cuda();assert all(torch.equal(v.cpu(),initial['model'][k]) for k,v in network.state_dict().items());del initial
    C.batch_indices=indices;R.update.alpha=original_scheduler().alphas_cumprod.cuda();opt=R.optimizer(network);g=torch.Generator(device='cuda').manual_seed(15113)
    for step in range(1,4):ids,loss,norm=R.update(network,opt,bank,g,step)
    statepath=OUT/'preflight_state.pt';torch.save(dict(model=network.state_dict(),optimizer=opt.state_dict(),generator=g.get_state()),statepath)
    saved=torch.load(statepath,map_location='cpu',weights_only=True);restored=C.model('unet').cuda();restored.load_state_dict(saved['model']);ropt=R.optimizer(restored);ropt.load_state_dict(saved['optimizer'])
    assert all(torch.equal(x,y) for x,y in zip(network.parameters(),restored.parameters()))
    rr=torch.Generator(device='cuda');rr.set_state(saved['generator']);assert torch.equal(rr.get_state(),g.get_state())
    for key,st in opt.state_dict()['state'].items():
        for name,v in st.items():torch.testing.assert_close(v.cpu(),ropt.state_dict()['state'][key][name].cpu(),rtol=0,atol=0)
    report=dict(passed=True,protocol_sha256=R.base.sha(OUT/'protocol.json'),oracle_cpu_formula_pass=True,oracle_singleton_pass=True,
        initial_weights_equal_v151=True,three_updates_finite=True,model_optimizer_rng_restore_exact=True,epsilon_mse=loss,gradient_norm=norm,
        oracle_results=records,oracle_visual_review_pending=True,preflight_weights_not_used=True)
    R.base.write_json(OUT/'preflight.json',report);print(json.dumps(report),flush=True)

def train(cfg,data,p):
    assert R.read(OUT/'preflight.json')['protocol_sha256']==R.base.sha(OUT/'protocol.json')
    assert R.read(OUT/'oracle_visual_review.json')['passed']
    folder=OUT/'unet';folder.mkdir(exist_ok=True);R.OUT=OUT;C.batch_indices=indices
    a,bank,m,s=inputs(cfg,data,p);net=C.model('unet',15113).cuda();ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=R.optimizer(net);g=torch.Generator(device='cuda').manual_seed(15113);R.update.alpha=C.scheduler().alphas_cumprod.cuda()
    seconds=0.;startstep=0;visits=torch.zeros(8,dtype=torch.long)
    def save(step,path):
        temp=path.with_suffix('.tmp');torch.save(dict(protocol=p,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),step=step,training_seconds=seconds,visits=visits),temp);temp.replace(path)
    if (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True);assert state['protocol']==p
        net.load_state_dict(state['model']);ema.load_state_dict(state['ema']);opt.load_state_dict(state['optimizer']);g.set_state(state['generator'])
        startstep=state['step'];seconds=state['training_seconds'];visits=state['visits'];del state
    else:save(0,folder/'initial.pt')
    fields=['step','epsilon_mse','gradient_norm','training_seconds'];curve=folder/'learning_curves.csv'
    rows=list(csv.DictReader(curve.open())) if curve.exists() else []
    with curve.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in rows if int(r['step'])<=startstep)
    def measure(step):
        cp=folder/f'checkpoint_step{step}.pt'
        if not cp.exists():save(step,cp)
        for seed in p['sampling_seeds'] if step==8000 else p['sampling_seeds'][:1]:R.measure(folder,'unet_N8',net,ema,m,s,data['E'].numpy(),step,seed)
    if startstep in p['milestones']:measure(startstep)
    R.emit('training_started',support=8,step=startstep,end=8000);torch.cuda.reset_peak_memory_stats()
    with curve.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        for step in range(startstep+1,8001):
            net.train();torch.cuda.synchronize();tick=time.perf_counter();ids,loss,norm=R.update(net,opt,bank,g,step)
            visits.index_add_(0,ids,torch.ones(16,dtype=torch.long))
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
            torch.cuda.synchronize();seconds+=time.perf_counter()-tick
            if step==startstep+1 or step%100==0:
                row=dict(step=step,epsilon_mse=loss,gradient_norm=norm,training_seconds=seconds);w.writerow(row);f.flush();R.emit('training',**row)
            if step%500==0:assert (visits==2*step).all();save(step,folder/'last.pt')
            if step in p['milestones']:measure(step)
            assert torch.cuda.max_memory_reserved()<10*2**30
    summaries=[]
    for weight in ['raw','ema']:
        outputs=np.concatenate([np.load(folder/f'{weight}_step8000_seed{seed}.npz')['abundance'] for seed in p['sampling_seeds']])
        vals,ids=nearest(outputs,a.cpu());summaries.append(dict(weights=weight,images=96,mean_nearest_abundance_mse=float(vals.mean()),max_nearest_abundance_mse=float(vals.max()),fraction_below_1e3=float((vals<1e-3).double().mean()),support_occupancy=torch.bincount(ids,minlength=8).tolist()))
    ref=torch.load(BASEOUT/'unet/checkpoint_step8000.pt',map_location='cpu',weights_only=True);assert torch.equal(g.get_state().cpu(),ref['generator'].cpu());del ref
    for path,h in p['sources'].items():assert R.base.sha(Path(path))==h
    R.base.write_json(folder/'complete.json',dict(execution_complete=True,updates=8000,training_seconds=seconds,parameters=32541881,
        checkpoint_sha256=R.base.sha(folder/'checkpoint_step8000.pt'),visits=visits.tolist(),training_noise_rng_equal_v151=True,
        final_summary=summaries,visual_review_pending=True,integrity_audit_pending=True,test_used=False))
    R.emit('execution_complete_review_pending',training_seconds=seconds,summary=summaries)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args();R.settings();cfg,data,p=prepare()
    if args.preflight_only:oracle_preflight(cfg,data,p);return
    assert not (R.ROOT/'diagnostics/v153_representation_20260912/run.lock').exists()
    lock=OUT/'run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:train(cfg,data,p)
    except Exception as e:R.base.write_json(OUT/'failure.json',dict(error=repr(e)));raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
