"""Conditional Haar posterior-distribution candidate; qualify its signal before G training."""
from pathlib import Path
import argparse,ast,copy,hashlib,importlib.util,json,math,os,time,traceback,types
import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
H=Path('assets/projects/2026-09-09/gmail-plugin-gmail-openai-curated-remote-2/hsi_stage_audit')
O=ROOT/'outputs/P46_细节联合分布候选_20261021'
START=time.monotonic()
spec=importlib.util.spec_from_file_location('existing_parent_runtime',ROOT/'work/P46_fullchain_parent_swap_20261021.py');R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R);R.O=O

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(name,value):
    p=O/name;q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(q,p)

def load(p):return torch.load(p,map_location='cpu',weights_only=True,mmap=True)

class Generator(nn.Module):
    """Original P40 backbone, predicts clean coefficients with explicit stochastic style."""
    def __init__(self):
        super().__init__();self.core=R.env['Net'](64);self.style=nn.Sequential(nn.Linear(32,128),nn.SiLU(),nn.Linear(128,256))
    def forward(self,x,step,parent,z):
        m=self.core;e=m.tm(R.env['tembed'](step*250+249))+self.style(z)
        h1=m.r1(m.stem(torch.cat((x,parent),1)),e);h2=m.r2(m.d1(h1),e);h=m.d2(h2)
        for block in m.mid:h=block(h,e)
        h=m.u1(F.interpolate(h,size=h2.shape[-2:],mode='nearest'));h=m.r3(torch.cat((h,h2),1),e)
        h=m.u2(F.interpolate(h,size=h1.shape[-2:],mode='nearest'));return m.out(m.r4(torch.cat((h,h1),1),e))

class TransitionCritic(nn.Module):
    """Sees posterior candidate, its noisy successor, actual abundance parent, and t."""
    def __init__(self):
        super().__init__();layers=[];ci=29
        for co in [32,64,128,128]:
            layers.extend([nn.Conv2d(ci,co,3,2,1),nn.GroupNorm(8,co),nn.LeakyReLU(.2)]);ci=co
        self.body=nn.Sequential(*layers);self.read=nn.Linear(512,128);self.tm=nn.Linear(128,128);self.out=nn.Linear(128,1)
    def forward(self,previous,current,step,parent):
        x=torch.cat((previous,current,parent),1);h=self.read(self.body(x).flatten(1))+self.tm(R.env['tembed'](step*250+249))
        return self.out(F.leaky_relu(h,.2)).flatten()

def schedule(device='cpu'):
    ac=torch.cumprod(1-torch.linspace(1e-4,.02,1000),0)
    ab=torch.cat([torch.ones(1),ac[torch.tensor([249,499,749,999])]]).to(device)
    b=1-ab[1:]/ab[:-1];alpha=1-b
    return dict(ab=ab,b=b,alpha=alpha,v=b*(1-ab[:-1])/(1-ab[1:]),c1=b*ab[:-1].sqrt()/(1-ab[1:]),c2=(1-ab[:-1])*alpha.sqrt()/(1-ab[1:]))

def get(x,t):return x[t][:,None,None,None]

def posterior(clean,current,t,noise,s):
    return get(s['c1'],t)*clean+get(s['c2'],t)*current+get(s['v'],t).clamp_min(0).sqrt()*noise

def scrambled(y,g,kind):
    n,c,h,w=y.shape;rows=[]
    for i in range(n):
        if kind=='global':rows.append(y[i].flatten(1)[:,torch.randperm(h*w,device=y.device,generator=g)].reshape(c,h,w))
        else:
            # 4x4 tiles of8x8: held challenge preserves local8x8 patterns and all channel histograms.
            blocks=y[i].reshape(c,4,8,4,8).permute(1,3,0,2,4).reshape(16,c,8,8)
            z=blocks[torch.randperm(16,device=y.device,generator=g)]
            rows.append(z.reshape(4,4,c,8,8).permute(2,0,3,1,4).reshape(c,h,w))
    return torch.stack(rows)

def assets(p):
    assert sha(__file__)==p['runner_sha256']
    for fn,v in p['sources'].items():assert sha(fn)==v,fn
    b=load(ROOT/'outputs/P46_父图条件训练消融_20261018/train_bank.pt')
    target=load(H/'chikusei_4d_targets_batched_20260930/targets.pt')
    # Cache reconstruction, not a repeat of any old neural diagnostic.
    train,_=R.env['synthesis'](b['parent'],b['normalized']*b['std']+b['mean'],target['tangent_basis'].float())
    dev_a=R.abundance(target['development_z4'],target);dev64=F.adaptive_avg_pool2d(dev_a,64)
    return b,target,train,dev64

def targets(a64,b,target):
    # Extract original analysis function without importing old runners.
    if 'analysis' not in R.env:R.extract('psprd_p39_a64_haar_tangent_audit.py',['analysis'],R.env)
    parent,c,_=R.env['analysis'](a64,target['tangent_basis'].float())
    return parent,(c-b['mean'])/b['std']

def batch(train,b,target,step,p):
    epoch,within=divmod(step-1,math.ceil(805/p['batch']))
    order=torch.randperm(805,generator=torch.Generator().manual_seed(p['seed']+epoch));ids=order[within*p['batch']:(within+1)*p['batch']]
    rows=[]
    for i in ids:
        code=(p['seed']+step*17+int(i)*13)%8;a=torch.rot90(train[i],code%4,(-2,-1));rows.append(torch.flip(a,(-1,)) if code>=4 else a)
    parent,y=targets(torch.stack(rows),b,target)
    return ids,parent.cuda(),y.cuda()

def example(y,parent,step,seed,s,kind='global'):
    g=torch.Generator(device=y.device).manual_seed(seed);n=len(y)
    ti=torch.randint(0,4,(n,),device=y.device,generator=g) if step is None else torch.full((n,),step,device=y.device,dtype=torch.long)
    eps=torch.randn(y.shape,device=y.device,generator=g);eta=torch.randn(y.shape,device=y.device,generator=g)
    current=get(s['ab'][1:],ti).sqrt()*y+(1-get(s['ab'][1:],ti)).sqrt()*eps
    broken=scrambled(y,g,kind)
    real=posterior(y,current,ti,eta,s);fake=posterior(broken,current,ti,eta,s)
    return ti,current,real,fake,broken

def update(d,opt,y,parent,seed,s,step):
    ti,x,real,fake,_=example(y,parent,None,seed,s)
    opt.zero_grad(set_to_none=True);real=real.detach().requires_grad_(step%16==0)
    sr=d(real,x,ti,parent);sf=d(fake,x,ti,parent);loss=F.softplus(-sr).mean()+F.softplus(sf).mean()
    if step%16==0:
        grad=torch.autograd.grad(sr.sum(),real,create_graph=True)[0];loss=loss+.05/2*16*grad.square().flatten(1).sum(1).mean()
    assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(d.parameters(),1.);opt.step()
    return float(loss.detach())

def cpu(p):
    torch.set_num_threads(2);b,target,train,dev=assets(p);par,y=targets(train[:2],b,target);s=schedule()
    for ti in range(4):
        t=torch.full((2,),ti,dtype=torch.long);current=s['ab'][ti+1].sqrt()*y;real=posterior(y,current,t,torch.zeros_like(y),s)
        assert torch.isfinite(real).all()
        if ti==0:assert (real-y).abs().max()<1e-5
    g=torch.Generator().manual_seed(p['seed']);sh=scrambled(y,g,'blocks')
    assert torch.equal(torch.sort(y.flatten(2),dim=2).values,torch.sort(sh.flatten(2),dim=2).values)
    net=Generator();d=TransitionCritic();z=torch.zeros(2,32);out=net(y,torch.tensor([0,3]),par,z);assert out.shape==y.shape
    pred=d(y,y,torch.tensor([0,3]),par);assert pred.shape==(2,)
    write('cpu_contract.json',dict(status='PASS',generator_parameters=sum(v.numel() for v in net.parameters()),critic_parameters=sum(v.numel() for v in d.parameters()),fourstage_betas=s['b'].tolist(),fourstage_alpha_bars=s['ab'].tolist(),histograms_exact_after_corruption=True,posterior_t0_clean=True,D4='abundances rotated/flipped then Haar recomputed',train_shape=list(train.shape),dev_shape=list(dev.shape),GPU_used=False,protocol_sha256=sha(O/'protocol.json')))

def preflight(p):
    torch.set_num_threads(2);b,target,train,dev=assets(p);s=schedule('cuda');_,par,y=batch(train,b,target,1,p)
    torch.manual_seed(p['seed']);d=TransitionCritic().cuda();opt=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
    ts=[]
    for step in range(1,6):
        torch.cuda.synchronize();st=time.monotonic();update(d,opt,y,par,p['seed']+step,s,step);torch.cuda.synchronize();ts.append(time.monotonic()-st)
    # Exact recovery of next update with full model+Adam state; no generator training yet.
    dd=copy.deepcopy(d);oo=torch.optim.Adam(dd.parameters(),lr=2e-4,betas=(.5,.9));oo.load_state_dict(copy.deepcopy(opt.state_dict()))
    l1=update(d,opt,y,par,p['seed']+99,s,16);l2=update(dd,oo,y,par,p['seed']+99,s,16)
    err=max(float((a-v).abs().max()) for a,v in zip(d.parameters(),dd.parameters()))
    write('restore_preflight_detail.json',dict(loss1=l1,loss2=l2,loss_difference=abs(l1-l2),parameter_max=err,deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    assert l1==l2 and err==0
    # Ensure candidate G receives actual critic gradient, not a detached reconstruction.
    gg=Generator().cuda();ti,x,real,fake,_=example(y,par,None,p['seed']+77,s)
    clean=gg(x,ti,par,torch.randn(len(y),32,device='cuda'));ff=posterior(clean,x,ti,torch.randn_like(y),s)
    loss=F.softplus(-d(ff,x,ti,par)).mean();loss.backward();gn=sum(float(v.grad.square().sum()) for v in gg.parameters() if v.grad is not None)**.5;assert gn>0 and math.isfinite(gn)
    estimate=np.median(ts[1:])*p['qualification_updates'];assert estimate<600
    write('gpu_preflight.json',dict(status='PASS',critic_step_seconds=ts,qualification_estimate_seconds=float(estimate),restore_next_loss_diff=abs(l1-l2),restore_parameter_max=err,generator_adversarial_gradient_norm=gn,peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),protocol_sha256=sha(O/'protocol.json'),generator_preflight_gradients_discarded=True))

@torch.no_grad()
def evaluate(d,dev,b,target,s,p):
    d.eval();parent,y=targets(dev,b,target);parent=parent.cuda();y=y.cuda();results=[]
    for ti in range(4):
        for kind in ['global','blocks']:
            t,x,real,fake,broken=example(y,parent,ti,p['evaluation_seed']+ti,s,kind)
            sr=d(real,x,t,parent);sf=d(fake,x,t,parent)
            auc=float(((sr[:,None]>sf[None,:]).float()+.5*(sr[:,None]==sf[None,:]).float()).mean())
            results.append(dict(timestep=ti,corruption=kind,AUC=auc,intact_higher_count=int((sr>sf).sum()),median_margin=float((sr-sf).median()),real_logits=sr.cpu().tolist(),broken_logits=sf.cpu().tolist()))
    return results

def qualify(p):
    assert json.loads((O/'gpu_preflight.json').read_text())['status']=='PASS'
    assert not (O/'qualification_complete.json').exists(),'No repeated signal qualification'
    torch.set_num_threads(2);b,target,train,dev=assets(p);s=schedule('cuda');torch.manual_seed(p['seed'])
    d=TransitionCritic().cuda();opt=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9));visits=torch.zeros(805,dtype=torch.int32);losses=[];first=1
    ck=O/'qualification_recovery.pt'
    if ck.exists():
        v=load(ck);assert v['protocol_sha256']==sha(O/'protocol.json');d.load_state_dict(v['model']);opt.load_state_dict(v['optimizer']);visits=v['visits'];losses=v['losses'];first=v['step']+1
    for step in range(first,p['qualification_updates']+1):
        assert time.monotonic()-START<900,'Signalqualification15min limit'
        ids,parent,y=batch(train,b,target,step,p);loss=update(d,opt,y,parent,p['seed']*100000+step,s,step);visits[ids]+=1;losses.append(loss)
        if step==1 or step%100==0:write('status.json',dict(stage='CRITIC_SIGNAL_QUALIFICATION_ONLY',step=step,total=p['qualification_updates'],loss=loss,elapsed_seconds=time.monotonic()-START,generator_training=False))
        if step%250==0:
            state=dict(step=step,model={k:v.detach().cpu().clone() for k,v in d.state_dict().items()},optimizer=copy.deepcopy(opt.state_dict()),visits=visits,losses=losses,protocol_sha256=sha(O/'protocol.json'))
            tmp=ck.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,ck)
    rows=evaluate(d,dev,b,target,s,p)
    g=[r for r in rows if r['corruption']=='global'];z=[r for r in rows if r['corruption']=='blocks']
    passed=all(g[i]['AUC']>=.75 for i in [0,1]) and g[2]['AUC']>=.60 and all(z[i]['intact_higher_count']>=27 and z[i]['median_margin']>0 for i in [0,1])
    write('qualification_complete.json',dict(status='SIGNAL_PASS_NOT_GENERATION_SUCCESS' if passed else 'SIGNAL_FAILED_STOP_BEFORE_GENERATOR_TRAINING',pass_signal=passed,rows=rows,visits_sum=int(visits.sum()),all805_visited=bool((visits>0).all()),updates=p['qualification_updates'],train_count=805,development_count=36,elapsed_seconds=time.monotonic()-START,generator_updates=0,human_blind_review=False,not_semantic_structure_proof=True,protocol_sha256=sha(O/'protocol.json')))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cpu','preflight','qualify']);args=ap.parse_args();p=json.loads((O/'protocol.json').read_text(encoding='utf-8'))
    assert json.loads((O/'prelaunch_review.json').read_text(encoding='utf-8'))['decision']=='PASS_TO_PREFLIGHT'
    if args.mode=='cpu':cpu(p);return
    f=R.acquire()
    try:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        if args.mode=='preflight':preflight(p)
        else:qualify(p)
    finally:
        import msvcrt
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);f.close()

if __name__=='__main__':
    try:main()
    except Exception:write('failure.json',dict(traceback=traceback.format_exc(),automatic_retry=False));raise
