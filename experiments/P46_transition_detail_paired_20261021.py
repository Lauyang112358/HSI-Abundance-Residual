"""Finite same-network regression-vs-transition-adversarial detail pilot."""
from pathlib import Path
import argparse,copy,hashlib,importlib.util,json,math,os,time,traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1];O=ROOT/'outputs/P46_细节联合分布配对首屏_20261021';START=time.monotonic()
spec=importlib.util.spec_from_file_location('qualified_transition',ROOT/'work/P46_transition_detail_candidate_20261021.py');Q=importlib.util.module_from_spec(spec);spec.loader.exec_module(Q)
Q.R.O=O
ARMS=['regression','distribution']

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(name,v):
    p=O/name;q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(q,p)

def clone(v):
    if torch.is_tensor(v):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:clone(x) for k,x in v.items()}
    if isinstance(v,list):return [clone(x) for x in v]
    if isinstance(v,tuple):return tuple(clone(x) for x in v)
    return v

def assets(p):
    assert sha(__file__)==p['runner_sha256']
    for name,h in p['sources'].items():assert sha(name)==h,name
    qp=json.loads((Q.O/'protocol.json').read_text(encoding='utf-8'))
    assert json.loads((Q.O/'qualification_complete.json').read_text(encoding='utf-8'))['pass_signal']
    b,target,train,dev=Q.assets(qp)
    return b,target,train,qp

def models(p,device):
    torch.manual_seed(p['seed']);g=Q.Generator().to(device);d=Q.TransitionCritic().to(device)
    ck=torch.load(Q.O/'qualification_recovery.pt',map_location='cpu',weights_only=True,mmap=True);d.load_state_dict(ck['model'])
    gs={a:copy.deepcopy(g) for a in ARMS};ds={a:copy.deepcopy(d) for a in ARMS};emas={a:copy.deepcopy(g).eval() for a in ARMS}
    og={a:torch.optim.Adam(gs[a].parameters(),lr=1e-4,betas=(.5,.9)) for a in ARMS};od={a:torch.optim.Adam(ds[a].parameters(),lr=1e-4,betas=(.5,.9)) for a in ARMS}
    return gs,ds,emas,og,od

def inputs(y,parent,seed,s):
    gen=torch.Generator(device=y.device).manual_seed(seed);n=len(y)
    ti=torch.randint(0,4,(n,),device=y.device,generator=gen);eps=torch.randn(y.shape,device=y.device,generator=gen)
    x=Q.get(s['ab'][1:],ti).sqrt()*y+(1-Q.get(s['ab'][1:],ti)).sqrt()*eps
    return ti,x,torch.randn(y.shape,device=y.device,generator=gen),torch.randn(y.shape,device=y.device,generator=gen),torch.randn(n,32,device=y.device,generator=gen),torch.randn(n,32,device=y.device,generator=gen)

def update(g,d,ema,og,od,y,parent,seed,s,step,distribution,p):
    ti,x,eta_d,eta_g,z_d,z_g=inputs(y,parent,seed,s)
    for v in d.parameters():v.requires_grad_(True)
    od.zero_grad(set_to_none=True)
    real=Q.posterior(y,x,ti,eta_d,s).detach().requires_grad_(step%16==0)
    with torch.no_grad():pred=g(x,ti,parent,z_d);fake=Q.posterior(pred,x,ti,eta_d,s)
    sr=d(real,x,ti,parent);sf=d(fake,x,ti,parent);dl=F.softplus(-sr).mean()+F.softplus(sf).mean()
    if step%16==0:
        rr=torch.autograd.grad(sr.sum(),real,create_graph=True)[0];dl=dl+.05/2*16*rr.square().flatten(1).sum(1).mean()
    assert torch.isfinite(dl);dl.backward();torch.nn.utils.clip_grad_norm_(d.parameters(),1.);od.step()
    for v in d.parameters():v.requires_grad_(False)
    og.zero_grad(set_to_none=True);pred=g(x,ti,parent,z_g);l1=(pred-y).abs().mean()
    if distribution and step>p['common_warmup_updates']:
        fake=Q.posterior(pred,x,ti,eta_g,s);adv=F.softplus(-d(fake,x,ti,parent)).mean();gl=adv+.1*l1
    else:adv=torch.zeros((),device=y.device);gl=l1
    assert torch.isfinite(gl);gl.backward();gn=torch.nn.utils.clip_grad_norm_(g.parameters(),1.);assert torch.isfinite(gn);og.step()
    with torch.no_grad():
        for e,v in zip(ema.parameters(),g.parameters()):e.mul_(p['ema']).add_(v,alpha=1-p['ema'])
    return dict(G=float(gl.detach()),D=float(dl.detach()),clean_L1=float(l1.detach()),adversarial=float(adv.detach()))

def cpu(p):
    torch.set_num_threads(2);b,target,train,qp=assets(p);gs,ds,es,og,od=models(p,'cpu')
    assert all(torch.equal(a,v) for a,v in zip(gs[ARMS[0]].parameters(),gs[ARMS[1]].parameters()))
    write('cpu_contract.json',dict(status='PASS',same_G_initialization=True,same_D_initialization=True,qualified_signal_source=sha(Q.O/'qualification_complete.json'),G_parameters=sum(v.numel() for v in gs[ARMS[0]].parameters()),D_parameters=sum(v.numel() for v in ds[ARMS[0]].parameters()),new_generator_updates=0,GPU_used=False,protocol_sha256=sha(O/'protocol.json')))

@torch.no_grad()
def sample(g,parent,seed,s):
    gen=torch.Generator(device='cuda').manual_seed(seed);x=torch.randn(len(parent),12,32,32,device='cuda',generator=gen)
    for ti in range(3,-1,-1):
        t=torch.full((len(parent),),ti,device='cuda',dtype=torch.long);z=torch.randn(len(parent),32,device='cuda',generator=gen)
        pred=g(x,t,parent,z);noise=torch.randn(x.shape,device='cuda',generator=gen);x=Q.posterior(pred,x,t,noise,s)
        assert torch.isfinite(x).all()
    return x.cpu()

def preflight(p):
    torch.set_num_threads(2);b,target,train,qp=assets(p);_,parent,y=Q.batch(train,b,target,1,qp);s=Q.schedule('cuda');gs,ds,es,og,od=models(p,'cuda');times=[]
    for step in range(1,4):
        torch.cuda.synchronize();ts=time.monotonic()
        losses={a:update(gs[a],ds[a],es[a],og[a],od[a],y,parent,p['seed']+step,s,step,a=='distribution',p) for a in ARMS}
        torch.cuda.synchronize();times.append(time.monotonic()-ts)
        assert losses[ARMS[0]]==losses[ARMS[1]]
    a='distribution';g2=copy.deepcopy(gs[a]);d2=copy.deepcopy(ds[a]);e2=copy.deepcopy(es[a]);o2=torch.optim.Adam(g2.parameters(),lr=1e-4,betas=(.5,.9));q2=torch.optim.Adam(d2.parameters(),lr=1e-4,betas=(.5,.9));o2.load_state_dict(copy.deepcopy(og[a].state_dict()));q2.load_state_dict(copy.deepcopy(od[a].state_dict()))
    l1=update(gs[a],ds[a],es[a],og[a],od[a],y,parent,p['seed']+99,s,304,True,p);l2=update(g2,d2,e2,o2,q2,y,parent,p['seed']+99,s,304,True,p)
    err=max(float((v-x).abs().max()) for v,x in zip(gs[a].parameters(),g2.parameters()));assert l1==l2 and err==0
    yn=sample(es[a],parent[:2],p['sample_seed'],s);assert yn.shape==(2,12,32,32)
    est=float(np.median(times[1:])*p['updates']);assert est<1200
    write('gpu_preflight.json',dict(status='PASS',pair_step_seconds=times,training_estimate_seconds=est,identical_warmup_losses=True,restore_G_parameter_max=err,restore_losses_identical=l1==l2,exact4step_sampling=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),protocol_sha256=sha(O/'protocol.json'),preflight_G_D_updates_discarded=True))

def train(p):
    assert json.loads((O/'gpu_preflight.json').read_text())['status']=='PASS';assert not (O/'train_complete.json').exists(),'No duplicate completed training'
    torch.set_num_threads(2);b,target,bank,qp=assets(p);gs,ds,es,og,od=models(p,'cuda');s=Q.schedule('cuda');visits=torch.zeros(805,dtype=torch.int32);history=[];first=1
    ck=O/'recovery.pt'
    if ck.exists():
        v=torch.load(ck,map_location='cpu',weights_only=True,mmap=True);assert v['protocol_sha256']==sha(O/'protocol.json');first=v['step']+1;visits=v['visits'];history=v['history']
        for a in ARMS:
            gs[a].load_state_dict(v['G'][a]);ds[a].load_state_dict(v['D'][a]);es[a].load_state_dict(v['EMA'][a]);og[a].load_state_dict(v['optG'][a]);od[a].load_state_dict(v['optD'][a])
    for step in range(first,p['updates']+1):
        assert time.monotonic()-START<p['wall_cap_seconds'],'Frozen paired pilot wall limit'
        ids,parent,y=Q.batch(bank,b,target,step,qp)
        ls={a:update(gs[a],ds[a],es[a],og[a],od[a],y,parent,p['seed']*100000+step,s,step,a=='distribution',p) for a in ARMS};visits[ids]+=1
        if step==p['common_warmup_updates']:
            assert all(torch.equal(v,x) for v,x in zip(gs[ARMS[0]].parameters(),gs[ARMS[1]].parameters()))
            write('warmup_pair_identity.json',dict(step=step,G_parameters_exact=True,common_inputs_and_visits=True))
        if step==1 or step%100==0:
            history.append(dict(step=step,loss=ls));write('status.json',dict(stage='PAIRED_GENERATOR_TRAINING',step=step,total=p['updates'],loss=ls,elapsed_seconds=time.monotonic()-START))
        if step%500==0:
            v=dict(step=step,G={a:clone(gs[a].state_dict()) for a in ARMS},D={a:clone(ds[a].state_dict()) for a in ARMS},EMA={a:clone(es[a].state_dict()) for a in ARMS},optG={a:clone(og[a].state_dict()) for a in ARMS},optD={a:clone(od[a].state_dict()) for a in ARMS},visits=visits,history=history,protocol_sha256=sha(O/'protocol.json'))
            tmp=ck.with_suffix('.tmp');torch.save(v,tmp);os.replace(tmp,ck)
    for a in ARMS:torch.save(dict(EMA=clone(es[a].state_dict()),G=clone(gs[a].state_dict()),D=clone(ds[a].state_dict()),mean=b['mean'],std=b['std'],step=p['updates'],arm=a,protocol_sha256=sha(O/'protocol.json')),O/f'{a}_endpoint.pt')
    write('train_complete.json',dict(status='COMPLETE_FIXED_BUDGET_PAIRED_TRAINING',updates_each=p['updates'],generator_models=2,training_seed=p['seed'],visits_per_arm=int(visits.sum()),warmup_exact=True,wall_seconds=time.monotonic()-START,protocol_sha256=sha(O/'protocol.json'),EMA_sha256={a:sha(O/f'{a}_endpoint.pt') for a in ARMS}))

def evaluate(p):
    assert (O/'train_complete.json').exists() and not (O/'evaluation_complete.json').exists();torch.set_num_threads(2)
    b,target,bank,qp=assets(p);s=Q.schedule('cuda');cfg=json.loads((Q.H/'psprd_p46_three_chain_dev64_protocol_20261003.json').read_text(encoding='utf-8'));c=cfg['chains'][0]
    base=Q.R.abundance(Q.load(Q.H/c['base_samples'])['two_stage'],target);parent=F.adaptive_avg_pool2d(base,32)
    prior=[]
    old=ROOT/'outputs/P46_完整采样父条件错配_20261021/main'
    for first in range(0,64,16):prior.append(Q.load(old/f'batch_{first:02}.pt')['correct']['abundance'])
    arms=dict(base=base,original_Full=torch.cat(prior));coeffs={}
    for a in ARMS:
        ck=Q.load(O/f'{a}_endpoint.pt');g=Q.Generator().cuda().eval();g.load_state_dict(ck['EMA']);aa=[];cc=[]
        for bi,first in enumerate(range(0,64,16)):
            y=sample(g,parent[first:first+16].cuda(),p['sample_seed']+bi,s);coef=y*b['std']+b['mean'];ab,_,_=Q.R.reconstruct(base[first:first+16],parent[first:first+16],coef,target);aa.append(ab);cc.append(coef)
        arms[a]=torch.cat(aa);coeffs[a]=torch.cat(cc)
        assert arms[a].min()>=-1e-6 and (arms[a].sum(1)-1).abs().max()<1e-6
        torch.save(dict(abundance=arms[a],coefficients=coeffs[a],protocol_sha256=sha(O/'protocol.json'),endpoint_sha256=sha(O/f'{a}_endpoint.pt')),O/f'{a}_samples.pt');del g
    ref=dict(np.load(Q.H/'psprd_p46_three_chain_dev64_review_20261003/train_development_reference.npz'));banks={a:Q.R.score(v,target,ref) for a,v in arms.items()}
    scores=Q.R.env['score_features'](ref['train'],ref['development'],{a:v['features'] for a,v in banks.items()})
    oldgauss=json.loads((Q.H/'psprd_p46_gaussian_detail_control_20261003/main/complete.json').read_text(encoding='utf-8'))
    data=dict(status='EVALUATED_PENDING_FULL_VISUAL',scores=scores,spectral_mean_l1={a:v['spectrum_error'] for a,v in banks.items()},edge={a:v['edge'] for a,v in banks.items()},coefficient_stats={a:dict(std=float(v.std()),rms=float(v.square().mean().sqrt()),abs_max=float(v.abs().max())) for a,v in coeffs.items()},Gaussian_existing=oldgauss['scores']['gaussian'],Gaussian_spec=oldgauss['spectral_mean_l1']['gaussian'],protocol_sha256=sha(O/'protocol.json'),new_training_replicates=1,n_per_arm=64,not_independent_test=True)
    write('evaluation_complete.json',data)
    for colour in ['natural','falsecolour']:
        for half in range(2):
            sheet=Image.new('RGB',(2048,1184),'white')
            for block in range(4):
                first=half*32+block*8;page=Image.new('RGB',(1024,592),'white');draw=ImageDraw.Draw(page)
                for ri,a in enumerate(arms):
                    yy=ri*148
                    for j in range(8):
                        draw.text((j*128+2,yy+1),f'{a} {first+j}',fill='black');im=Image.fromarray((banks[a][colour][first+j]*255).clip(0,255).astype('uint8'));page.paste(im,(j*128,yy+19))
                page.save(O/f'{colour}_{first//8}.png');sheet.paste(page,((block%2)*1024,(block//2)*592))
            sheet.save(O/f'{colour}_all32_{half}.png')
    write('status.json',dict(stage='SAMPLES_METRICS_COMPLETE_PENDING_VISUAL',wall_seconds=time.monotonic()-START))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cpu','preflight','train','evaluate']);args=ap.parse_args();p=json.loads((O/'protocol.json').read_text(encoding='utf-8'))
    assert json.loads((O/'prelaunch_review.json').read_text(encoding='utf-8'))['decision']=='PASS_TO_PREFLIGHT'
    if args.mode=='cpu':cpu(p);return
    f=Q.R.acquire()
    try:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
        if args.mode=='preflight':preflight(p)
        elif args.mode=='train':train(p)
        else:evaluate(p)
    finally:
        import msvcrt
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);f.close()

if __name__=='__main__':
    try:main()
    except Exception:write('failure.json',dict(traceback=traceback.format_exc(),automatic_retry=False));raise
