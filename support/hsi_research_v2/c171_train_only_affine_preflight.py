"""C171 split-safe bounded-affine representation preflight; no generator training."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from current64_bounded_affine_fullpool_cpu import solve_box_sum1
D=ROOT/'diagnostics'
OUT=D/'c171_train_only_affine_preflight_20260924'
PROTOCOL=OUT/'protocol.json'
TARGET=D/'c155_split_safe_latent_targets_20260924/targets.pt'
RAW=D/'c142_spatial_benchmark_data_20260923/train_development_raw.pt'
SLACK=.10

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def project(v):
    lo=(v-(1+SLACK)).min(1).values-1e-5
    hi=(v+SLACK).max(1).values+1e-5
    for _ in range(25):
        mid=(lo+hi)*.5
        s=(v-mid[:,None]).clamp(-SLACK,1+SLACK).sum(1)
        lo=torch.where(s>1,mid,lo)
        hi=torch.where(s>1,hi,mid)
    return (v-((lo+hi)*.5)[:,None]).clamp(-SLACK,1+SLACK)

def fit(x,e,steps):
    gram=e@e.T
    cross=x@e.T
    lip=torch.linalg.eigvalsh(gram)[-1].clamp(min=1e-8)
    a=torch.full((len(x),5),.2,dtype=x.dtype,device=x.device)
    y=a.clone();t=1.
    for _ in range(steps):
        nxt=project(y-(y@gram-cross)/lip)
        next_t=(1+(1+4*t*t)**.5)/2
        y=nxt+((t-1)/next_t)*(nxt-a)
        a,t=nxt,next_t
    return a

def summarize(x,a,baseline,e):
    rec=a@e; old=baseline@e
    def one(pred):
        rmse=(pred-x).square().mean().sqrt()
        cos=(pred*x).sum(1)/(pred.norm(dim=1)*x.norm(dim=1)).clamp_min(1e-9)
        sam=torch.acos(cos.clamp(-1+1e-6,1-1e-6)).mean()
        p=x.clamp_min(1e-6);q=pred.clamp_min(1e-6)
        p=p/p.sum(1,keepdim=True);q=q/q.sum(1,keepdim=True)
        sid=((p-q)*(p.log()-q.log())).sum(1).mean()
        return {'rmse':float(rmse),'sam_rad':float(sam),'sid_clipped_positive':float(sid),
                'outside_unit_fraction':float(((pred<0)|(pred>1)).float().mean()),
                'outside_unit_mean_violation':float(((-pred).clamp_min(0)+(pred-1).clamp_min(0)).mean())}
    return {'simplex':one(old),'affine':one(rec),
            'coeff_negative_fraction':float((a<0).float().mean()),
            'coeff_sum_max_error':float((a.sum(1)-1).abs().max()),
            'coeff_min':float(a.min()),'coeff_max':float(a.max())}

def main():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['target_sha256']==sha(TARGET) and p['raw_sha256']==sha(RAW)
    assert p['c141_test_access'] is False and not (OUT/'complete.json').exists()
    torch.set_num_threads(2)
    target=torch.load(TARGET,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(RAW,map_location='cpu',weights_only=True,mmap=True)
    e=target['e5'].float().cuda(); e_np=e.T.cpu().numpy().astype(np.float64)
    # Validate the GPU projected solver against the exact CPU active-set solver.
    x=raw['train'][12].permute(1,2,0).reshape(-1,102)[:128].float()
    with threadpool_limits(limits=2): exact=solve_box_sum1(x.numpy().astype(np.float64),e_np,SLACK)
    approx=fit(x.cuda(),e,p['solver_steps']).cpu().numpy()
    exact_cost=np.square(x.numpy()-exact@e_np.T).mean()
    approx_cost=np.square(x.numpy()-approx@e_np.T).mean()
    solver_check={'exact_mse':float(exact_cost),'projected_mse':float(approx_cost),
                  'relative_cost_gap':float((approx_cost-exact_cost)/max(exact_cost,1e-12)),
                  'coefficient_max_abs_error':float(np.abs(exact-approx).max())}
    assert solver_check['relative_cost_gap']<.005 and solver_check['coefficient_max_abs_error']<.01
    results={};start=time.perf_counter()
    for split,blocks in (('train',p['train_blocks']),('development',p['development_blocks'])):
        source=raw['train' if split=='train' else 'validation']
        base=target['train_a5' if split=='train' else 'development_a5']
        rows=[];zs=[]
        for block in blocks:
            idx=12+25*block
            image=source[idx].float().cuda()
            x=image.permute(1,2,0).reshape(-1,102)
            a=fit(x,e,p['solver_steps'])
            b=base[idx].permute(1,2,0).reshape(-1,5).float().cuda()
            rows.append(summarize(x,a,b,e))
            t=target['tangent_basis'].float().cuda()
            z=(a-.2)@t
            zs.append(z.reshape(64,64,4).permute(2,0,1).cpu())
            (OUT/'status.json').write_text(json.dumps({'split':split,'blocks_done':len(rows),'blocks_total':len(blocks),
                                                        'seconds':time.perf_counter()-start}),encoding='utf-8')
        keys=('rmse','sam_rad','sid_clipped_positive','outside_unit_fraction','outside_unit_mean_violation')
        results[split]={typ:{key:float(np.mean([r[typ][key] for r in rows])) for key in keys}
                        for typ in ('simplex','affine')}
        results[split].update({k:float(np.mean([r[k] for r in rows]))
                               for k in ('coeff_negative_fraction','coeff_sum_max_error','coeff_min','coeff_max')})
        z=torch.stack(zs)
        results[split]['tangent_raw_std']=z.std(dim=(0,2,3)).tolist()
        results[split]['tangent_spatial_hf']=float((z[:,:,:,1:]-z[:,:,:,:-1]).abs().mean() +
                                                      (z[:,:,1:,:]-z[:,:,:-1,:]).abs().mean())
    dev=results['development'];gain=1-dev['affine']['rmse']/dev['simplex']['rmse']
    gates={'development_rmse_improvement_ge_10pct':bool(gain>=.10),
           'development_outside_unit_le_1pct':bool(dev['affine']['outside_unit_fraction']<=.01),
           'development_range_violation_le_1e4':bool(dev['affine']['outside_unit_mean_violation']<=1e-4)}
    result={'status':'complete','seconds':time.perf_counter()-start,'solver_check':solver_check,
            'results':results,'development_rmse_relative_improvement':gain,'gates':gates,
            'screen_pass':all(gates.values()),'protocol_sha256':sha(PROTOCOL),'c141_test_access':False,
            'interpretation':'Representation oracle only; favorable reconstruction does not prove diffusion improvement.'}
    (OUT/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','gates':gates,'development_rmse_relative_improvement':gain}),flush=True)
if __name__=='__main__': main()
