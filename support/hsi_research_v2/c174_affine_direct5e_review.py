"""C174 frozen paired n16 full-DDPM review of simplex vs bounded-affine 4D targets."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'hsi_research_v2'))
from hsi_research_v2 import c164_latent4_budget_review as R
from hsi_research_v2 import c156_matched_representation_train as TR
from hsi_research_v2 import c159_denoising_generalization_probe as DP
from hsi_research_v2 import evaluator as EV
from c151_endmember_order_screen import project_simplex
from c171_train_only_affine_preflight import project as project_box
D=ROOT/'diagnostics';OUT=D/'c174_affine_direct5e_review_20260924';PROTOCOL=OUT/'protocol.json'
SIMPLEX=D/'c155_split_safe_latent_targets_20260924/targets.pt'
AFFINE=D/'c172_train_only_affine_targets_20260924/targets.pt'
RAW=D/'c142_spatial_benchmark_data_20260923/train_development_raw.pt'
ENCODER=D/'c145_train_only_evaluator_20260923/hsi_encoder.pt'
CKPTS={'simplex24k':D/'c163_latent4_budget_continue_20260924/latent4/checkpoint_step24000.pt',
       'affine24k':D/'c173_affine_fullpool24k_20260924/latent4_affine_fullpool/checkpoint_step24000.pt'}

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def decode(z,target,kind):
    device=torch.device('cuda');z=z.to(device)
    t=target['tangent_basis'].to(device);scale=target['z4_scale'].to(device);e=target['e5'].to(device)
    raw=.2+torch.einsum('kq,nqhw->nkhw',t,z*scale[None,:,None,None])
    n,_,h,w=raw.shape; flat=raw.permute(0,2,3,1).reshape(-1,5)
    coeff=project_simplex(flat) if kind=='simplex24k' else project_box(flat)
    cube=(coeff@e).reshape(n,h,w,102).permute(0,3,1,2)
    phys={'negative_coeff_raw':float((flat<0).float().mean()),
          'negative_coeff_projected':float((coeff<0).float().mean()),
          'coefficient_projection_l1':float((coeff-flat).abs().mean()),
          'coefficient_sum_max_error':float((coeff.sum(1)-1).abs().max()),
          'coefficient_min':float(coeff.min()),'coefficient_max':float(coeff.max()),
          'preclip_outside_unit_fraction':float(((cube<0)|(cube>1)).float().mean()),
          'preclip_mean_range_violation':float(((-cube).clamp_min(0)+(cube-1).clamp_min(0)).mean())}
    return cube.clamp(0,1).cpu(),phys

def prdc(real,fake,k=3):
    def d2(x,y):return np.maximum((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T,0)
    rr=d2(real,real);ff=d2(fake,fake);rf=d2(real,fake)
    rradius=np.partition(rr,k,axis=1)[:,k];fradius=np.partition(ff,k,axis=1)[:,k]
    return {'precision':float(np.mean(np.any(rf<=rradius[:,None],axis=0))),
            'recall':float(np.mean(np.any(rf<=fradius[None,:],axis=1))),
            'density':float(np.mean(np.sum(rf<=rradius[:,None],axis=0))/k),
            'coverage':float(np.mean(np.min(rf,axis=1)<=rradius))}

def d4_proxy(fake,support):
    a=fake.cuda().flatten(1).double();base=support.cuda()
    best=torch.full((len(fake),),float('inf'),device='cuda')
    for k in range(4):
        rot=torch.rot90(base,k,dims=(-2,-1))
        for b in (rot,torch.flip(rot,dims=(-1,))):
            b=b.flatten(1).double();mse=((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T).clamp_min(0)/a.shape[1]
            best=torch.minimum(best,mse.min(1).values.float())
    return {'mean_nearest_mse':float(best.mean()),'min_nearest_mse':float(best.min()),
            'near_copy_fraction_mse_le_1e4':float((best<=1e-4).float().mean()),
            'reference':'46 C141 train block center patches, all D4 orientations; development screen'}

def main():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['simplex_target_sha256']==sha(SIMPLEX) and p['affine_target_sha256']==sha(AFFINE)
    assert p['control_checkpoint_sha256']==sha(CKPTS['simplex24k']) and p['raw_sha256']==sha(RAW)
    assert p['c141_test_access'] is False and not (OUT/'complete.json').exists()
    assert json.loads((D/'c173_affine_fullpool24k_20260924/complete.json').read_text())['status']=='complete'
    TR.setup();torch.manual_seed(p['seed'])
    base=torch.load(SIMPLEX,map_location='cpu',weights_only=True,mmap=True)
    affine=torch.load(AFFINE,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(RAW,map_location='cpu',weights_only=True,mmap=True)
    assert torch.equal(base['e5'],affine['e5']) and torch.equal(base['tangent_basis'],affine['tangent_basis'])
    ids=np.load(R.IDS,allow_pickle=False)[1,:16];real=raw['validation'][ids].float()
    support=raw['train'][12+25*torch.arange(46)].float()
    initial=torch.randn((16,4,64,64),device='cuda')
    model,_=TR.build(4)
    rows={};latents={};denoising={};visual={};structure={};physical={};copy={}
    start=time.perf_counter()
    for kind,source in (('simplex24k',base),('affine24k',affine)):
        ckpt=torch.load(CKPTS[kind],map_location='cpu',weights_only=True,mmap=True)
        assert ckpt['step']==24000 and ckpt['protocol']['channels']==4
        model.load_state_dict(ckpt['ema_model'])
        probe={}
        for split,key in (('train','train_z4'),('development','development_z4')):
            bank=source[key][12+25*torch.arange(46 if split=='train' else 15)].float()
            vals=[DP.probe(model,bank,seed) for seed in DP.SEEDS]
            probe[split]={str(t):float(np.mean([q[str(t)]['epsilon_mse'] for q in vals])) for t in DP.TIMES}
        denoising[kind]=probe
        z=R.sample(model,initial,p['seed']);cube,phys=decode(z,source,kind)
        rows[kind]=cube;latents[kind]=z;visual[kind]=R.image_stats(cube,real)
        structure[kind]=R.pooled_gap(z,source['development_z4'][ids].float())
        physical[kind]=phys;copy[kind]=d4_proxy(cube,support)
        (OUT/'status.json').write_text(json.dumps({'arm':kind,'seconds':time.perf_counter()-start}),encoding='utf-8')
        del ckpt
    R.panel(real,rows,0,OUT/'first8.png');R.panel(real,rows,8,OUT/'second8.png')
    state=torch.load(ENCODER,map_location='cpu',weights_only=False)
    encoder=EV.HSIEncoder().cuda().eval();encoder.load_state_dict(state['model'])
    rfeat=EV.descriptors(encoder,real,torch.device('cuda'))
    distributions={}
    for kind,cube in rows.items():
        ffeat=EV.descriptors(encoder,cube,torch.device('cuda'))
        kid,kid_sd=EV.kid(rfeat,ffeat,p['seed'],repeats=20,subset=16)
        distributions[kind]={'kid_n16':kid,'kid_resample_sd_n16':kid_sd,**prdc(rfeat,ffeat,3)}
    result={'status':'complete','n':16,'seconds':time.perf_counter()-start,
            'checkpoint_sha256':{k:sha(v) for k,v in CKPTS.items()},
            'visual':visual,'physical':physical,'latent_structure':structure,
            'denoising':denoising,'distribution_n16_screen':distributions,
            'd4_copy_proxy':copy,'real_development_d4_copy_proxy':d4_proxy(real,support),
            'visual_gate':'manual_review_required','protocol_sha256':sha(PROTOCOL),
            'c141_test_access':False}
    torch.save({'hsi':rows,'latent':latents},OUT/'samples.pt')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','visual':visual,'physical':physical,'distribution':distributions}),flush=True)
if __name__=='__main__':main()
