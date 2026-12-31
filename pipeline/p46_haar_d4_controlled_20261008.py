"""Controlled correction of Haar orientation augmentation; only P46 detail is trained."""
import copy
import hashlib
import inspect
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import psprd_p40_a64_haar_diffusion_train as T
import psprd_p39_a64_haar_tangent_audit as H39
import psprd_p41_a64_ddpm_sampler_review as H41
import psprd_p1_16to32_train_review as R1
from chikusei_5e_affine_preflight import project_box_sum1

H=Path(__file__).resolve().parent
B=H/'external_comparison_deployment_20261007'
sys.path.insert(0,str(B))
import ldm_hsi_pipeline_20261008 as L

O=H/'p46_haar_d4_controlled_20261008'
P=H/'p46_haar_d4_controlled_protocol_20261008.json'
PRE=H/'p46_haar_d4_preflight_20261008'
TP=H/'psprd_p40_a64_haar_diffusion_protocol_20261002.json'
OLD=H/'psprd_p40_a64_haar_diffusion_train_20261002/a64_haar_diffusion.pt'
ARCHIVE=H/'psprd_p119_p46_independent_n64_20261003/samples_and_latents.pt'
sha=T.sha


def write(root,name,obj):
    root.mkdir(exist_ok=True)
    tmp=root/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=True,allow_nan=False),encoding='ascii');tmp.replace(root/name)


def tensor_hash(x):
    x=x.detach().cpu().contiguous()
    return hashlib.sha256(str(tuple(x.shape)).encode()+str(x.dtype).encode()+x.numpy().tobytes()).hexdigest()


def model_hash(net):
    digest=hashlib.sha256()
    for key,value in net.state_dict().items():digest.update(key.encode());digest.update(tensor_hash(value).encode())
    return digest.hexdigest()


def setup(seed):
    torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def transform_coefficients(coeff,code):
    """Raw H,V,Q transform for rot90(counterclockwise), then horizontal flip."""
    x=T.d4(coeff,code).reshape(len(coeff),3,4,32,32)
    h,v,q=x[:,0],x[:,1],x[:,2]
    choices=[(h,v,q),(-v,h,-q),(-h,-v,q),(v,-h,-q)]
    h,v,q=choices[code%4]
    if code>=4:v,q=-v,-q
    return torch.stack([h,v,q],1).reshape_as(coeff)


def algebra(a64,basis,mean,std,label):
    ll,c,_=H39.analysis(a64,basis);rows=[]
    for code in range(8):
        ll2,c2,_=H39.analysis(T.d4(a64,code),basis)
        via_coeff=transform_coefficients(c,code)
        # Explicit denormalize-transform-renormalize route, including unequal channel scales.
        normalized=(c-mean)/std
        normalized_route=(transform_coefficients(normalized*std+mean,code)-mean)/std
        correct=(c2-mean)/std
        legacy=T.d4(normalized,code)
        rec,_=H39.synthesis(ll2,c2,basis)
        rows.append(dict(code=code,raw_coeff_max_abs=float((c2-via_coeff).abs().max()),
            normalized_route_max_abs=float((correct-normalized_route).abs().max()),
            parent_max_abs=float((ll2-T.d4(ll,code)).abs().max()),
            reconstruction_max_abs=float((rec-T.d4(a64,code)).abs().max()),
            legacy_normalized_MAE=float((legacy-correct).abs().mean())))
    assert max(x['raw_coeff_max_abs'] for x in rows)<=1e-6
    assert max(x['normalized_route_max_abs'] for x in rows)<=1e-4
    assert max(x['parent_max_abs'] for x in rows)<=2e-7
    assert max(x['reconstruction_max_abs'] for x in rows)<=2e-6
    return dict(dataset=label,rows=rows)


def batch_inputs(bank,ids,codes,arm):
    if arm=='legacy':
        x=torch.stack([T.d4((bank['coeff'][i]-bank['mean'][0])/bank['std'][0],c) for i,c in zip(ids,codes)])
        parent=torch.stack([T.d4(bank['parent'][i],c) for i,c in zip(ids,codes)])
    else:
        abundance=torch.stack([T.d4(bank['a64'][i],c) for i,c in zip(ids,codes)])
        parent,coeff,_=H39.analysis(abundance,bank['basis'])
        x=(coeff-bank['mean'])/bank['std']
    return x,parent


def training_step(model,ema,opt,bank,arm,step,p,abar,stream=None):
    batches=math.ceil(len(bank['parent'])/p['batch']);epoch,within=divmod(step-1,batches)
    order=torch.randperm(len(bank['parent']),generator=torch.Generator().manual_seed(p['seed']+epoch))
    ids=order[within*p['batch']:(within+1)*p['batch']]
    codes=[(p['seed']+17*step+13*int(i))%8 for i in ids]
    x0,cond=batch_inputs(bank,ids,codes,arm);x0=x0.cuda();cond=cond.cuda()
    generator=torch.Generator(device='cuda').manual_seed(p['seed']*100000+step)
    t=torch.randint(0,p['timesteps'],(len(ids),),device='cuda',generator=generator)
    noise=torch.randn(x0.shape,device='cuda',generator=generator)
    if stream is not None:
        stream.update(ids.numpy().tobytes());stream.update(bytes(codes))
        stream.update(t.cpu().numpy().tobytes());stream.update(noise.cpu().numpy().tobytes())
    a=abar.to('cuda')[t][:,None,None,None]
    xt=a.sqrt()*x0+(1-a).sqrt()*noise;pred=model(xt,t,cond)
    loss=(pred-noise).abs().mean();mask=t<=p['low_t_max']
    if mask.any():
        px=(xt[mask]-(1-a[mask]).sqrt()*pred[mask])/a[mask].sqrt();truth=x0[mask]
        loss=loss+p['low_t_x0_gradient_weight']*((px[:,:,:,1:]-px[:,:,:,:-1]-(truth[:,:,:,1:]-truth[:,:,:,:-1])).abs().mean()+(px[:,:,1:,:]-px[:,:,:-1,:]-(truth[:,:,1:,:]-truth[:,:,:-1,:])).abs().mean())
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True);loss.backward()
    flags=[torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None]
    assert bool(torch.stack(flags).all())
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1);assert torch.isfinite(grad)
    opt.step()
    with torch.no_grad():
        for a,b in zip(ema.parameters(),model.parameters()):a.mul_(p['ema']).add_(b,alpha=1-p['ema'])
    return ids,float(loss.detach()),float(grad)


def prepare():
    if PRE.exists():raise FileExistsError('Existing preflight; do not repeat')
    PRE.mkdir();setup(10240000);assert torch.cuda.mem_get_info()[0]>8*2**30,'GPU occupied'
    p=json.loads(TP.read_text());target_path=H/p['target_file'];assert sha(target_path)==p['target_sha256']
    target=torch.load(target_path,map_location='cpu',weights_only=True,mmap=True)
    old=torch.load(OLD,map_location='cpu',weights_only=True)
    assert sha(OLD)=='60f8d7a39cfb64ffb994dc6e18dd2b2e54b1d3d3dab0e2efd8f3926fa025f346'
    parent,coeff,a64=T.coeff_bank(target['train_z4'],target,'cuda')
    assert len(a64)==805
    mean,std=old['mean'],old['std']
    assert (mean-coeff.mean((0,2,3),keepdim=True)).abs().max()<1e-6
    assert (std-coeff.std((0,2,3),keepdim=True).clamp_min(1e-5)).abs().max()<1e-6
    bank=dict(parent=parent,coeff=coeff,a64=a64,basis=target['tangent_basis'].float(),mean=mean,std=std)
    torch.save(bank,PRE/'training_bank.pt')
    g=torch.Generator().manual_seed(10889001)
    synthetic=torch.rand(4,5,64,64,generator=g);synthetic/=synthetic.sum(1,keepdim=True)
    # Unequal artificial scales and nonzero means catch normalization-order mistakes.
    sm=torch.linspace(-.03,.04,12).reshape(1,12,1,1);ss=torch.linspace(.02,.13,12).reshape(1,12,1,1)
    checks=[algebra(synthetic,bank['basis'],sm,ss,'synthetic_nontrivial_scales'),
            algebra(a64[:16],bank['basis'],mean,std,'fixed_first16_training_only')]
    archive=torch.load(ARCHIVE,map_location='cpu',weights_only=True,mmap=True)
    assert sha(ARCHIVE)=='9cd7a1d306f5920e47fdb30afaabbeee059224ae671828fb95163e084ce93489'
    base=[]
    with torch.no_grad():
        for first in range(0,64,16):base.append(R1.abundance(archive['base_z'][first:first+16].float().cuda(),target).cpu())
    base=torch.cat(base)
    torch.save(dict(abundance=base,base_z=archive['base_z'],archive_sha256=sha(ARCHIVE),
        note='Archived base_z isFP16; decode once to sharedFP32 abundance for both arms. Original global generation is not rerun.'),PRE/'canonical_base64.pt')
    durations={};initial_hashes={}
    abar=(1-torch.linspace(p['beta_start'],p['beta_end'],p['timesteps'])).cumprod(0)
    for arm in ['legacy','corrected']:
        setup(p['seed']);model=T.Net(p['base_channels']).cuda();ema=copy.deepcopy(model).eval()
        initial_hashes[arm]=model_hash(model);opt=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
        times=[]
        for step in range(1,9):
            torch.cuda.synchronize();start=time.time();training_step(model,ema,opt,bank,arm,step,p,abar)
            torch.cuda.synchronize();times.append(time.time()-start)
        durations[arm]=float(np.median(times[2:]));del model,ema,opt;torch.cuda.empty_cache()
    assert len(set(initial_hashes.values()))==1
    write(PRE,'complete.json',dict(status='algebra_and_discarded_pair_training_passed',algebra=checks,
        train_only_bank_sha256=sha(PRE/'training_bank.pt'),canonical_base64_sha256=sha(PRE/'canonical_base64.pt'),
        initial_model_hashes=initial_hashes,stable_seconds_per_step=durations,
        estimated_two_arm_training_seconds=sum(durations.values())*3000,
        bank_shapes={k:list(v.shape) for k,v in bank.items()},old_orientation_augmentation_bug_confirmed=True,
        no_development_training=True,test_accessed=False,preflight_weights_retained=False))


def freeze():
    if P.exists():raise FileExistsError('Existing protocol')
    pre=json.loads((PRE/'complete.json').read_text());assert pre['status']=='algebra_and_discarded_pair_training_passed'
    p=json.loads(TP.read_text());q=json.loads((H/'psprd_p119_p46_independent_n64_protocol_20261003.json').read_text())
    files=[Path(__file__),TP,OLD,ARCHIVE,H/p['target_file'],PRE/'training_bank.pt',PRE/'canonical_base64.pt',
        H/'psprd_p40_a64_haar_diffusion_train.py',H/'psprd_p39_a64_haar_tangent_audit.py',H/'psprd_p41_a64_ddpm_sampler_review.py',
        H/'psprd_p35_32to64_node_exchange_audit.py',H/'psprd_p0_multiscale_audit.py',H/'psprd_p1_16to32_train_review.py',
        H/'chikusei_5e_affine_preflight.py',H/'paper_p46_independent_candidate_freeze_20261003.json',
        H/q['coarse_checkpoint'],H/q['refiner_checkpoint'],H/q['codebook'],
        B/'ldm_hsi_pipeline_20261008.py',B/'unmixdiff_adm_common_review.py',H/'run_unmix_aligned_evaluation_20261007.py',
        H/'chikusei_128_coordinates_20260930.json',H/'unmix_aligned_evaluation_20261007/input_and_evaluator_binding.json',
        H/'unmix_aligned_evaluation_20261007/fixed_features_and_mean_spectra.npz']
    protocol=dict(status='frozen_before_formal_pair_training',question='Effect of physically consistent D4 Haar augmentation in P46 detail-only training',
        arms=dict(legacy='Original normalized12channel spatialD4 without orientation/sign changes',
                  corrected='TrainingA64 -> D4 -> recompute parent32 and H/V/Q -> fixed tangent basis -> same frozen mean/std'),
        training=p,train_patches=805,seed=p['seed'],updates_each=3000,initialization='Same freshly initialized Net64; no old trained detail weights',
        fixed_statistics='Original train-only channel mean/std shared by both arms, independently verified on same805 bank',
        randomness='Identical per-epoch order, per-step IDs/D4 codes, per-step CUDA t/noise generator; full aggregate stream hashes compared',
        gradient_clip=1.0,FP32=True,EMA=.999,no_global_training=True,
        sampler=dict(n=64,batch=16,steps=1000,method='Unbounded originalP41 fullDDPM',
            seeds=[q['a64_seed_first_batch']+i for i in range(4)],same_initial_and_reverse_noise=True,gain=.5),
        canonical_base=dict(path=str(PRE/'canonical_base64.pt'),sha256=sha(PRE/'canonical_base64.pt'),
            source_archive=str(ARCHIVE),source_sha256=sha(ARCHIVE),precision='Historical base latentFP16 decoded once to sharedFP32 abundances; do not claim bit-identical original pre-archive global output'),
        evaluator='Exact shared train805 PCA16/dev36/9parents, HSI-FD/KID-form/HSI-PRDC/128meanL1/fixed85,50,18 InceptionFID/PRDC/SID/all805 D4 copy proxy',
        historical_P46='Preserve old candidate/checkpoint and all prior scores; its archived output is context, not a fresh controlled training arm',
        analysis='Descriptive controlled same-training-seed comparison. All64 paired visuals. No numerical gate or automatic promotion; no gain, checkpoint or threshold search. Single training seed does not establish seed stability.',
        paper_update='Only if adopting revised detail model, recompute all associated reported scores and then revise paper text; never substitute new checkpoint under old scores',
        preflight=pre,no_test_access=True,source_sha256={str(f):sha(f) for f in files})
    P.write_text(json.dumps(protocol,indent=2,ensure_ascii=True),encoding='ascii')


def save(root,model,ema,opt,step,visits,history,initial,stream):
    tmp=root/'recovery.pt.tmp'
    torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=step,
        visits=visits,history=history,initial_model_hash=initial,randomness_sha256=stream.hexdigest(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),protocol_sha256=sha(P)),tmp)
    tmp.replace(root/'recovery.pt')


def train_one(arm,bank,p):
    root=O/arm;root.mkdir();setup(p['seed']);model=T.Net(p['base_channels']).cuda()
    initial=model_hash(model);ema=copy.deepcopy(model).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
    visits=torch.zeros(805,dtype=torch.int32);history=[];stream=hashlib.sha256()
    abar=(1-torch.linspace(p['beta_start'],p['beta_end'],p['timesteps'])).cumprod(0);start=time.time()
    for step in range(1,3001):
        ids,loss,grad=training_step(model,ema,opt,bank,arm,step,p,abar,stream);visits[ids]+=1
        history.append(dict(step=step,loss=loss,gradient_norm=grad))
        if step%100==0:write(O,'status.json',dict(stage='detail_training',arm=arm,step=step,endpoint=3000,loss=loss,gradient_norm=grad,elapsed_seconds=time.time()-start))
        if step%500==0:save(root,model,ema,opt,step,visits,history,initial,stream)
    assert torch.isfinite(torch.tensor([x['loss'] for x in history])).all()
    torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),mean=bank['mean'],std=bank['std'],step=3000,protocol_sha256=sha(P)),root/'detail_endpoint.pt')
    write(root,'train_complete.json',dict(step=3000,initial_model_hash=initial,randomness_sha256=stream.hexdigest(),
        endpoint_sha256=sha(root/'detail_endpoint.pt'),protocol_sha256=sha(P),visits=visits.tolist(),visits_total=int(visits.sum()),
        loss_last50=float(np.mean([x['loss'] for x in history[-50:]])),finite_gradients=True,training_seconds=time.time()-start,test_accessed=False))
    del model,ema,opt;torch.cuda.empty_cache()


def review(root,cubes,begin,arm):
    code=inspect.getsource(L.review).replace("'HSI KL-LDM'",repr('P46 '+arm+' D4'))
    code=code.replace("'HSI-adapted own KL-AE latent DDPM, budget-limited local comparator'",repr('P46 detail-only3000 '+arm+' D4 controlled'))
    code=code.replace("AE_endpoint_sha256=sha(O/'AE_endpoint.pt'),",'')
    code=code.replace("DDPM_endpoint_sha256=sha(O/'DDPM_endpoint.pt')","detail_endpoint_sha256=sha(O/'detail_endpoint.pt')")
    code=code.replace("'Measured local HSI adaptation, not published RGB LDM or original-paper convergence.'",repr('Controlled same-seed P46 detail augmentation only; shared cached base64, historical FP16 latent archive; single training seed.'))
    scope=dict(L.__dict__);scope.update(O=root,P=P,write=write)
    exec(compile(code,'shared_controlled_P46_detail_review','exec'),scope);scope['review'](cubes,[0.0]*8,begin)


@torch.no_grad()
def generate(arm,base,target,p):
    root=O/arm;state=torch.load(root/'detail_endpoint.pt',map_location='cpu',weights_only=True)
    model=T.Net(p['base_channels']).cuda().eval();model.load_state_dict(state['ema'],strict=True)
    beta=torch.linspace(p['beta_start'],p['beta_end'],p['timesteps']);abar=(1-beta).cumprod(0)
    result=[];cubes=[];physical=[];begin=time.time()
    for batch in range(4):
        parent=F.adaptive_avg_pool2d(base[batch*16:batch*16+16],(32,32))
        normalized=H41.sample(model,parent,beta,abar,None,10032201+batch)
        coeff=normalized.cpu()*state['std']+state['mean']
        raw64,_=H39.synthesis(parent,coeff,target['tangent_basis'].float())
        residual=raw64-F.interpolate(parent,(64,64),mode='bilinear',align_corners=False)
        raw=base[batch*16:batch*16+16]+.5*F.interpolate(residual,(128,128),mode='bilinear',align_corners=False)
        abundance=project_box_sum1(raw.permute(0,2,3,1).reshape(-1,5),0.).reshape(16,128,128,5).permute(0,3,1,2)
        assert torch.isfinite(abundance).all()
        physical.append(dict(minimum=float(abundance.min()),sum_max_abs=float((abundance.sum(1)-1).abs().max()),projection_L1=float((abundance-raw).abs().mean())))
        assert physical[-1]['minimum']>=-1e-6 and physical[-1]['sum_max_abs']<=1e-6
        torch.save(dict(coefficients=coeff,residual64=residual,abundance=abundance,seed=10032201+batch),root/f'samples_batch{batch}.pt')
        result.append(abundance);cubes.append(torch.einsum('kb,nkhw->nhwb',target['endmembers5'].float(),abundance).clamp(0,1).numpy())
        write(O,'status.json',dict(stage='full1000_DDPM_sampling',arm=arm,completed_n=(batch+1)*16))
    write(root,'sampling_complete.json',dict(n=64,steps=1000,seeds=[10032201+i for i in range(4)],physical=physical,seconds=time.time()-begin,test_accessed=False))
    del model;torch.cuda.empty_cache();cubes=np.concatenate(cubes);review(root,cubes,begin,arm)
    return cubes,torch.cat(result)


def run():
    p=json.loads(P.read_text())
    for f,h in p['source_sha256'].items():assert sha(f)==h,f
    assert torch.cuda.mem_get_info()[0]>8*2**30,'GPU occupied'
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    write(O,'runtime.json',dict(pid=os.getpid(),started_unix=time.time(),protocol_sha256=sha(P),test_accessed=False))
    bank=torch.load(PRE/'training_bank.pt',map_location='cpu',weights_only=True,mmap=True)
    for arm in ['legacy','corrected']:train_one(arm,bank,p['training'])
    old=json.loads((O/'legacy/train_complete.json').read_text());new=json.loads((O/'corrected/train_complete.json').read_text())
    assert old['initial_model_hash']==new['initial_model_hash']
    assert old['randomness_sha256']==new['randomness_sha256'] and old['visits']==new['visits']
    write(O,'paired_training_audit.json',dict(status='matched_initialization_randomness_and_visits',initial_model_hash=old['initial_model_hash'],randomness_sha256=old['randomness_sha256'],visits_total=old['visits_total'],updates_each=3000,protocol_sha256=sha(P),test_accessed=False))
    base=torch.load(PRE/'canonical_base64.pt',map_location='cpu',weights_only=True)['abundance']
    target=torch.load(H/p['training']['target_file'],map_location='cpu',weights_only=True,mmap=True)
    old_cubes,old_a=generate('legacy',base,target,p['training'])
    new_cubes,new_a=generate('corrected',base,target,p['training'])
    base_cubes=torch.einsum('kb,nkhw->nhwb',target['endmembers5'].float(),base).clamp(0,1).numpy()
    import unmixdiff_adm_common_review as common
    _,_,_,_,_,_,refs,_,_=common.real_setup()
    for page in range(8):
        board=Image.new('RGB',(1024,616),'white');draw=ImageDraw.Draw(board)
        for row,(label,values) in enumerate([('Real unpaired',refs),('Frozen base',base_cubes[..., [85,50,18]]),('Legacy D4',old_cubes[..., [85,50,18]]),('Corrected D4',new_cubes[..., [85,50,18]])]):
            for col in range(8):
                i=page*8+col;rgb=values[i%len(values)]
                draw.text((col*128+2,row*154+3),f'{label} {i:02d}',fill='black');board.paste(Image.fromarray((rgb.clip(0,1)*255).astype('uint8')),(col*128,row*154+24))
        board.save(O/f'all_samples_{page+1}.png')
    scores={arm:json.loads((O/arm/'complete.json').read_text())['scores'] for arm in ['legacy','corrected']}
    delta=dict(HSI_Frechet=scores['corrected']['HSI_Frechet_PCA16']-scores['legacy']['HSI_Frechet_PCA16'],
        KID_form=scores['corrected']['KID_form_PCA16']-scores['legacy']['KID_form_PCA16'],
        spectral_mean_L1=scores['corrected']['spectral_mean_L1']-scores['legacy']['spectral_mean_L1'],
        FID_falsecolour=scores['corrected']['FID_falsecolour_Inception2048']-scores['legacy']['FID_falsecolour_Inception2048'])
    write(O,'complete.json',dict(status='paired_n64_complete_visual_pending',scores=scores,delta_corrected_minus_legacy=delta,
        base_sha256=sha(PRE/'canonical_base64.pt'),protocol_sha256=sha(P),training_pair_audit='paired_training_audit.json',
        conclusion='Descriptive single-training-seed effect only; all64 paired visual review required; no automatic replacement of old P46 or scores.',test_accessed=False))


if __name__=='__main__':
    try:
        command=sys.argv[1]
        if command=='prepare':prepare()
        elif command=='freeze':freeze()
        elif command=='run':run()
        else:raise ValueError(command)
    except Exception:
        write(PRE if sys.argv[1]=='prepare' else O,'failure.json',dict(traceback=traceback.format_exc(),test_accessed=False));raise
