"""Explicitly adapted HSI LDM: own KL autoencoder, latent epsilon diffusion, n64."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

B = Path(__file__).resolve().parent
H = B.parent
S = B / 'latent-diffusion/source'
O = B / 'ldm_hsi_train_20261008'
P = B / 'ldm_hsi_protocol_20261008.json'
PRE = B / 'ldm_hsi_preflight_20261008'
sys.path[:0] = [str(B / 'ldm_runtime'), str(S)]
from ldm.modules.diffusionmodules.model import Encoder, Decoder
from ldm.modules.diffusionmodules.openaimodel import UNetModel
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution
from ldm.modules.diffusionmodules.util import make_beta_schedule
from ldm.modules.ema import LitEma

AE = dict(double_z=True, z_channels=8, resolution=128, in_channels=128,
          out_ch=128, ch=64, ch_mult=[1, 2, 4], num_res_blocks=2,
          attn_resolutions=[], dropout=0.0)
UN = dict(image_size=32, in_channels=8, out_channels=8, model_channels=64,
          attention_resolutions=[2, 4, 8], num_res_blocks=2,
          channel_mult=[1, 2, 3, 4], num_head_channels=32,
          use_checkpoint=False, use_spatial_transformer=False)
SEED = 10885001


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(root, name, obj):
    root.mkdir(exist_ok=True)
    tmp = root / (name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(root / name)


def setup(seed):
    torch.set_num_threads(2); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16)


class KLCore(torch.nn.Module):
    """Author AutoencoderKL encode/decode computation without RGB/Lightning wrappers."""
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(**AE); self.decoder = Decoder(**AE)
        self.quant_conv = torch.nn.Conv2d(16, 16, 1)
        self.post_quant_conv = torch.nn.Conv2d(8, 8, 1)

    def encode(self, x):
        return DiagonalGaussianDistribution(self.quant_conv(self.encoder(x)).float())

    def decode(self, z):
        return self.decoder(self.post_quant_conv(z))

    def forward(self, x):
        posterior = self.encode(x)
        return self.decode(posterior.sample()), posterior


def data_reader():
    coords = json.loads((H / 'chikusei_128_coordinates_20260930.json').read_text())['train_coordinates']
    assert len(coords) == 805 and all(c + 128 <= 1664 for r, c in coords)
    scene_path = json.loads((H / 'chikusei_5e_representation_protocol_20260930.json').read_text())['source_scene']
    scene = np.load(scene_path, mmap_mode='r')
    norm = np.load(H / 'chikusei_5e_representation_20260930/train_normalization.npz')
    low = norm['low']; span = np.maximum(norm['high'] - low, 1e-6)
    def patch(index):
        r, c = coords[int(index)]
        cube = np.clip((np.array(scene[r:r+128, c:c+128], dtype=np.float32) - low) / span, 0, 1)
        return torch.from_numpy((2 * cube - 1).transpose(2, 0, 1).copy())
    return patch


def betas():
    return torch.from_numpy(make_beta_schedule('linear', 1000, .0015, .0195)).float().cuda()


def ae_loss(net, x):
    with amp():
        y, posterior = net(x)
        # Disclosed HSI loss; RGB LPIPS/discriminator are not valid 128-band losses.
        loss = (y.float() - x).abs().mean() + 1e-6 * posterior.kl().mean()
    return loss


def ddpm_loss(net, x, cumulative):
    t = torch.randint(0, 1000, (len(x),), device='cuda')
    noise = torch.randn_like(x); a = cumulative[t, None, None, None]
    noisy = a.sqrt() * x + (1-a).sqrt() * noise
    # Legacy author attention always checkpoints its backward without preserving
    # autocast state. Keep this network FP32; AE autocast is independently safe.
    predicted = net(noisy, t)
    loss = (predicted.float() - noise).square().mean()
    return loss


@torch.no_grad()
def sample(net, n, seed, callback=None, steps=1000):
    assert steps == 1000
    torch.manual_seed(seed); x = torch.randn(n, 8, 32, 32, device='cuda')
    beta = betas(); alpha = 1-beta; cumulative = alpha.cumprod(0)
    previous = torch.cat([torch.ones(1, device='cuda'), cumulative[:-1]])
    posterior_variance = beta * (1-previous) / (1-cumulative)
    c1 = beta * previous.sqrt() / (1-cumulative)
    c2 = (1-previous) * alpha.sqrt() / (1-cumulative)
    for t in range(999, -1, -1):
        epsilon = net(x, torch.full((n,), t, device='cuda', dtype=torch.long))
        clean = (x - (1-cumulative[t]).sqrt() * epsilon.float()) / cumulative[t].sqrt()
        # Author LatentDiffusion uses clip_denoised=False in latent space.
        mean = c1[t] * clean + c2[t] * x
        x = mean + posterior_variance[t].clamp_min(1e-20).sqrt() * torch.randn_like(x) if t else mean
        assert torch.isfinite(x).all()
        if callback and t % 100 == 0: callback(t)
    return x


def finite_grad(net):
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def preflight():
    if PRE.exists(): raise FileExistsError('Preflight already exists; do not repeat')
    PRE.mkdir(); setup(SEED-1)
    assert torch.cuda.is_bf16_supported()
    assert torch.cuda.mem_get_info()[0] > 8*2**30, 'GPU occupied'
    reader = data_reader(); net = KLCore().cuda(); opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    times = []
    for step in range(6):
        torch.cuda.synchronize(); begin=time.time(); opt.zero_grad(set_to_none=True)
        for start in range(0, 8, 2):
            x = torch.stack([reader(i) for i in range(start, start+2)]).cuda()
            loss = ae_loss(net, x) / 4; assert torch.isfinite(loss); loss.backward()
        finite_grad(net); opt.step(); torch.cuda.synchronize(); times.append(time.time()-begin)
    ae_count = sum(p.numel() for p in net.parameters())
    with torch.no_grad(), amp():
        x = torch.stack([reader(0), reader(1)]).cuda(); post=net.encode(x)
        assert list(post.mode().shape)==[2, 8, 32, 32]
        assert list(net.decode(post.mode()).shape)==[2, 128, 128, 128]
    del net, opt, x, post; torch.cuda.empty_cache()
    dm = UNetModel(**UN).cuda(); opt = torch.optim.AdamW(dm.parameters(), lr=1e-4, weight_decay=0)
    cumulative=(1-betas()).cumprod(0); dt=[]
    for step in range(8):
        x=torch.randn(16,8,32,32,device='cuda');torch.cuda.synchronize();begin=time.time()
        opt.zero_grad(set_to_none=True); loss=ddpm_loss(dm,x,cumulative)
        assert torch.isfinite(loss); loss.backward(); finite_grad(dm); opt.step()
        torch.cuda.synchronize();dt.append(time.time()-begin)
    dm.eval();begin=time.time();discard=sample(dm,1,SEED-2)
    assert list(discard.shape)==[1,8,32,32] and torch.isfinite(discard).all()
    dm_count=sum(p.numel() for p in dm.parameters())
    write(PRE,'complete.json',dict(status='passed_discarded_weights',AE_parameters=ae_count,UNet_parameters=dm_count,
        AE_effective_batch8_seconds=float(np.median(times[2:])),DDPM_batch16_seconds=float(np.median(dt[2:])),
        full1000_single_sample_seconds=time.time()-begin,AE_max40_estimated_seconds=float(np.median(times[2:]))*4040,
        DDPM12800_estimated_seconds=float(np.median(dt[2:]))*12800,
        source_commit='a506df5756472e2ebaf9078affdde2c4f1502cd4',training_weights_retained=False,test_accessed=False))


def freeze():
    if P.exists(): raise FileExistsError('Protocol already exists')
    pre=json.loads((PRE/'complete.json').read_text()); assert pre['status']=='passed_discarded_weights'
    files=[Path(__file__), B/'latent-diffusion/source_manifest.json', H/'chikusei_128_coordinates_20260930.json',
        H/'chikusei_5e_representation_20260930/train_normalization.npz', B/'unmixdiff_adm_common_review.py',
        H/'run_unmix_aligned_evaluation_20261007.py', H/'unmix_aligned_evaluation_20261007/input_and_evaluator_binding.json',
        H/'unmix_aligned_evaluation_20261007/fixed_features_and_mean_spectra.npz']
    files += list((S/'ldm').rglob('*.py'))
    protocol=dict(status='frozen_before_formal_training',method='HSI-adapted unconditional KL-LDM, budget-limited local comparator',
        source_repository='https://github.com/CompVis/latent-diffusion',source_commit='a506df5756472e2ebaf9078affdde2c4f1502cd4',
        seed=SEED,train_patches=805,shape=[128,128,128],input_normalization='Same train-fitted per-band low/high as shared evaluator, clipped0..1 then2X-1; no per-patch minmax',
        autoencoder=dict(config=AE,latent=[8,32,32],optimizer='Adam2e-4 no weight decay',effective_batch=8,microbatch=2,
            loss='Full128-band L1 + 1e-6 mean per-image posterior KL; no RGB LPIPS or adversarial discriminator',
            max_epochs=40,training_qualification_checks=[10,20,40],mode_mean_RMSE_max=.10,sampled_mean_RMSE_max=.12,mode_RGB_edge_ratio_min=.60,
            endpoint='Earliest declared training-only qualification passing check; if none pass, stop before DDPM',augmentation='train-only D4'),
        diffusion=dict(config=UN,updates=12800,batch=16,drop_last=False,optimizer='AdamW1e-4 weight_decay0',loss='epsilon MSE',
            EMA='Author LitEma decay .9999 with initial update warmup',steps=1000,schedule='Author square-root-interpolated linear beta .0015 to .0195',
            latent_bank='One fixed posterior draw per805 train patch, seed10885004; entire-bank scalar standard deviation scaling',
            checkpoint='Final12800 EMA only',augmentation='None on fixed latent bank'),
        precision='AE BF16 autocast with FP32 weights/Adam; DDPM FP32 due to legacy author attention checkpoint backward; coefficients FP32',sampling=dict(n=64,batch=8,seed_base=10864101,
            steps=1000,latent_clip=False,decode='Own trained nonlinear128-band decoder only; raw output retained, clipped0..1 for shared evaluator'),
        evaluation='Same train805-fitted PCA16 versus dev36 from9parents, HSI-FD/KID-form/HSI-PRDC,128-band mean L1, fixed85/50/18 InceptionFID/PRDC, nearest image-mean SID and full train805 D4 copy proxy',
        deviations=['Own128-band KL-AE trained from scratch; no RGB pretrained checkpoint or RGB LPIPS/adversarial training',
            'Budget AE ch64, latent8, DDPM ch64 differs from released RGB model sizes; no original-paper convergence claim',
            'Pure PyTorch orchestration around unmodified author Encoder/Decoder/UNet/DiagonalGaussian/LitEma; no Lightning dependency',
            'Train-only full-bank scalar latent normalization rather than author first-batch scale estimate'],
        source_sha256={str(f):sha(f) for f in files},preflight=pre,no_test_access=True,no_P46_endmembers_or_abundances=True)
    P.write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')


def recovery(net, opt, visits, stage, step, extra=None):
    state=dict(model=net.state_dict(),optimizer=opt.state_dict(),visits=visits,stage=stage,step=step,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),protocol_sha256=sha(P))
    if extra:state.update(extra)
    tmp=O/(stage+'_recovery.pt.tmp');torch.save(state,tmp);tmp.replace(O/(stage+'_recovery.pt'))


@torch.no_grad()
def qualify(net, reader, epoch):
    net.eval();torch.manual_seed(SEED+3);stats=[];bank=[];pics=[[],[],[]]
    for start in range(0,805,2):
        ids=range(start,min(start+2,805));x=torch.stack([reader(i) for i in ids]).cuda()
        with amp():
            post=net.encode(x);z=post.sample();mode=net.decode(post.mode()).float();random=net.decode(z).float()
        bank.append(z.cpu())
        real=(x+1)/2;mode=(mode+1)/2;random=(random+1)/2
        assert torch.isfinite(mode).all() and torch.isfinite(random).all()
        high=lambda v:((v[:,:,1:]-v[:,:,:-1]).abs().mean()+(v[:,1:,:]-v[:,:-1,:]).abs().mean())/2
        for j,i in enumerate(ids):
            stats.append([float((mode[j]-real[j]).square().mean().sqrt()),float((random[j]-real[j]).square().mean().sqrt()),
                float(high(mode[j,[85,50,18]])/high(real[j,[85,50,18]]).clamp_min(1e-8))])
            if i<8:
                for row,v in enumerate([real[j],mode[j],random[j]]):pics[row].append(v[[85,50,18]].permute(1,2,0).cpu().numpy())
    avg=np.mean(stats,axis=0);ok=bool(avg[0]<=.10 and avg[1]<=.12 and avg[2]>=.60)
    board=Image.new('RGB',(1024,462),'white');draw=ImageDraw.Draw(board)
    for row,label in enumerate(['Real training input','KL-AE posterior mode','KL-AE posterior sample']):
        for i,rgb in enumerate(pics[row]):
            draw.text((i*128+2,row*154+3),f'{label} {i:02d}',fill='black')
            board.paste(Image.fromarray((rgb.clip(0,1)*255).astype('uint8')),(i*128,row*154+24))
    board.save(O/f'AE_epoch{epoch:02d}_reconstruction.png')
    metrics=dict(epoch=epoch,mode_mean_RMSE=float(avg[0]),sampled_mean_RMSE=float(avg[1]),mode_edge_ratio=float(avg[2]),qualified=ok,test_accessed=False)
    write(O,f'AE_epoch{epoch:02d}_check.json',metrics)
    return ok,torch.cat(bank),metrics


def train_ae():
    setup(SEED); reader=data_reader();net=KLCore().cuda();opt=torch.optim.Adam(net.parameters(),lr=2e-4)
    visits=torch.zeros(805,dtype=torch.int32);updates=0;begin=time.time()
    for epoch in range(1,41):
        net.train();order=torch.randperm(805);losses=[]
        for start in range(0,805,8):
            ids=order[start:start+8];opt.zero_grad(set_to_none=True);total=0.
            for micro in range(0,len(ids),2):
                sub=ids[micro:micro+2];xs=[]
                for i in sub:
                    x=reader(i);aug=int(torch.randint(0,8,()));x=torch.rot90(x,aug%4,(-2,-1));xs.append(x.flip(-1) if aug//4 else x)
                x=torch.stack(xs).cuda();loss=ae_loss(net,x)*len(sub)/len(ids)
                assert torch.isfinite(loss);loss.backward();total+=float(loss.detach())
            finite_grad(net);opt.step();updates+=1;visits[ids]+=1;losses.append(total)
            if updates%25==0:
                write(O,'status.json',dict(stage='KL_autoencoder_training',epoch=epoch,max_epochs=40,updates=updates,
                    loss_last25=float(np.mean(losses[-25:])),elapsed_seconds=time.time()-begin,test_accessed=False))
                recovery(net,opt,visits,'AE',updates,dict(epoch=epoch,order=order,position=start+len(ids)))
        recovery(net,opt,visits,'AE',updates,dict(epoch=epoch,order=order,position=805))
        if epoch in (10,20,40):
            ok,bank,metrics=qualify(net,reader,epoch)
            if ok:
                (O/'AE_recovery.pt').replace(O/'AE_endpoint.pt')
                scale=1/float(bank.std());torch.save(dict(latents=bank*scale,scale=scale,AE_endpoint_sha256=sha(O/'AE_endpoint.pt')),O/'train_latents.pt')
                write(O,'AE_complete.json',dict(status='train_representation_qualified',epoch=epoch,updates=updates,
                    visits_sum=int(visits.sum()),metrics=metrics,latent_scale=scale,endpoint_sha256=sha(O/'AE_endpoint.pt'),
                    latent_bank_sha256=sha(O/'train_latents.pt'),elapsed_seconds=time.time()-begin,test_accessed=False))
                del net,opt;torch.cuda.empty_cache();return True
    write(O,'complete.json',dict(status='stopped_AE_not_qualified',diffusion_run=False,sampling_run=False,test_accessed=False));return False


def train_diffusion():
    setup(SEED+1);net=UNetModel(**UN).cuda();opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=0)
    ema=LitEma(net,decay=.9999);bank=torch.load(O/'train_latents.pt',map_location='cpu',weights_only=True)['latents']
    cumulative=(1-betas()).cumprod(0);order=torch.randperm(805);pos=0;visits=torch.zeros(805,dtype=torch.int32);history=[];begin=time.time()
    for step in range(1,12801):
        if pos>=805:order=torch.randperm(805);pos=0
        ids=order[pos:pos+16];pos+=len(ids);x=bank[ids].cuda();opt.zero_grad(set_to_none=True)
        loss=ddpm_loss(net,x,cumulative);assert torch.isfinite(loss);loss.backward();finite_grad(net);opt.step();ema(net)
        visits[ids]+=1;history.append(float(loss.detach()))
        if step%100==0:write(O,'status.json',dict(stage='latent_DDPM_training',step=step,endpoint=12800,
            loss_last100=float(np.mean(history[-100:])),elapsed_seconds=time.time()-begin,test_accessed=False))
        if step%800==0:recovery(net,opt,visits,'DDPM',step,dict(EMA=ema.state_dict(),order=order,position=pos,history=history))
    (O/'DDPM_recovery.pt').replace(O/'DDPM_endpoint.pt');ema.copy_to(net);net.eval()
    write(O,'DDPM_complete.json',dict(status='complete_fixed12800',updates=12800,visits_sum=int(visits.sum()),
        endpoint_sha256=sha(O/'DDPM_endpoint.pt'),elapsed_seconds=time.time()-begin,test_accessed=False))
    del opt,ema;torch.cuda.empty_cache();return net


def review(cubes, clipping, begin):
    import unmixdiff_adm_common_review as R
    E=R.E;coords,reader,pca,scale,rh,means,real_rgb,_,error=R.real_setup()
    cache=np.load(H/'unmix_aligned_evaluation_20261007/fixed_features_and_mean_spectra.npz')
    f,_=E.descriptors(cubes);features=pca.transform(f)/scale;spec=cubes.mean((1,2))
    scores=dict(HSI_Frechet_PCA16=E.frechet(rh,features),KID_form_PCA16=E.kid(rh,features),HSI_PRDC_k5=E.prdc(rh,features),
                spectral_mean_L1=float(np.abs(spec.mean(0)-means.mean(0)).mean()))
    binding=json.loads((H/'unmix_aligned_evaluation_20261007/input_and_evaluator_binding.json').read_text())
    assert sha(binding['weights_path'])==binding['weights_sha256']
    torch.hub.set_dir(str(H/'unmix_aligned_evaluation_20261007/evaluator_cache'))
    from pytorch_fid.inception import InceptionV3
    inception_net=InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).cuda().eval()
    inc=E.inception(inception_net,cubes[...,[85,50,18]],'cuda');del inception_net;torch.cuda.empty_cache()
    scores['FID_falsecolour_Inception2048']=E.frechet(cache['real_inception'],inc)
    scores['Inception_PRDC_k5']=E.prdc(cache['real_inception'],inc)
    a=np.maximum(spec,1e-8);a=a/a.sum(1,keepdims=True);b=np.maximum(means,1e-8);b=b/b.sum(1,keepdims=True)
    sid=((a[:,None]-b[None])*np.log(a[:,None]/b[None])).sum(-1)
    scores['NN_mean_spectrum_SID']=float(sid.min(1).mean())
    copy=R.copy_audit(coords,reader,cubes)
    for batch in range(8):
        board=Image.new('RGB',(1024,308),'white');draw=ImageDraw.Draw(board)
        for i in range(8):
            idx=batch*8+i
            for row,label,rgb in [(0,'Real dev unpaired',real_rgb[idx%36]),(1,'HSI KL-LDM',cubes[idx][...,[85,50,18]])]:
                draw.text((i*128+2,row*154+3),f'{label} {idx:02d}',fill='black')
                board.paste(Image.fromarray((rgb.clip(0,1)*255).astype('uint8')),(i*128,row*154+24))
        board.save(O/f'all_samples_{batch+1}.png')
    np.savez(O/'evaluation_features.npz',hsi=features,inception=inc,mean_spectra=spec)
    write(O,'complete.json',dict(status='n64_complete_visual_pending',generated_n=64,reference_n=36,reference_parents=9,
        method_label='HSI-adapted own KL-AE latent DDPM, budget-limited local comparator',scores=scores,
        reference_PCA_replay_error=error,raw_spectral_clipping_fraction=float(np.mean(clipping)),
        full_train_D4_copy_proxy=copy,protocol_sha256=sha(P),AE_endpoint_sha256=sha(O/'AE_endpoint.pt'),
        DDPM_endpoint_sha256=sha(O/'DDPM_endpoint.pt'),sampling_and_evaluation_seconds=time.time()-begin,
        interpretation='Measured local HSI adaptation, not published RGB LDM or original-paper convergence.',test_accessed=False))


@torch.no_grad()
def generate(net):
    net.eval();ae=KLCore().cuda();state=torch.load(O/'AE_endpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    ae.load_state_dict(state['model'],strict=True);ae.eval();del state
    scale=torch.load(O/'train_latents.pt',map_location='cpu',weights_only=True)['scale'];cubes=[];clipping=[];begin=time.time()
    for batch in range(8):
        callback=lambda t:write(O,'status.json',dict(stage='n64_sampling',batch=batch,completed_n=batch*8,reverse_t=t,elapsed_seconds=time.time()-begin))
        z=sample(net,8,10864101+batch,callback)
        with amp():raw=(ae.decode(z/scale).float()+1)/2
        assert torch.isfinite(raw).all()
        torch.save(dict(raw_hsi=raw.cpu(),latent=z.cpu(),seed=10864101+batch),O/f'samples_batch{batch}.pt')
        clipping.append(float(((raw<0)|(raw>1)).float().mean()));cubes.append(raw.clamp(0,1).permute(0,2,3,1).cpu().numpy())
    write(O,'sampling_complete.json',dict(generated_n=64,steps=1000,seconds=time.time()-begin,test_accessed=False))
    del net,ae,z,raw;torch.cuda.empty_cache();review(np.concatenate(cubes),clipping,begin)


def run():
    p=json.loads(P.read_text())
    for f,h in p['source_sha256'].items():assert sha(f)==h,f
    O.mkdir(exist_ok=True)
    assert torch.cuda.mem_get_info()[0]>8*2**30,'GPU occupied; do not compete'
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    write(O,'runtime.json',dict(pid=os.getpid(),python=sys.executable,started_unix=time.time(),protocol_sha256=sha(P),test_accessed=False))
    if train_ae():generate(train_diffusion())


if __name__=='__main__':
    try:
        command=sys.argv[1]
        if command=='preflight':preflight()
        elif command=='freeze':freeze()
        elif command=='run':run()
        else:raise ValueError(command)
    except Exception:
        write(PRE if sys.argv[1]=='preflight' else O,'failure.json',dict(traceback=traceback.format_exc(),test_accessed=False))
        raise
