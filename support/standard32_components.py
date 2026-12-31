"""Shared standard epsilon diffusion components, with explicit32 pixel domain."""
import torch
import numpy as np
from diffusers import UNet2DModel,DDPMScheduler
from hud32_models import SizedAbundanceDiT

UNET=dict(sample_size=32,in_channels=9,out_channels=9,layers_per_block=2,
    block_out_channels=(88,176,176,352),
    down_block_types=('DownBlock2D','DownBlock2D','AttnDownBlock2D','DownBlock2D'),
    up_block_types=('UpBlock2D','AttnUpBlock2D','UpBlock2D','UpBlock2D'),
    norm_num_groups=8,attention_head_dim=8,dropout=0.)
SCHED=dict(num_train_timesteps=1000,beta_start=.0001,beta_end=.02,beta_schedule='linear',
    variance_type='fixed_small',prediction_type='epsilon',clip_sample=False,thresholding=False,
    timestep_spacing='linspace',steps_offset=0,rescale_betas_zero_snr=False)

def model(kind,seed=15113):
    torch.manual_seed(seed)
    if kind=='unet':
        net=UNet2DModel(**UNET)
        # Both architectures start with a zero epsilon output, as in common DDPM/DiT initialization.
        torch.nn.init.zeros_(net.conv_out.weight);torch.nn.init.zeros_(net.conv_out.bias)
    elif kind=='dit':net=SizedAbundanceDiT('medium',32)
    else:raise ValueError(kind)
    return net

def predict(net,x,t):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=net(x,t);out=out.sample if hasattr(out,'sample') else out
    return out.float()

def encode(a,mean,std):return ((a+1e-6).log()-mean)/std
def decode(z,mean,std):return (z*std+mean).softmax(1)
def scheduler(device='cuda'):
    s=DDPMScheduler(**SCHED);s.set_timesteps(250,device=device);return s

def batch_indices(step,n=1505):
    epoch,start=divmod((step-1)*16,n)
    def perm(e):return torch.randperm(n,generator=torch.Generator().manual_seed(151000+e))
    p=perm(epoch);tail=p[start:min(start+16,n)]
    return tail if len(tail)==16 else torch.cat([tail,perm(epoch+1)[:16-len(tail)]])

@torch.no_grad()
def sample(net,mean,std,seed,count=32):
    was=net.training;net.eval();rng=torch.Generator(device='cuda').manual_seed(seed);s=scheduler()
    # Stable independent sampling stream, consumed by four-sample blocks for either architecture.
    initial=torch.randn((count,9,32,32),device='cuda',generator=rng);outputs=[];latent_max=0.
    for i in range(0,count,4):
        x=initial[i:i+4]
        for t in s.timesteps:
            eps=predict(net,x,t.expand(len(x)))
            assert torch.isfinite(eps).all()
            x=s.step(eps,t,x,generator=rng).prev_sample
            assert torch.isfinite(x).all()
        latent_max=max(latent_max,float(x.abs().max()));outputs.append(decode(x,mean,std).cpu().numpy())
    net.train(was);a=np.concatenate(outputs)
    assert np.isfinite(a).all() and a.min()>=0 and np.abs(a.sum(1)-1).max()<1e-5
    return a,latent_max
