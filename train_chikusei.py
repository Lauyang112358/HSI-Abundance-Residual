from pathlib import Path
import os, sys, json, time, copy, math, argparse

root=Path(__file__).resolve().parent
os.chdir(root)
sys.path[:0]=[str(root/key) for key in ('pipeline','support','support/hsi_research_v2')]
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import chikusei_global_token_prior_train as prior
from chikusei_global_token_prior_train import GlobalTokenPrior,make_batch,loss_on
from chikusei_train_stability import ids_for,d4 as scene_d4,old
from chikusei_train_continue import lr_for
from psprd_p40_a64_haar_diffusion_train import Net,coeff_bank,d4,write,P39
HERE=root/'pipeline'
P=HERE/'psprd_p40_a64_haar_diffusion_protocol_20261002.json'
OUT=root/'runs/chikusei_training'

def layout():
    p,train,dev=prior.setup()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(p["train_seed"])
    model=GlobalTokenPrior().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    visits=torch.zeros(len(train),dtype=torch.int32)
    history=[]
    started=time.perf_counter()
    for step in range(1,p["steps"]+1):
        model.train()
        ids,grid=make_batch(train,step,p["train_seed"],p["batch_size"])
        torch.manual_seed(p["train_seed"]*100000+step)
        optimizer.zero_grad(set_to_none=True)
        value=loss_on(model,grid)
        if not torch.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss step{step}")
        value.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient step{step}")
        optimizer.step()

        if step%100==0:print(step,value.item(),flush=True)
    torch.save(dict(model=model.state_dict(),step=step),OUT/'layout.pt')

def scene():
    p=json.loads((HERE/'chikusei_train_stability_protocol_20260930.json').read_text())
    bank=torch.load(HERE/p['target_file'],weights_only=True,map_location='cpu',mmap=True)['train_z4'].float()
    seed = p["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    author = old.F.module()
    config = dict(old.CONFIG4, image_size=128)
    network = author.UNet(**config)
    author.init_weights(network, init_type="orthogonal")
    diffusion = author.GaussianDiffusion(network, image_size=128, channels=4,
                                         loss_type="l1", conditional=False).cuda()
    diffusion.set_loss("cuda")
    diffusion.set_new_noise_schedule(old.SCHEDULE, "cuda")
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=1e-4)
    ema = {k: v.detach().clone() for k, v in diffusion.state_dict().items()}
    count = sum(param.numel() for param in diffusion.parameters())
    visits = torch.zeros(len(bank), dtype=torch.int32)
    bank = bank.cuda()
    losses, gradients, durations = [], [], []
    torch.cuda.reset_peak_memory_stats()
    wall_start = time.perf_counter()
    for step in range(1, 12800 + 1):
        step_start = time.perf_counter()
        indices = ids_for(step, len(bank), p["effective_batch"], seed)
        selected = scene_d4(bank[indices.cuda()], indices, step, seed)
        for group in optimizer.param_groups:
            group["lr"] = lr_for(step)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(seed * 100000 + step)
        parts = torch.chunk(selected, p["gradient_accumulation"], dim=0)
        one_loss = 0.0
        for part in parts:
            loss = diffusion({"Abu": part}) / part.numel() / len(parts)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            one_loss += float(loss.detach())
        gradient = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"Nonfinite gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            for key, value in diffusion.state_dict().items():
                if torch.is_floating_point(value):
                    ema[key].mul_(p["ema"]).add_(value.detach(), alpha=1-p["ema"])
                else:
                    ema[key].copy_(value)
        visits[indices] += 1
        losses.append(one_loss)

        if step%100==0:print(step,one_loss,flush=True)
    torch.save(dict(ema_model=ema,step=step),OUT/'scene.pt')

def detail():
 p=json.loads(P.read_text())
 tp=HERE/p["target_file"]
 target=torch.load(tp,map_location="cpu",weights_only=True,mmap=True);train=coeff_bank(target["train_z4"],target,"cuda");dev=coeff_bank(target["development_z4"],target,"cuda");mean=train[1].mean((0,2,3),keepdim=True);std=train[1].std((0,2,3),keepdim=True).clamp_min(1e-5);betas=torch.linspace(p["beta_start"],p["beta_end"],p["timesteps"]);abar=torch.cumprod(1-betas,0);torch.manual_seed(p["seed"]);model=Net(p["base_channels"]).cuda();ema=copy.deepcopy(model).eval();opt=torch.optim.AdamW(model.parameters(),lr=p["learning_rate"],weight_decay=p["weight_decay"]);visits=torch.zeros(len(train[0]),dtype=torch.int32);losses=[];start=time.perf_counter();batches=math.ceil(len(train[0])/p["batch"])
 for step in range(1,p["updates"]+1):
  epoch,within=divmod(step-1,batches);order=torch.randperm(len(train[0]),generator=torch.Generator().manual_seed(p["seed"]+epoch));ids=order[within*p["batch"]:(within+1)*p["batch"]];codes=[(p["seed"]+17*step+13*int(i))%8 for i in ids];x0=torch.stack([d4((train[1][i]-mean[0])/std[0],c) for i,c in zip(ids,codes)]).cuda();cond=torch.stack([d4(train[0][i],c) for i,c in zip(ids,codes)]).cuda();g=torch.Generator(device="cuda").manual_seed(p["seed"]*100000+step);t=torch.randint(0,p["timesteps"],(len(ids),),device="cuda",generator=g);noise=torch.randn(x0.shape,device="cuda",generator=g);a=abar.cuda()[t][:,None,None,None];xt=a.sqrt()*x0+(1-a).sqrt()*noise;pred=model(xt,t,cond);loss=(pred-noise).abs().mean();mask=t<=p["low_t_max"]
  if mask.any():
   px=(xt[mask]-(1-a[mask]).sqrt()*pred[mask])/a[mask].sqrt();truth=x0[mask];loss=loss+p["low_t_x0_gradient_weight"]*((px[:,:,:,1:]-px[:,:,:,:-1]-(truth[:,:,:,1:]-truth[:,:,:,:-1])).abs().mean()+(px[:,:,1:,:]-px[:,:,:-1,:]-(truth[:,:,1:,:]-truth[:,:,:-1,:])).abs().mean())
  opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();visits[ids]+=1;losses.append(float(loss.detach()))
  with torch.no_grad():
   for a1,b1 in zip(ema.parameters(),model.parameters()):a1.mul_(p["ema"]).add_(b1,alpha=1-p["ema"])
  if step==1 or step%100==0:write(OUT/"status.json",{"step":step,"loss":losses[-1],"gradient_norm":float(gn),"elapsed_seconds":time.perf_counter()-start})

 torch.save(dict(ema=ema.state_dict(),mean=mean,std=std),OUT/'detail.pt')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['layout','scene','detail'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/(args.stage+'.pt')).exists():raise FileExistsError(args.stage)
    globals()[args.stage]()
