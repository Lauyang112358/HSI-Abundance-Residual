from __future__ import annotations
import copy,hashlib,json,math,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image,ImageDraw
import psprd_p35_32to64_node_exchange_audit as P35
import psprd_p39_a64_haar_tangent_audit as P39
from chikusei_5e_affine_preflight import project_box_sum1
HERE=Path(__file__).resolve().parent;P=HERE/"psprd_p40_a64_haar_diffusion_protocol_20261002.json";OUT=HERE/"psprd_p40_a64_haar_diffusion_train_20261002"
def sha(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2),encoding="utf-8")
def tembed(t,d=128):
 half=d//2;f=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/half);x=t.float()[:,None]*f[None];return torch.cat((x.sin(),x.cos()),1)
class Block(nn.Module):
 def __init__(self,ci,co,td=256):super().__init__();self.n1=nn.GroupNorm(8,ci);self.c1=nn.Conv2d(ci,co,3,padding=1);self.tp=nn.Linear(td,co);self.n2=nn.GroupNorm(8,co);self.c2=nn.Conv2d(co,co,3,padding=1);self.s=nn.Conv2d(ci,co,1) if ci!=co else nn.Identity()
 def forward(self,x,t):h=self.c1(F.silu(self.n1(x)))+self.tp(t)[:,:,None,None];h=self.c2(F.silu(self.n2(h)));return self.s(x)+h
class Net(nn.Module):
 def __init__(self,b=64):
  super().__init__();self.tm=nn.Sequential(nn.Linear(128,256),nn.SiLU(),nn.Linear(256,256));self.stem=nn.Conv2d(17,b,3,padding=1);self.r1=Block(b,b);self.d1=nn.Conv2d(b,b*2,4,2,1);self.r2=Block(b*2,b*2);self.d2=nn.Conv2d(b*2,b*4,4,2,1);self.mid=nn.ModuleList([Block(b*4,b*4),Block(b*4,b*4)]);self.u1=nn.Conv2d(b*4,b*2,3,padding=1);self.r3=Block(b*4,b*2);self.u2=nn.Conv2d(b*2,b,3,padding=1);self.r4=Block(b*2,b);self.out=nn.Conv2d(b,12,3,padding=1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,x,t,cond):
  e=self.tm(tembed(t));h1=self.r1(self.stem(torch.cat((x,cond),1)),e);h2=self.r2(self.d1(h1),e);h=self.d2(h2)
  for m in self.mid:h=m(h,e)
  h=self.u1(F.interpolate(h,size=h2.shape[-2:],mode="nearest"));h=self.r3(torch.cat((h,h2),1),e);h=self.u2(F.interpolate(h,size=h1.shape[-2:],mode="nearest"));return self.out(self.r4(torch.cat((h,h1),1),e))
def coeff_bank(source,target,device):
 a64=P35.make_banks(source,target,device)[1];ll,c,_=P39.analysis(a64,target["tangent_basis"].float());return ll,c,a64
def d4(x,code):
 y=torch.rot90(x,code%4,(-2,-1));return torch.flip(y,(-1,)) if code>=4 else y
def gradient(x):return ((x[:,:,:,1:]-x[:,:,:,:-1]).square().mean()+(x[:,:,1:,:]-x[:,:,:-1,:]).square().mean())/2
def nearest(train,query):
 ans=[]
 for q in query:
  best=1e9
  for i in range(0,len(train),32):best=min(best,float((train[i:i+32]-q).square().flatten(1).mean(1).min()))
  ans.append(best)
 return ans
@torch.no_grad()
def denoise_score(model,bank,mean,std,abar,t,seed):
 ll,c,_=bank;x0=(c-mean)/std;g=torch.Generator().manual_seed(seed);ids=torch.randperm(len(x0),generator=g)[:min(32,len(x0))];noise=torch.randn(x0[ids].shape,generator=torch.Generator().manual_seed(seed+1));tt=torch.full((len(ids),),t,dtype=torch.long,device="cuda");a=abar[t];pred=model((a.sqrt()*x0[ids]+(1-a).sqrt()*noise).cuda(),tt,ll[ids].cuda()).cpu();return float((pred-noise).abs().mean())
@torch.no_grad()
def sample(model,cond,mean,std,abar,steps,seed):
 x=torch.randn((len(cond),12,32,32),device="cuda",generator=torch.Generator(device="cuda").manual_seed(seed));seq=torch.linspace(999,0,steps).round().long().unique_consecutive()
 for j,t in enumerate(seq):
  tv=torch.full((len(x),),int(t),device="cuda",dtype=torch.long);eps=model(x,tv,cond.cuda());a=abar[t].to(x.device);x0=(x-(1-a).sqrt()*eps)/a.sqrt();an=abar[seq[j+1]].to(x.device) if j+1<len(seq) else torch.tensor(1.,device=x.device);x=an.sqrt()*x0+(1-an).sqrt()*eps
 return x.cpu()*std+mean
def render(parent,real,gen,target):
 end=target["endmembers5"].float();rows=[]
 for a in (parent,real,gen):rows.append(torch.einsum("kb,nkhw->nbhw",end,a)[:,[85,50,18]].permute(0,2,3,1).clamp(0,1).numpy())
 canvas=Image.new("RGB",(len(parent)*112,390),"white");draw=ImageDraw.Draw(canvas)
 for r,(name,ims) in enumerate(zip(("A32 parent","real A64","Haar diffusion A64"),rows)):
  draw.text((2,r*130+2),name,fill="black")
  for c,im in enumerate(ims):canvas.paste(Image.fromarray((im*255).astype(np.uint8)).resize((112,112)),(c*112,r*130+18))
 canvas.save(OUT/"first8.png")
def main():
 p=json.loads(P.read_text());assert p["status"]=="frozen_before_training" and not OUT.exists();tp=HERE/p["target_file"];assert sha(tp)==p["target_sha256"];assert json.loads((HERE/p["p39_result"]).read_text())["decision"]=="authorize_a64_haar_tangent_prior";OUT.mkdir();target=torch.load(tp,map_location="cpu",weights_only=True,mmap=True);train=coeff_bank(target["train_z4"],target,"cuda");dev=coeff_bank(target["development_z4"],target,"cuda");mean=train[1].mean((0,2,3),keepdim=True);std=train[1].std((0,2,3),keepdim=True).clamp_min(1e-5);betas=torch.linspace(p["beta_start"],p["beta_end"],p["timesteps"]);abar=torch.cumprod(1-betas,0);torch.manual_seed(p["seed"]);model=Net(p["base_channels"]).cuda();ema=copy.deepcopy(model).eval();opt=torch.optim.AdamW(model.parameters(),lr=p["learning_rate"],weight_decay=p["weight_decay"]);visits=torch.zeros(len(train[0]),dtype=torch.int32);losses=[];start=time.perf_counter();batches=math.ceil(len(train[0])/p["batch"])
 for step in range(1,p["updates"]+1):
  epoch,within=divmod(step-1,batches);order=torch.randperm(len(train[0]),generator=torch.Generator().manual_seed(p["seed"]+epoch));ids=order[within*p["batch"]:(within+1)*p["batch"]];codes=[(p["seed"]+17*step+13*int(i))%8 for i in ids];x0=torch.stack([d4((train[1][i]-mean[0])/std[0],c) for i,c in zip(ids,codes)]).cuda();cond=torch.stack([d4(train[0][i],c) for i,c in zip(ids,codes)]).cuda();g=torch.Generator(device="cuda").manual_seed(p["seed"]*100000+step);t=torch.randint(0,p["timesteps"],(len(ids),),device="cuda",generator=g);noise=torch.randn(x0.shape,device="cuda",generator=g);a=abar.cuda()[t][:,None,None,None];xt=a.sqrt()*x0+(1-a).sqrt()*noise;pred=model(xt,t,cond);loss=(pred-noise).abs().mean();mask=t<=p["low_t_max"]
  if mask.any():
   px=(xt[mask]-(1-a[mask]).sqrt()*pred[mask])/a[mask].sqrt();truth=x0[mask];loss=loss+p["low_t_x0_gradient_weight"]*((px[:,:,:,1:]-px[:,:,:,:-1]-(truth[:,:,:,1:]-truth[:,:,:,:-1])).abs().mean()+(px[:,:,1:,:]-px[:,:,:-1,:]-(truth[:,:,1:,:]-truth[:,:,:-1,:])).abs().mean())
  opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();visits[ids]+=1;losses.append(float(loss.detach()))
  with torch.no_grad():
   for a1,b1 in zip(ema.parameters(),model.parameters()):a1.mul_(p["ema"]).add_(b1,alpha=1-p["ema"])
  if step==1 or step%100==0:write(OUT/"status.json",{"step":step,"loss":losses[-1],"gradient_norm":float(gn),"elapsed_seconds":time.perf_counter()-start})
 ema.eval();den={}
 for t in (100,500,900):
  tr=denoise_score(ema,train,mean,std,abar,t,p["seed"]+t);dv=denoise_score(ema,dev,mean,std,abar,t,p["seed"]+1000+t);den[str(t)]={"train":tr,"development":dv,"ratio":dv/tr}
 coeff=sample(ema,dev[0][:p["sample_n"]],mean,std,abar,p["ddim_steps"],p["sample_seed"]);raw,_=P39.synthesis(dev[0][:p["sample_n"]],coeff,target["tangent_basis"].float());gen=project_box_sum1(raw.permute(0,2,3,1).reshape(-1,5),0.).reshape(p["sample_n"],64,64,5).permute(0,3,1,2);projection=float((gen-raw).abs().mean());real=dev[2][:p["sample_n"]];real_coeff=dev[1][:p["sample_n"]];std_ratio=float(coeff.std()/real_coeff.std());coeff_grad=float(gradient(coeff)/gradient(real_coeff));a64_grad=float(gradient(gen)/gradient(real));end=target["endmembers5"].float();spec=float((torch.einsum("kb,nkhw->nbhw",end,gen).mean((0,2,3))-torch.einsum("kb,nkhw->nbhw",end,dev[2]).mean((0,2,3))).abs().mean());gnn=nearest(train[2],gen);rnn=nearest(train[2],dev[2]);copy_ratio=min(gnn)/min(rnn);g=p["gates"];checks={"denoise_transfer":all(x["ratio"]<=g["development_over_train_denoise_max"] for x in den.values()),"coefficient_std":g["coefficient_std_ratio_min"]<=std_ratio<=g["coefficient_std_ratio_max"],"coefficient_gradient":g["coefficient_gradient_ratio_min"]<=coeff_grad<=g["coefficient_gradient_ratio_max"],"a64_gradient":g["a64_gradient_ratio_min"]<=a64_grad<=g["a64_gradient_ratio_max"],"spectral_mean":spec<=g["spectral_mean_l1_max"],"projection":projection<=g["projection_l1_max"],"no_copy":copy_ratio>=g["nearest_train_mse_over_real_development_min"],"physical_sum":float((gen.sum(1)-1).abs().max())<=g["physical_sum_max_abs_max"],"physical_nonnegative":float(gen.min())>=g["physical_min_min"]};render(dev[0][:p["sample_n"]],real,gen,target);ck=OUT/"a64_haar_diffusion.pt";torch.save({"model":model.state_dict(),"ema":ema.state_dict(),"mean":mean,"std":std,"protocol_sha256":sha(P)},ck);result={"status":"complete","decision":"visual_review_required" if all(checks.values()) else "stop_a64_haar_prior","checks":checks,"denoise":den,"metrics":{"coefficient_std_ratio":std_ratio,"coefficient_gradient_ratio":coeff_grad,"a64_gradient_ratio":a64_grad,"spectral_mean_l1":spec,"projection_l1":projection,"nearest_train_mse_generated_min":min(gnn),"nearest_train_mse_real_development_min":min(rnn),"copy_ratio":copy_ratio,"physical_sum_max_abs":float((gen.sum(1)-1).abs().max()),"physical_min":float(gen.min())},"loss_last50":float(np.mean(losses[-50:])),"visits_sum":int(visits.sum()),"parameters":sum(x.numel() for x in model.parameters()),"checkpoint_sha256":sha(ck),"protocol_sha256":sha(P),"sealed_test_pixels_accessed":False,"claim_boundary":p["claim_boundary"]};write(OUT/"complete.json",result);print(json.dumps(result,indent=2))
if __name__=="__main__":
 try:main()
 except Exception:OUT.mkdir(exist_ok=True);write(OUT/"failure.json",{"traceback":traceback.format_exc()});raise
