"""Matched deterministic versus stochastic 16->32 PSPRD mechanism screen."""
from __future__ import annotations
import hashlib,json,math,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image,ImageDraw
from chikusei_5e_affine_preflight import project_box_sum1
from chikusei_train_stability import ids_for,d4
import chikusei_direct32_continuous_prior_train as D32

HERE=Path(__file__).resolve().parent;P=HERE/"psprd_p1_16to32_protocol_20261002.json";OUT=HERE/"psprd_p1_16to32_train_review_20261002"
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2),encoding="utf-8")

class ConditionalUNet(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base;self.adapter=nn.Conv2d(8,4,1);self.condition=None
    def set_condition(self,x):self.condition=x
    def forward(self,x,time):
        if self.condition is None or len(self.condition)!=len(x):raise ValueError("missing condition")
        return self.base(self.adapter(torch.cat((x,self.condition),1)),time)

def build(seed):
    torch.manual_seed(seed);author=D32.C211.C181.F.module();cfg=dict(D32.C211.C181.CONFIG,image_size=32,attn_res=[16]);base=author.UNet(**cfg);author.init_weights(base,init_type="orthogonal");net=ConditionalUNet(base);gd=author.GaussianDiffusion(net,image_size=32,channels=4,loss_type="l1",conditional=False).cuda();gd.set_loss("cuda");gd.set_new_noise_schedule(D32.C211.C181.SCHEDULE,"cuda");return gd,cfg

def abundance(z,target):
    scale=target["latent_scale"].cuda();basis=target["tangent_basis"].cuda();flat=z.permute(0,2,3,1).reshape(-1,4)*scale;a=project_box_sum1(.2+flat@basis.T,0.0);return a.reshape(len(z),z.shape[-2],z.shape[-1],5).permute(0,3,1,2)
def z_from_abundance(a,target):
    basis=target["tangent_basis"].cuda();scale=target["latent_scale"].cuda();pinv=torch.linalg.pinv(basis.T);flat=(a.permute(0,2,3,1).reshape(-1,5)-.2)@pinv/scale;return flat.reshape(len(a),a.shape[-2],a.shape[-1],4).permute(0,3,1,2)
def make_bank(source,target):
    parents=[];residuals=[];fines=[]
    with torch.no_grad():
        for first in range(0,len(source),8):
            a128=abundance(source[first:first+8].float().cuda(),target);a16=F.adaptive_avg_pool2d(a128,(16,16));a32=F.adaptive_avg_pool2d(a128,(32,32));up=F.interpolate(a16,size=(32,32),mode="bilinear",align_corners=False);pz=z_from_abundance(up,target);fz=z_from_abundance(a32,target);parents.append(pz.cpu());fines.append(fz.cpu());residuals.append((fz-pz).cpu())
    return torch.cat(parents),torch.cat(residuals),torch.cat(fines)
def grad_energy(x):return float(((x[:,:,:,1:]-x[:,:,:,:-1]).square().mean()+(x[:,:,1:,:]-x[:,:,:-1,:]).square().mean())/2)
def nearest(train,candidate):
    values=[]
    for x in candidate:
        best=float("inf")
        for first in range(0,len(train),64):best=min(best,float((train[first:first+64]-x).square().mean((1,2,3)).min()))
        values.append(best)
    return values

def train_arm(arm,p,parent,residual,mean,std):
    gd,cfg=build(p["training_seed"]);opt=torch.optim.AdamW(gd.parameters(),lr=p["learning_rate"],weight_decay=p["weight_decay"]);ema={k:v.detach().clone() for k,v in gd.state_dict().items()};visits=torch.zeros(len(parent),dtype=torch.int32);losses=[];started=time.perf_counter()
    parent=parent.cuda();residual=((residual-mean)/std).cuda()
    for step in range(1,p["updates_per_arm"]+1):
        ids=ids_for(step,len(parent),p["effective_batch"],p["data_seed"]);condition=d4(parent[ids.cuda()],ids,step,p["data_seed"]);target=d4(residual[ids.cuda()],ids,step,p["data_seed"]);gd.denoise_fn.set_condition(condition);opt.zero_grad(set_to_none=True);torch.manual_seed(p["noise_seed"]+step)
        if arm=="deterministic":pred=gd.denoise_fn(torch.zeros_like(target),torch.ones((len(target),1),device="cuda"));loss=(pred-target).abs().mean()
        else:loss=gd({"Abu":target})/target.numel()
        if not torch.isfinite(loss):
            raise FloatingPointError((arm,step,"loss"))
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(gd.parameters(),p["gradient_clip"])
        if not torch.isfinite(gn):
            raise FloatingPointError((arm,step,"gradient"))
        opt.step();visits[ids]+=1;losses.append(float(loss.detach()))
        with torch.no_grad():
            for k,v in gd.state_dict().items():
                if torch.is_floating_point(v):ema[k].mul_(p["ema"]).add_(v.detach(),alpha=1-p["ema"])
                else:ema[k].copy_(v)
        if step==1 or step%100==0:
            row={"arm":arm,"step":step,"loss":losses[-1],"gradient_norm":float(gn),"elapsed_seconds":time.perf_counter()-started};write(OUT/"status.json",row);print(json.dumps(row),flush=True)
    gd.load_state_dict(ema);return gd,ema,losses,visits,cfg

@torch.no_grad()
def sample(gd,condition,seed,steps):
    gd.denoise_fn.set_condition(condition);x=torch.randn(condition.shape,device="cuda",generator=torch.Generator(device="cuda").manual_seed(seed));torch.manual_seed(seed+1)
    for t in range(steps-1,-1,-1):x=gd.p_sample(x,t)
    return x

def decode_spectrum(z,target):
    a=abundance(z,target);e=target["endmembers5"].cuda();return torch.einsum("kb,nkhw->nbhw",e,a),a

def panel(real,det,sto,target):
    rows=[]
    for z in (real,det,sto):
        cube,_=decode_spectrum(z[:8],target);rgb=cube[:,[85,50,18]].permute(0,2,3,1).clamp(0,1).detach().cpu().numpy();rows.append(rgb)
    canvas=Image.new("RGB",(8*32,3*50),"white");draw=ImageDraw.Draw(canvas)
    for r,(name,imgs) in enumerate(zip(("real32","deterministic","stochastic"),rows)):
        draw.text((2,r*50+1),name,fill="white")
        for c,img in enumerate(imgs):canvas.paste(Image.fromarray((img*255).astype(np.uint8)).resize((32,32)),(c*32,r*50+18))
    canvas.save(OUT/"first8.png")

def main():
    p=json.loads(P.read_text());assert p["status"]=="frozen_before_training" and not OUT.exists();p0=json.loads((HERE/p["p0_result"]).read_text());assert p0["decision"]=="proceed_to_psprd_p1_16_to_32";tp=HERE/p["target_file"];assert sha(tp)==p["target_sha256"]
    target=torch.load(tp,map_location="cpu",weights_only=True,mmap=True);train_p,train_r,train_f=make_bank(target["train_z4"],target);dev_p,dev_r,dev_f=make_bank(target["development_z4"],target);mean=train_r.mean((0,2,3),keepdim=True);std=train_r.std((0,2,3),keepdim=True).clamp_min(1e-5);OUT.mkdir();write(OUT/"preflight.json",{"train":len(train_p),"development":len(dev_p),"residual_mean":mean.flatten().tolist(),"residual_std":std.flatten().tolist(),"p0_sha256":sha(HERE/p["p0_result"])})
    models={};states={};losses={};visits={};cfg=None
    for arm in p["arms"]:
        m,s,l,v,c=train_arm(arm,p,train_p,train_r,mean,std);models[arm]=m;states[arm]=s;losses[arm]=l;visits[arm]=v;cfg=c
        torch.save({"ema_model":s,"mean":mean,"std":std,"config":cfg,"protocol_sha256":sha(P)},OUT/f"{arm}_ema_step{p['updates_per_arm']}.pt")
    condition=dev_p.cuda();models["deterministic"].denoise_fn.set_condition(condition);norm_det=models["deterministic"].denoise_fn(torch.zeros_like(condition),torch.ones((len(condition),1),device="cuda"));det=condition+mean.cuda()+std.cuda()*norm_det
    batches=[]
    for first in range(0,len(condition),p["review_batch"]):batches.append(sample(models["stochastic_diffusion"],condition[first:first+p["review_batch"]],p["sample_seed"]+first,p["diffusion_steps"]))
    norm_sto=torch.cat(batches);sto=condition+mean.cuda()+std.cuda()*norm_sto;real=dev_f.cuda();train=train_f.cuda()
    repeat_cond=condition[:8].repeat_interleave(2,0);repeat=sample(models["stochastic_diffusion"],repeat_cond,p["sample_seed"]+999,p["diffusion_steps"]);conditional_diversity=float(torch.sqrt((repeat[0::2]-repeat[1::2]).square().mean((1,2,3))).mean())
    cube_real,a_real=decode_spectrum(real,target);cube_det,a_det=decode_spectrum(det,target);cube_sto,a_sto=decode_spectrum(sto,target);dev_spec=cube_real.mean((0,2,3));metrics={}
    for name,z,a,cube,norm in (("real",real,a_real,cube_real,(dev_r-mean)/std),("deterministic",det,a_det,cube_det,norm_det.cpu()),("stochastic_diffusion",sto,a_sto,cube_sto,norm_sto.cpu())):
        metrics[name]={"boundary_energy":grad_energy(a),"residual_rms_normalized":float(torch.sqrt(torch.as_tensor(norm).square().mean())),"spectral_mean_l1":float((cube.mean((0,2,3))-dev_spec).abs().mean()),"physical_sum_max_abs":float((a.sum(1)-1).abs().max()),"physical_min":float(a.min())}
    real_nn=nearest(train,real);det_nn=nearest(train,det);sto_nn=nearest(train,sto);copy_ratio=min(sto_nn)/min(real_nn);det_bg=abs(metrics["deterministic"]["boundary_energy"]-metrics["real"]["boundary_energy"]);sto_bg=abs(metrics["stochastic_diffusion"]["boundary_energy"]-metrics["real"]["boundary_energy"]);det_rg=abs(metrics["deterministic"]["residual_rms_normalized"]-1);sto_rg=abs(metrics["stochastic_diffusion"]["residual_rms_normalized"]-1);g=p["gates"]
    checks={"finite":all(np.isfinite(v).all() for v in losses.values()),"visits_matched":torch.equal(visits[p["arms"][0]],visits[p["arms"][1]]),"boundary_closer_than_deterministic":sto_bg<=det_bg,"residual_scale_closer_than_deterministic":sto_rg<=det_rg,"spectral_no_regression":metrics["stochastic_diffusion"]["spectral_mean_l1"]<=metrics["deterministic"]["spectral_mean_l1"]+g["spectral_l1_additive_tolerance"],"conditional_diversity":g["conditional_diversity_min"]<=conditional_diversity<=g["conditional_diversity_max"],"physical":metrics["stochastic_diffusion"]["physical_min"]>=-1e-6 and metrics["stochastic_diffusion"]["physical_sum_max_abs"]<=1e-5,"no_copy":copy_ratio>=g["copy_ratio_to_real_development_min"]}
    panel(real,det,sto,target);result={"status":"complete","decision":"visual_review_required" if all(checks.values()) else "stop_or_revise_psprd_p1","checks":checks,"metrics":metrics,"conditional_diversity_normalized_rms":conditional_diversity,"nearest_train_mse":{"real_min":min(real_nn),"deterministic_min":min(det_nn),"stochastic_min":min(sto_nn),"stochastic_over_real_min":copy_ratio},"loss_first50":{k:float(np.mean(v[:50])) for k,v in losses.items()},"loss_last50":{k:float(np.mean(v[-50:])) for k,v in losses.items()},"parameters":sum(x.numel() for x in models["deterministic"].parameters()),"protocol_sha256":sha(P),"sealed_test_pixels_accessed":False,"claim_boundary":p["claim_boundary"]};write(OUT/"complete.json",result);print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write(OUT/"failure.json",{"traceback":traceback.format_exc()});raise
