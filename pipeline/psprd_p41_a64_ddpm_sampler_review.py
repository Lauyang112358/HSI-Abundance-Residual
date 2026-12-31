from __future__ import annotations
import json,traceback
from pathlib import Path
import torch
from PIL import Image,ImageDraw
import psprd_p35_32to64_node_exchange_audit as P35
import psprd_p39_a64_haar_tangent_audit as P39
import psprd_p40_a64_haar_diffusion_train as P40
from chikusei_5e_affine_preflight import project_box_sum1
HERE=Path(__file__).resolve().parent;P=HERE/"psprd_p41_a64_ddpm_sampler_protocol_20261002.json";OUT=HERE/"psprd_p41_a64_ddpm_sampler_review_20261002"
def write(p,v):p.write_text(json.dumps(v,indent=2),encoding="utf-8")
def grad(x):return float(P40.gradient(x))
@torch.no_grad()
def sample(model,cond,betas,abar,bound,seed):
 x=torch.randn((len(cond),12,32,32),device="cuda",generator=torch.Generator(device="cuda").manual_seed(seed));gen=torch.Generator(device="cuda").manual_seed(seed+1)
 for ti in range(len(betas)-1,-1,-1):
  t=torch.full((len(x),),ti,device="cuda",dtype=torch.long);eps=model(x,t,cond.cuda());a=abar[ti].to(x.device);x0=(x-(1-a).sqrt()*eps)/a.sqrt()
  if bound is not None:x0=torch.maximum(torch.minimum(x0,bound.to(x.device)), -bound.to(x.device))
  if ti==0:x=x0;continue
  alpha=1-betas[ti].to(x.device);ap=abar[ti-1].to(x.device);mean=(x-betas[ti].to(x.device)/(1-a).sqrt()*eps)/alpha.sqrt();var=betas[ti].to(x.device)*(1-ap)/(1-a);x=mean+var.sqrt()*torch.randn(x.shape,device="cuda",generator=gen)
 return x
def main():
 p=json.loads(P.read_text());assert p["status"]=="frozen_before_sampling" and not OUT.exists();OUT.mkdir();tp=json.loads((HERE/"psprd_p40_a64_haar_diffusion_protocol_20261002.json").read_text());target=torch.load(HERE/tp["target_file"],map_location="cpu",weights_only=True,mmap=True);train=P40.coeff_bank(target["train_z4"],target,"cuda");dev=P40.coeff_bank(target["development_z4"],target,"cuda");state=torch.load(HERE/"psprd_p40_a64_haar_diffusion_train_20261002/a64_haar_diffusion.pt",map_location="cpu",weights_only=True);model=P40.Net(tp["base_channels"]).cuda().eval();model.load_state_dict(state["ema"]);mean,std=state["mean"],state["std"];normalized=((train[1]-mean)/std).abs();bound=torch.quantile(normalized.permute(1,0,2,3).reshape(12,-1),p["bound_quantile"],dim=1)[None,:,None,None];betas=torch.linspace(tp["beta_start"],tp["beta_end"],tp["timesteps"]);abar=torch.cumprod(1-betas,0);end=target["endmembers5"].float();real=dev[2][:p["n"]];realc=dev[1][:p["n"]];rows=[];ims=[]
 for arm in p["arms"]:
  z=sample(model,dev[0][:p["n"]],betas,abar,bound if "bound" in arm and "unbounded" not in arm else None,p["seed"]);coeff=z.cpu()*std+mean;raw,_=P39.synthesis(dev[0][:p["n"]],coeff,target["tangent_basis"].float());gen=project_box_sum1(raw.permute(0,2,3,1).reshape(-1,5),0.).reshape(p["n"],64,64,5).permute(0,3,1,2);m={"arm":arm,"coefficient_std_ratio":float(coeff.std()/realc.std()),"coefficient_gradient_ratio":grad(coeff)/grad(realc),"a64_gradient_ratio":grad(gen)/grad(real),"spectral_mean_l1":float((torch.einsum("kb,nkhw->nbhw",end,gen).mean((0,2,3))-torch.einsum("kb,nkhw->nbhw",end,real).mean((0,2,3))).abs().mean()),"projection_l1":float((gen-raw).abs().mean())};g=p["gates"];m["checks"]={"coefficient_std":g["coefficient_std_ratio_min"]<=m["coefficient_std_ratio"]<=g["coefficient_std_ratio_max"],"coefficient_gradient":g["coefficient_gradient_ratio_min"]<=m["coefficient_gradient_ratio"]<=g["coefficient_gradient_ratio_max"],"a64_gradient":g["a64_gradient_ratio_min"]<=m["a64_gradient_ratio"]<=g["a64_gradient_ratio_max"],"spectral":m["spectral_mean_l1"]<=g["spectral_mean_l1_max"],"projection":m["projection_l1"]<=g["projection_l1_max"]};rows.append(m);ims.append(torch.einsum("kb,nkhw->nbhw",end,gen)[:,[85,50,18]].permute(0,2,3,1).clamp(0,1).numpy())
 canvas=Image.new("RGB",(p["n"]*112,len(ims)*130),"white");draw=ImageDraw.Draw(canvas)
 for r,(arm,images) in enumerate(zip(p["arms"],ims)):
  draw.text((2,r*130+2),arm,fill="white")
  for c,im in enumerate(images):canvas.paste(Image.fromarray((im*255).astype('uint8')).resize((112,112)),(c*112,r*130+18))
 canvas.save(OUT/"samplers.png");passed=[x for x in rows if all(x["checks"].values())];write(OUT/"complete.json",{"status":"complete","decision":"use_ddpm_for_a64" if passed else "stop_current_a64_denoiser","selected":passed[0]["arm"] if passed else None,"train_normalized_q995":bound.flatten().tolist(),"rows":rows,"sealed_test_pixels_accessed":False,"claim_boundary":p["claim_boundary"]});print(json.dumps(rows,indent=2))
if __name__=="__main__":
 try:main()
 except Exception:OUT.mkdir(exist_ok=True);write(OUT/"failure.json",{"traceback":traceback.format_exc()});raise
