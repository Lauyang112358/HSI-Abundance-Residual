"""Three-arm fixed-checkpoint causal handoff probe at t999."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageDraw

from chikusei_5e_affine_preflight import project_box_sum1

HERE=Path(__file__).resolve().parent
P=HERE/"chikusei_layout_handoff_protocol_20260930.json"
OUT=HERE/"chikusei_layout_handoff_20260930"
sys.path.insert(0,r"assets/experiments\hsi_generation_experiments_20260603")
import c64_32base_train as old


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def decode(z,target):
    count=len(z)
    scale=target["latent_scale"].cuda()
    tangent=target["tangent_basis"].cuda()
    endmembers=target["endmembers5"].cuda()
    flat=z.permute(0,2,3,1).reshape(-1,4)*scale
    coeff=project_box_sum1(0.2+flat@tangent.T,0.1)
    return (coeff@endmembers).clamp(0,1).reshape(count,128,128,128).cpu().numpy()


def low_mse(a,b,side):
    return float((nnf.adaptive_avg_pool2d(a,(side,side))-nnf.adaptive_avg_pool2d(b,(side,side))).square().mean())


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p=json.loads(P.read_text(encoding="utf-8"))
    assert p["status"]=="frozen_before_diagnostic" and not p["sealed_test_pixels_accessed"]
    ck=HERE/p["checkpoint"]
    assert digest(ck)==p["checkpoint_sha256"]
    target=torch.load(HERE/p["target_file"],map_location="cpu",weights_only=True,mmap=True)
    generated=torch.load(HERE/p["generated_coarse_file"],map_location="cpu",weights_only=True)
    real_full=target["development_z4"][p["development_indices"]].float().cuda()
    real_coarse=nnf.interpolate(nnf.adaptive_avg_pool2d(real_full,(16,16)),size=(128,128),mode="bilinear",align_corners=False)
    generated_coarse=nnf.interpolate(generated["latents16"][p["generated_indices"]].float().cuda(),size=(128,128),mode="bilinear",align_corners=False)
    assert real_full.shape==real_coarse.shape==generated_coarse.shape==(8,4,128,128)
    OUT.mkdir()
    torch.set_num_threads(2)
    author=old.F.module()
    net=author.UNet(**dict(old.CONFIG4,image_size=128))
    model=author.GaussianDiffusion(net,image_size=128,channels=4,loss_type="l1",conditional=False).cuda()
    model.set_loss("cuda")
    model.set_new_noise_schedule(old.SCHEDULE,"cuda")
    state=torch.load(ck,map_location="cpu",weights_only=False)
    assert state["step"]==12800
    model.load_state_dict(state["ema_model"])
    model.eval()
    del state
    t0=p["handoff_timestep"]
    alpha=float(model.sqrt_alphas_cumprod_prev[t0+1])
    noise=torch.randn(real_full.shape,generator=torch.Generator(device="cuda").manual_seed(p["shared_forward_noise_seed"]),device="cuda")
    conditions=dict(zip(p["arms"],[real_full,real_coarse,generated_coarse]))
    result={"status":"running","handoff_timestep":t0,"sqrt_alpha_bar":alpha,
            "protocol_sha256":digest(P),"checkpoint_sha256":p["checkpoint_sha256"],
            "input_layout_16_mse_real_coarse_vs_full":low_mse(real_full,real_coarse,16),
            "arms":{},"sealed_test_pixels_accessed":False}
    outputs={}
    started=time.perf_counter()
    with torch.no_grad():
        for name,condition in conditions.items():
            x=alpha*condition+(1-alpha*alpha)**0.5*noise
            torch.manual_seed(p["shared_reverse_noise_seed"])
            for t in range(t0,-1,-1):
                x=model.p_sample(x,t)
                if t%200==0:
                    if not torch.isfinite(x).all():
                        raise FloatingPointError(f"Nonfinite {name} at t{t}")
                    (OUT/"status.json").write_text(json.dumps({"arm":name,"t":t,"elapsed_seconds":time.perf_counter()-started}),encoding="utf-8")
            cube=decode(x,target)
            outputs[name]=cube
            result["arms"][name]={"finite":bool(np.isfinite(cube).all()),
                "outside_unit_fraction":float(np.mean((cube<0)|(cube>1))),
                "final_vs_input_8x8_latent_mse":low_mse(condition,x,8),
                "final_vs_input_16x16_latent_mse":low_mse(condition,x,16),
                "rgb_mean":cube[..., [85,50,18]].mean((0,1,2)).tolist()}
            if name!="generated_16x16_layout_upsampled":
                result["arms"][name]["final_vs_paired_real_16x16_latent_mse"]=low_mse(real_full,x,16)
    coords=json.loads((HERE/"chikusei_128_coordinates_20260930.json").read_text(encoding="utf-8"))
    source=json.loads((HERE/"chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    scene=np.load(source["source_scene"],mmap_mode="r")
    low=target["spectral_low"].numpy()
    span=np.maximum((target["spectral_high"]-target["spectral_low"]).numpy(),1e-6)
    references=[]
    for index in p["development_indices"]:
        r,c=coords["development_coordinates"][index]
        assert 1664<=c and c+128<=1920
        raw=np.asarray(scene[r:r+128,c:c+128],dtype=np.float32)
        references.append(np.clip((raw-low)/span,0,1))
    references=np.stack(references)
    rows=[("real reference",references),
          ("full-real restart",outputs["full_real_latent_positive_control"]),
          ("real16 restart",outputs["real_16x16_layout_upsampled"]),
          ("generated16 restart",outputs["generated_16x16_layout_upsampled"])]
    canvas=Image.new("RGB",(8*128,len(rows)*150),"white")
    draw=ImageDraw.Draw(canvas)
    for row,(label,batch) in enumerate(rows):
        for col in range(8):
            rgb=(batch[col][...,[85,50,18]]*255).clip(0,255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb),(col*128,row*150+20))
            draw.text((col*128+2,row*150+3),f"{label} {col+1}",fill="black")
    canvas.save(OUT/"handoff_all8.png")
    result["status"]="complete"
    result["elapsed_seconds"]=time.perf_counter()-started
    result["interpretation_limit"]=p["limits"]
    (OUT/"complete.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"status":"complete","input_layout_16_mse_real_coarse_vs_full":result["input_layout_16_mse_real_coarse_vs_full"],
                      "arms":result["arms"],"elapsed_seconds":result["elapsed_seconds"]}),flush=True)


if __name__=="__main__":main()
