"""Train-only discrete layout representation preflight, no generative model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageDraw
from sklearn.cluster import MiniBatchKMeans

from chikusei_5e_affine_preflight import project_box_sum1

HERE = Path(__file__).resolve().parent
P = HERE / "chikusei_layout_codebook_protocol_20260930.json"
OUT = HERE / "chikusei_layout_codebook_preflight_20260930"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode(z, target):
    count = len(z)
    scale = target["latent_scale"].cuda()
    tangent = target["tangent_basis"].cuda()
    endmembers = target["endmembers5"].cuda()
    flat = z.cuda().permute(0,2,3,1).reshape(-1,4)*scale
    coeff = project_box_sum1(0.2+flat@tangent.T,0.1)
    return (coeff@endmembers).clamp(0,1).reshape(count,128,128,128).cpu().numpy()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p=json.loads(P.read_text(encoding="utf-8"))
    assert p["status"]=="frozen_before_preflight" and not p["sealed_test_pixels_accessed"]
    target_path=HERE/p["target_file"]
    assert digest(target_path)==p["target_sha256"]
    target=torch.load(target_path,map_location="cpu",weights_only=True,mmap=True)
    train=target["train_z4"].float()
    dev=target["development_z4"].float()
    assert train.shape==(805,4,128,128) and dev.shape==(36,4,128,128)
    grid=p["spatial_grid"]
    train_low=nnf.adaptive_avg_pool2d(train,(grid,grid))
    dev_low=nnf.adaptive_avg_pool2d(dev,(grid,grid))
    train_points=train_low.permute(0,2,3,1).reshape(-1,4).numpy()
    dev_points=dev_low.permute(0,2,3,1).reshape(-1,4).numpy()
    km=MiniBatchKMeans(n_clusters=p["codebook_size"],random_state=9305001,batch_size=4096,n_init=3,max_iter=100)
    km.fit(train_points)
    train_tokens=km.predict(train_points).reshape(805,grid,grid)
    dev_tokens=km.predict(dev_points).reshape(36,grid,grid)
    quant=torch.from_numpy(km.cluster_centers_[dev_tokens].transpose(0,3,1,2).copy()).float()
    latent_rmse=float((quant-dev_low).square().mean().sqrt())
    latent_std=float(dev_low.std())
    OUT.mkdir()
    torch.save({"centers":torch.from_numpy(km.cluster_centers_.copy()),
                "train_tokens":torch.from_numpy(train_tokens.astype(np.int64)),
                "development_tokens":torch.from_numpy(dev_tokens.astype(np.int64)),
                "grid":grid,"target_sha256":p["target_sha256"]},OUT/"codebook.pt")
    torch.set_num_threads(2)
    continuous_up=nnf.interpolate(dev_low[:8],size=(128,128),mode="bilinear",align_corners=False)
    quantized_up=nnf.interpolate(quant[:8],size=(128,128),mode="bilinear",align_corners=False)
    with torch.no_grad():
        continuous=decode(continuous_up,target)
        quantized=decode(quantized_up,target)
    decoded_rgb_rmse=float(np.sqrt(np.square(continuous[..., [85,50,18]]-quantized[..., [85,50,18]]).mean()))
    coords=json.loads((HERE/"chikusei_128_coordinates_20260930.json").read_text(encoding="utf-8"))
    source=json.loads((HERE/"chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    scene=np.load(source["source_scene"],mmap_mode="r")
    low=target["spectral_low"].numpy()
    span=np.maximum((target["spectral_high"]-target["spectral_low"]).numpy(),1e-6)
    reference=[]
    for r,c in coords["development_coordinates"][:8]:
        assert 1664<=c and c+128<=1920
        reference.append(np.clip((np.asarray(scene[r:r+128,c:c+128],dtype=np.float32)-low)/span,0,1))
    reference=np.stack(reference)
    canvas=Image.new("RGB",(8*128,3*150),"white")
    draw=ImageDraw.Draw(canvas)
    for row,(name,batch) in enumerate((("real",reference),("continuous16",continuous),("codebook16",quantized))):
        for col in range(8):
            rgb=(batch[col][...,[85,50,18]]*255).clip(0,255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb),(col*128,row*150+20))
            draw.text((col*128+2,row*150+3),f"{name} {col+1}",fill="black")
    canvas.save(OUT/"representation_first8.png")
    g=p["quantization_gate"]
    checks={"relative_latent_rmse":latent_rmse/latent_std<=g["latent_rmse_over_unquantized_dev_std_max"],
            "decoded_rgb_rmse":decoded_rgb_rmse<=g["decoded_rgb_rmse_quantized_vs_continuous_max"],
            "active_codes":len(np.unique(dev_tokens))>=g["active_codes_min"],
            "finite":bool(np.isfinite(km.cluster_centers_).all() and np.isfinite(quantized).all())}
    result={"status":"complete","decision":"quantization_numerical_pass_visual_pending" if all(checks.values()) else "stop_before_token_prior",
            "checks":checks,"latent_rmse":latent_rmse,"latent_std":latent_std,
            "relative_latent_rmse":latent_rmse/latent_std,"decoded_rgb_rmse_quantized_vs_continuous":decoded_rgb_rmse,
            "active_codes_development":len(np.unique(dev_tokens)),"codebook_sha256":digest(OUT/"codebook.pt"),
            "protocol_sha256":digest(P),"sealed_test_pixels_accessed":False,
            "interpretation":"Representation-only oracle of true development layouts; not unconditional image generation."}
    (OUT/"complete.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({key:result[key] for key in ("decision","checks","relative_latent_rmse","decoded_rgb_rmse_quantized_vs_continuous","active_codes_development")}),flush=True)


if __name__=="__main__":main()
