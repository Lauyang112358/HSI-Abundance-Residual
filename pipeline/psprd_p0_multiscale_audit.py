"""P0 read-only multiscale detail audit for PSPRD."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import torch
import torch.nn.functional as F
from chikusei_5e_affine_preflight import project_box_sum1

HERE=Path(__file__).resolve().parent
P=HERE/"psprd_p0_multiscale_protocol_20261002.json"
OUT=HERE/"psprd_p0_multiscale_audit_20261002"

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def strict_abundance(z4,target,device):
    scale=target["latent_scale"].to(device)
    basis=target["tangent_basis"].to(device)
    flat=z4.permute(0,2,3,1).reshape(-1,4).to(device)*scale
    abundance=project_box_sum1(0.2+flat@basis.T,0.0)
    return abundance.reshape(len(z4),128,128,5).permute(0,3,1,2)

def grad_energy(x):
    gx=(x[:,:,:,1:]-x[:,:,:,:-1]).square().mean()
    gy=(x[:,:,1:,:]-x[:,:,:-1,:]).square().mean()
    return (gx+gy)/2

def blank():
    return {"n":0,"fine_sq":0.,"residual_sq":0.,"fine_grad":0.,"residual_grad":0.,
            "residual_sum_max_abs":0.,"reconstruction_max_abs":0.}

def main():
    p=json.loads(P.read_text());assert p["status"]=="frozen_before_execution" and not p["sealed_test_pixels_accessed"] and not OUT.exists()
    target_path=HERE/p["target_file"];assert sha(target_path)==p["target_sha256"]
    target=torch.load(target_path,map_location="cpu",weights_only=True,mmap=True)
    device="cuda" if torch.cuda.is_available() else "cpu";rows={}
    with torch.no_grad():
        for split in p["partitions"]:
            source=target[split];assert len(source)==p["expected_counts"][split]
            agg={f"{a}_to_{b}":blank() for a,b in zip(p["levels"][:-1],p["levels"][1:])}
            for first in range(0,len(source),p["batch_size"]):
                a128=strict_abundance(source[first:first+p["batch_size"]].float(),target,device)
                levels={s:F.adaptive_avg_pool2d(a128,(s,s)) for s in p["levels"]}
                for lo,hi in zip(p["levels"][:-1],p["levels"][1:]):
                    fine=levels[hi];up=F.interpolate(levels[lo],size=(hi,hi),mode="bilinear",align_corners=False)
                    residual=fine-up;recon=up+residual;key=f"{lo}_to_{hi}";r=agg[key];n=len(fine)
                    r["n"]+=n;r["fine_sq"]+=float(fine.square().mean())*n;r["residual_sq"]+=float(residual.square().mean())*n
                    r["fine_grad"]+=float(grad_energy(fine))*n;r["residual_grad"]+=float(grad_energy(residual))*n
                    r["residual_sum_max_abs"]=max(r["residual_sum_max_abs"],float(residual.sum(1).abs().max()))
                    r["reconstruction_max_abs"]=max(r["reconstruction_max_abs"],float((recon-fine).abs().max()))
            out={}
            for key,r in agg.items():
                n=r.pop("n");fine_rms=(r.pop("fine_sq")/n)**.5;res_rms=(r.pop("residual_sq")/n)**.5
                fg=r.pop("fine_grad")/n;rg=r.pop("residual_grad")/n
                out[key]={"fine_rms":fine_rms,"residual_rms":res_rms,"residual_over_fine_rms":res_rms/fine_rms,
                          "fine_gradient_energy":fg,"residual_gradient_energy":rg,"residual_over_fine_gradient_energy":rg/fg,**r}
            rows[split]=out
    g=p["gates"];pairs=list(rows[p["partitions"][0]])
    scale_ratio={k:rows["development_z4"][k]["residual_rms"]/rows["train_z4"][k]["residual_rms"] for k in pairs}
    checks={
      "finite":all(torch.isfinite(torch.tensor(list(v.values()))).all().item() for split in rows.values() for v in split.values()),
      "exact":all(v["reconstruction_max_abs"]<=g["reconstruction_max_abs"] for split in rows.values() for v in split.values()),
      "zero_sum":all(v["residual_sum_max_abs"]<=g["residual_sum_max_abs"] for split in rows.values() for v in split.values()),
      "each_scale_nontrivial_rms":all(v["residual_rms"]>=g["residual_rms_min"] for split in rows.values() for v in split.values()),
      "each_scale_contains_boundaries":all(v["residual_over_fine_gradient_energy"]>=g["residual_gradient_ratio_min"] for split in rows.values() for v in split.values()),
      "train_development_scale_match":all(g["development_train_rms_ratio_min"]<=x<=g["development_train_rms_ratio_max"] for x in scale_ratio.values())}
    result={"status":"complete","rows":rows,"development_over_train_residual_rms":scale_ratio,"checks":checks,
            "decision":"proceed_to_psprd_p1_16_to_32" if all(checks.values()) else "stop_or_remove_failed_scale",
            "protocol_sha256":sha(P),"target_sha256":sha(target_path),"device":device,
            "sealed_test_pixels_accessed":False,"claim_boundary":p["claim_boundary"]}
    OUT.mkdir();(OUT/"complete.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
