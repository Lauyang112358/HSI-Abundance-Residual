from __future__ import annotations
import hashlib,json,traceback
from pathlib import Path
import torch
import torch.nn.functional as F
from psprd_p0_multiscale_audit import strict_abundance
HERE=Path(__file__).resolve().parent;P=HERE/"psprd_p39_a64_haar_tangent_protocol_20261002.json";OUT=HERE/"psprd_p39_a64_haar_tangent_audit_20261002"
def sha(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2),encoding="utf-8")
def analysis(a64,basis):
 x00=a64[:,:,0::2,0::2];x01=a64[:,:,0::2,1::2];x10=a64[:,:,1::2,0::2];x11=a64[:,:,1::2,1::2];ll=(x00+x01+x10+x11)/4;details=torch.stack(((x00+x01-x10-x11)/4,(x00-x01+x10-x11)/4,(x00-x01-x10+x11)/4),1);coeff=torch.einsum("ndkhw,kl->ndlhw",details,basis).reshape(len(a64),12,32,32);return ll,coeff,details
def synthesis(ll,coeff,basis):
 shaped=coeff.reshape(len(coeff),3,4,coeff.shape[-2],coeff.shape[-1]);d=torch.einsum("ndlhw,kl->ndkhw",shaped,basis);h,v,q=d[:,0],d[:,1],d[:,2];n,k,H,W=ll.shape;out=torch.empty(n,k,H*2,W*2);out[:,:,0::2,0::2]=ll+h+v+q;out[:,:,0::2,1::2]=ll+h-v-q;out[:,:,1::2,0::2]=ll-h+v-q;out[:,:,1::2,1::2]=ll-h-v+q;return out,d
def bank(source,target,device):
 rows=[]
 with torch.no_grad():
  for i in range(0,len(source),8):rows.append(F.adaptive_avg_pool2d(strict_abundance(source[i:i+8].float(),target,device),(64,64)).cpu())
 return torch.cat(rows)
def main():
 p=json.loads(P.read_text());assert p["status"]=="frozen_before_audit" and not OUT.exists();tp=HERE/p["target_file"];assert sha(tp)==p["target_sha256"];OUT.mkdir();t=torch.load(tp,map_location="cpu",weights_only=True,mmap=True);basis=t["tangent_basis"].float();rows={};banks={s:bank(t[s],t,"cuda" if torch.cuda.is_available() else "cpu") for s in ("train_z4","development_z4")}
 for s,a64 in banks.items():
  ll,c,d=analysis(a64,basis);rec,dr=synthesis(ll,c,basis);a32=F.avg_pool2d(a64,2);rows[s]={"count":len(a64),"coarse_max_abs":float((ll-a32).abs().max()),"tangent_reconstruction_max_abs":float((d-dr).abs().max()),"full_reconstruction_max_abs":float((a64-rec).abs().max()),"detail_channel_sum_max_abs":float(d.sum(2).abs().max()),"detail_rms":float(c.square().mean().sqrt()),"physical_sum_max_abs":float((rec.sum(1)-1).abs().max()),"physical_min":float(rec.min())}
 ratio=rows["development_z4"]["detail_rms"]/rows["train_z4"]["detail_rms"];g=p["gates"];checks={"coarse_exact":max(x["coarse_max_abs"] for x in rows.values())<=g["coarse_max_abs"],"tangent_exact":max(x["tangent_reconstruction_max_abs"] for x in rows.values())<=g["tangent_reconstruction_max_abs"],"full_exact":max(x["full_reconstruction_max_abs"] for x in rows.values())<=g["full_reconstruction_max_abs"],"zero_sum":max(x["detail_channel_sum_max_abs"] for x in rows.values())<=g["detail_channel_sum_max_abs"],"physical_sum":max(x["physical_sum_max_abs"] for x in rows.values())<=g["physical_sum_max_abs"],"physical_nonnegative":min(x["physical_min"] for x in rows.values())>=g["physical_min_min"],"transfer":g["development_train_detail_rms_ratio_min"]<=ratio<=g["development_train_detail_rms_ratio_max"]};write(OUT/"complete.json",{"status":"complete","decision":"authorize_a64_haar_tangent_prior" if all(checks.values()) else "stop_a64_haar","checks":checks,"rows":rows,"development_over_train_detail_rms":ratio,"protocol_sha256":sha(P),"sealed_test_pixels_accessed":False,"claim_boundary":p["claim_boundary"]});print(json.dumps({"checks":checks,"rows":rows},indent=2))
if __name__=="__main__":
 try:main()
 except Exception:OUT.mkdir(exist_ok=True);write(OUT/"failure.json",{"traceback":traceback.format_exc()});raise
