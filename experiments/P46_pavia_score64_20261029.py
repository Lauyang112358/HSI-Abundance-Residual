"""Incremental CPU-only scoring of the frozen 64-sample cohorts."""
from pathlib import Path
import json,hashlib,sys,time,csv
import numpy as np
import torch
from sklearn.decomposition import PCA
from P46_pavia_metric_audit_20261029 import descriptor,independent
R=Path(__file__).resolve().parents[1];O=R/'outputs/P46_Pavia统一64扩样_20261029';S=O/'scoring64';B=R/'outputs/P46_PaviaCentre多模型对比_20261029'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def prepare():
 S.mkdir(exist_ok=True)
 if (S/'protocol.json').exists():return
 p={'n':64,'reference_n':10,'training_n':323,'frozen_cohorts':str(O/'protocol.json'),'cohort_protocol_sha256':sha(O/'protocol.json'),'reference_sha256':sha(B/'comparison_reference_features.npz'),'CPU_seconds_cap':240,'formulas':'same FD/cubic unbiased MMD/PRDCk5/mean-spectrum L1 as independent audit; PCA16 random0 train whitening','stop':'shape/hash/missing/nonfinite failures stop; never change seeds, k, features or ranks','old_Ours64':'reuse verified original completed scores, no repeated scoring','runner_sha256':sha(__file__)}
 review={'decision':'PASS_TO_PREFLIGHT','1_question':'Human authorized N64 expansion; compute all7 original metrics and compact3 display. Tests previous N8 ranking, no model improvement claim.','2_dedup':'Previous N8 table/audit done; these six N64 cohorts new, not reruns. Original Ours64 reused. Historical evaluator and completed failed neural diagnostics remain untouched.','3_difference':'N64 versus N8 with frozen same10 refs; necessary sample-count comparison, not more training.','4_code':'All original/prospective seeds in expansion protocol; read raw native102 tensors, clip01, same descriptor871/trainPCA16/whitening/dev10. Independent PSD FD/countPRDC from completed49 audit; no gradients, D4, scheduler or GPU context.','5_design':p,'6_launch':'PASS_TO_PREFLIGHT CPU integrity only; full visual conclusions pending actual inspection; scores never substitute for visual review.'}
 save(S/'protocol.json',p);save(S/'prelaunch_review.json',review);(S/'six_item_review.txt').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf8')
def main():
 prepare();torch.set_num_threads(2);start=time.monotonic();p=read(S/'protocol.json');assert p['runner_sha256']==sha(Path(__file__))
 assert p['cohort_protocol_sha256']==sha(O/'protocol.json');assert p['reference_sha256']==sha(B/'comparison_reference_features.npz')
 refs=dict(np.load(B/'comparison_reference_features.npz'));assert refs['train'].shape==(323,871) and refs['development'].shape==(10,871)
 pca=PCA(n_components=16,svd_solver='randomized',random_state=0).fit(refs['train']);scale=np.sqrt(np.maximum(pca.explained_variance_,1e-6));reference=pca.transform(refs['development'])/scale
 if not (S/'cpu_preflight.json').exists():save(S/'cpu_preflight.json',{'status':'PASS_CPU_ONLY','shapes':{'train':[323,871],'development':[10,871]},'no_GPU':not torch.cuda.is_initialized()})
 for name,m in read(O/'protocol.json')['methods'].items():
  result=S/(name+'.json')
  if result.exists():continue
  if not (O/name/'complete.json').exists():continue
  complete=read(O/name/'complete.json');assert complete['status']=='64_COMPLETE_PENDING_FULL_VISUAL_AND_SCORES'
  entries=m['old']+[{'id':x['id'],'seed':x['seed'],'path':str(O/name/f"sample_{x['id']:02}.pt"),'sha256':complete['source_sample_sha256'][str(O/name/f"sample_{x['id']:02}.pt")]} for x in m['new']]
  assert len(entries)==64 and [x['id'] for x in entries]==list(range(64))
  feats=[];means=[];hashes=[];outside=[];files=[]
  for item in entries:
   f=Path(item['path']);assert sha(f)==item['sha256'],str(f);d=load(f);raw=d['raw_hsi'];assert d['seed']==item['seed'];assert raw.shape==(1,102,128,128) and torch.isfinite(raw).all()
   hashes.append(hashlib.sha256(raw.contiguous().numpy().tobytes()).hexdigest());outside.append(float(((raw<0)|(raw>1)).float().mean()));cube=raw[0].clamp(0,1).permute(1,2,0).numpy();feats.append(descriptor(cube));means.append(cube.mean((0,1)));files.append({'id':item['id'],'seed':item['seed'],'path':str(f),'sha256':item['sha256']})
  scores,counts=independent(reference,pca.transform(np.stack(feats))/scale);scores['mean_spectrum_L1']=float(np.abs(np.mean(means,0)-refs['mean_spectrum']).mean())
  save(result,{'status':'SCORES_COMPLETE_VISUAL_PENDING','n':64,'scores':scores,'neighborhood_counts':counts,'unique_raw_tensors':len(set(hashes)),'raw_outside_fraction':float(np.mean(outside)),'samples':files,'human_blind_scored':False})
  np.savez(S/(name+'_features.npz'),raw_descriptor=np.stack(feats),PCA=pca.transform(np.stack(feats))/scale)
  print(name,json.dumps(scores),flush=True);assert time.monotonic()-start<p['CPU_seconds_cap']
 ours=read(O/'Ours64_verified_reuse.json');scores={n:read(S/(n+'.json'))['scores'] for n in ['DCGAN','DDPM','UnmixDiff','LDM','IFADiff','HSIGene'] if (S/(n+'.json')).exists()};scores['Ours']=ours['metrics']
 save(S/'available_scores.json',{'n_each':64,'reference_n':10,'scores':scores,'all_seven_complete':len(scores)==7,'visual_review_pending':True})
 with (S/'available_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['Method','N','HSI-FD','MMD2','Spec','Precision','Recall','Density','Coverage'])
  for name,s in scores.items():w.writerow([name,64]+[s[k] for k in ['HSI_FD','MMD2','mean_spectrum_L1','precision','recall','density','coverage']])
 print('AVAILABLE',list(scores))
if __name__=='__main__':main()
