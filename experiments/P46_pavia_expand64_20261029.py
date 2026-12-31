"""Finite human-authorized expansion of frozen Pavia checkpoints. No training."""
from pathlib import Path
import os,sys,json,time,hashlib,subprocess,traceback,importlib,msvcrt
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
R=Path(__file__).resolve().parents[1];B=R/'outputs/P46_PaviaCentre多模型对比_20261029';O=R/'outputs/P46_Pavia统一64扩样_20261029'
NAMES=['DCGAN','DDPM','LDM','IFADiff','HSIGene','UnmixDiff']
MODULES={'DCGAN':'P46_pavia_dcgan_20261029','DDPM':'P46_pavia_comparison_v3_20261029','LDM':'P46_pavia_ldm_20261029','IFADiff':'P46_pavia_ldm_20261029','HSIGene':'P46_pavia_hsigene_20261029','UnmixDiff':'P46_pavia_unmix_20261029'}
def folder(n):return B/'models'/('UnmixDiff-adapted' if n=='UnmixDiff' else 'LDM' if n=='IFADiff' else n)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,j):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf8');q.replace(p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def prepare():
 O.mkdir(exist_ok=True);assert not (O/'protocol.json').exists()
 frozen={};methods={};history={}
 for name in NAMES:
  d=folder(name);p=read(d/'protocol.json');assets=[R/'work'/(MODULES[name]+'.py'),d/'protocol.json']
  assets+=([d/'endpoint_heads.pt',d/'endpoint_adapter.pt'] if name=='HSIGene' else [d/'endpoint.pt'])
  if name in ['LDM','IFADiff']:assets += [d/'AE_endpoint.pt',d/'train_latents.pt',d/'AE_binding.json']
  if name=='UnmixDiff':assets += [d/'UAE_endpoint.pt',d/'UAE_binding.json']
  frozen.update({str(f):sha(f) for f in assets})
  old=[]
  for i in range(8):
   f=(B/'models/IFADiff' if name=='IFADiff' else d)/f'pilot_{i:02}.pt';old.append({'id':i,'path':str(f),'sha256':sha(f),'seed':int(load(f)['seed'])})
  if name=='IFADiff':
   for i in range(8,12):
    f=B/'models/IFADiff_new4_20261029'/f'sample_{i:02}.pt';old.append({'id':i,'path':str(f),'sha256':sha(f),'seed':int(load(f)['seed'])})
  new=[{'id':i,'seed':int(p['sampling_seed'])+i} for i in range(len(old),64)]
  assert len(set(x['seed'] for x in old+new))==64
  methods[name]={'old':old,'new':new,'cap_seconds':4800 if name=='UnmixDiff' else 1800 if name=='HSIGene' else 600,'sampler':'2000 stochastic reverse steps' if name=='UnmixDiff' else 'generator forward' if name=='DCGAN' else 'unchanged50','original_protocol':str(d/'protocol.json')}
  history[name]={f:read(d/f) for f in ['final_decision.json','visual_review.json'] if (d/f).exists()}
 ours=R/'outputs/P46_PaviaCentre正式跨数据集_20261019'
 p={'version':1,'purpose':'Explicit human request to increase N8 comparison to N64 and assess small-sample ranking, not rescue failed models','n_each':64,'methods':methods,'Ours_reuse_all64':str(ours),'Ours_scores_reuse':str(ours/'scores.json'),'reference':'same frozen train323/PCA16/dev10/native102; no new train/test references','source_sha256':frozen,'runner_sha256':sha(__file__),'no_training':True,'no_hyperparameter_changes':True,'visual_gate':'inspect all64 two fixed views per model; retain failed images and previous failure conclusions; no quality promotion based on numeric gate','resource_rule':'exclusive shared lock; no competing GPU Python; no stop or interference with other projects','retry_rule':'no automatic failure retry; resource exit retains completed per-sample seeds/RNG; explicit resume only verified completed assets; current sample interruption is not scientific retry','stop':'shape/nonfinite/hash/GPUresource/time/disk failures stop; no seed replacement','statistics':'all7 original metrics saved; compact FD/MMD/Spec display, N64/dev10 limitation. Complete old8 subset retained; no visual selection determines metrics.'}
 write(O/'protocol.json',p);write(O/'historical_visual_decisions.json',history)
 review={'decision':'PASS_TO_PREFLIGHT','1_question_mechanism':'Question is evaluation sample count, not structural improvement: hypothesis N8 scores unstable; counterexample N64 ranking same or worse. No claimed model improvement.','2_history_dedup':'Existing original Pavia64 complete, reused. Existing six baselines8 and IFADiffnew4 immutable. Read protocols, model/draw source, endpoint serialization, final/visual reports and independent49metric audit. Historical Chikusei evaluator/source inspected in previous independent audit. P81/P82/P146/P148/P168/tail/full4D_RGB/persistentlayout/Oct11rollout/Oct12replay/S2/S4 are not new mechanisms here; no re-execution. Exact repeated old samples skipped; new random draws materially answer sample-size question.','3_difference':'Explicit current human expansion supersedes no-automatic64 budget restriction, not scientific failed-visual conclusion. Failed methods still remain failed; no retraining or tuning.','4_code':'native102 direct generation / LDM latent8x32 / HSIGene latent4x32 / Unmix5abundance decoder; same trained102 heads, AE, EMA endpoint or HSIGene heads+adapter; no external real condition. Inference_mode, per-draw seed, fixed batch1/schedules/clipping, source SHA, strict state load. No augmentation/normalization/loss changes. Ours original endmembers/raw assets untouched.','5_design':p,'6_launch':'PASS_TO_PREFLIGHT. CPUshape/hash checks followed by first requested new GPU draw per method retained as preflight; only finite/integrity/cost gate, not claims of visual improvement. No training.'}
 write(O/'prelaunch_review.json',review);(O/'six_item_review.txt').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf8')
 for name,m in methods.items():
  assert all(load(x['path'])['raw_hsi'].shape==(1,102,128,128) for x in m['old'])
 write(O/'cpu_preflight.json',{'status':'PASS_CPU_ONLY','all_old_shapes':[1,102,128,128],'GPU_initialized':torch.cuda.is_initialized(),'frozen_sources':len(frozen),'new_sample_counts':{n:len(m['new']) for n,m in methods.items()}})
 print('REGISTERED', {n:len(m['new']) for n,m in methods.items()},flush=True)
def acquire(out):
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
 others=[s for s in raw.splitlines() if 'python' in s.lower() and int(s.split(',')[0])!=os.getpid()]
 if others:write(out/'resource.json',{'status':'RESOURCE_WAIT','others':others});raise SystemExit(75)
 held=(R/'work/local_P46_20261011/P46_GPU_experiment.lock').open('r+b');held.seek(0)
 try:msvcrt.locking(held.fileno(),msvcrt.LK_NBLCK,1)
 except OSError:held.close();raise SystemExit(75)
 write(out/'resource.json',{'status':'LOCK_ACQUIRED','raw_processes':raw,'pid':os.getpid()});return held
def run(name):
 p=read(O/'protocol.json');out=O/name;out.mkdir(exist_ok=True)
 assert not (out/'failure.json').exists(),'Failure requires explicit review'
 assert p['runner_sha256']==sha(__file__)
 for f,h in p['source_sha256'].items():assert sha(f)==h,f
 for v in p['methods'][name]['old']:assert sha(v['path'])==v['sha256']
 torch.set_num_threads(2);held=acquire(out);tick=time.monotonic()
 try:
  M=importlib.import_module(MODULES[name]);d=folder(name);oldp=read(d/'protocol.json')
  if name=='HSIGene':
   M.C.setup(oldp['training_seed']);model,old,cond,params=M.build(oldp);M.put(params,load(d/'endpoint_adapter.pt')['adapter']);model.eval()
   draw=lambda seed:M.draw(model,cond,seed)
  else:
   M.D.setup(oldp['training_seed']);model=M.model(oldp,'cuda').eval();model.load_state_dict(load(d/'endpoint.pt')['model'],strict=True)
   draw=(lambda seed:M.draw_kind(model,1,seed,'IFADiff')) if name=='IFADiff' else (lambda seed:M.draw(model,1,seed))
  assert torch.cuda.mem_get_info()[0]>2*2**30,'Insufficient free memory after loading'
  for item in p['methods'][name]['new']:
   f=out/f"sample_{item['id']:02}.pt"
   if f.exists():
    prior=load(f);assert prior['seed']==item['seed'] and prior['protocol_sha256']==sha(O/'protocol.json');continue
   before=time.monotonic()
   with torch.inference_mode():raw=draw(item['seed'])
   assert raw.shape==(1,102,128,128) and torch.isfinite(raw).all()
   state={'raw_hsi':raw.cpu(),'sample_id':item['id'],'seed':item['seed'],'protocol_sha256':sha(O/'protocol.json'),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
   temp=f.with_suffix('.tmp');torch.save(state,temp);temp.replace(f)
   seconds=time.monotonic()-before
   if not (out/'gpu_preflight.json').exists():
    assert seconds*len(p['methods'][name]['new'])*1.5 < p['methods'][name]['cap_seconds'],'Measured finite cost gate failed'
    write(out/'gpu_preflight.json',{'status':'PASS','strict_checkpoint_load':True,'first_new_draw_retained':item,'shape':list(raw.shape),'finite':True,'sample_seconds':seconds,'no_training':True})
   write(out/'status.json',{'stage':'SAMPLING','completed_total':item['id']+1,'target':64,'pid':os.getpid(),'elapsed_seconds':time.monotonic()-tick,'latest_seconds':seconds})
   assert time.monotonic()-tick<p['methods'][name]['cap_seconds'],'Finite cap reached'
   rawprocs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
   if any('python' in s.lower() and int(s.split(',')[0])!=os.getpid() for s in rawprocs.splitlines()):raise SystemExit(75)
  write(out/'complete.json',{'status':'64_COMPLETE_PENDING_FULL_VISUAL_AND_SCORES','old_n':len(p['methods'][name]['old']),'new_n':len(p['methods'][name]['new']),'elapsed_seconds':time.monotonic()-tick,'source_sample_sha256':{str(f):sha(f) for f in sorted(out.glob('sample_*.pt'))}})
 finally:held.close()
def queue():
 p=read(O/'protocol.json');assert read(O/'cpu_preflight.json')['status']=='PASS_CPU_ONLY'
 for name in NAMES:
  if (O/name/'complete.json').exists():continue
  write(O/'status.json',{'stage':'SAMPLING','current_model':name,'pid':os.getpid(),'supervision':'PAUSED','finite_job':True})
  out=O/name;out.mkdir(exist_ok=True)
  with (out/'stdout.log').open('a',encoding='utf8') as a,(out/'stderr.log').open('a',encoding='utf8') as b:r=subprocess.run([sys.executable,__file__,'run',name],cwd=R,stdout=a,stderr=b)
  if r.returncode!=0:write(O/'status.json',{'stage':'RESOURCE_PAUSED' if r.returncode==75 else 'STOPPED_FOR_REVIEW','model':name,'exit':r.returncode,'automatic_retry':False});return
 write(O/'status.json',{'stage':'ALL64_SAMPLING_COMPLETE_PENDING_SCORING_AND_FULL_VISUAL','no_training':True})
if __name__=='__main__':
 try:
  if sys.argv[1]=='prepare':prepare()
  elif sys.argv[1]=='queue':queue()
  else:run(sys.argv[2])
 except Exception as e:
  dest=O/sys.argv[2] if len(sys.argv)>2 else O
  write(dest/'failure.json',{'error':str(e),'traceback':traceback.format_exc(),'no_automatic_retry':True});raise
