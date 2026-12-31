from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import ast,json,time,hashlib,types,sys,traceback
import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];H=Path('assets/projects/2026-09-09/gmail-plugin-gmail-openai-curated-remote-2/hsi_stage_audit');O=ROOT/'outputs/P46_残差收益来源核查_20261018';torch.set_num_threads(2);START=time.time()
def write(name,d): (O/name).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=True,mmap=True)
def status(stage,**kw):write('status.json',{'pid':os.getpid(),'stage':stage,'elapsed_seconds':time.time()-START,**kw})
def astf(file,names,env):
 tree=ast.parse((H/file).read_text(encoding='utf8'));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),file,'exec'),env)
ns={'np':np,'torch':torch,'sqrtm':sqrtm,'cdist':cdist,'PCA':PCA}
astf('chikusei_5e_affine_preflight.py',['project_box_sum1'],ns)
astf('chikusei_two_stage_n64_review.py',['kid','frechet','prdc'],ns)
ns['previous']=types.SimpleNamespace(**{k:ns[k] for k in ['kid','frechet','prdc']})
astf('chikusei_strict_n64_confirm.py',['gradient','descriptors','score_features'],ns)
proj=ns['project_box_sum1']
def abundance(z,t):
 z=z.float();n,_,h,w=z.shape;flat=z.permute(0,2,3,1).reshape(-1,4)*t['latent_scale'];a=proj(.2+flat@t['tangent_basis'].T,0.);return a.reshape(n,h,w,5).permute(0,3,1,2).contiguous()
def scorearm(a,t,ref):
 features=[];spectra=np.zeros(128,np.float64);edges=[];nat=[];fal=[]
 for i in range(0,len(a),8):
  assert time.time()-START<900,'CPU wall limit exceeded'
  cube=torch.einsum('kb,nkhw->nhwb',t['endmembers5'],a[i:i+8]).clamp(0,1).numpy();f,e=ns['descriptors'](cube);features.append(f);edges.extend(e.tolist());spectra+=cube.mean((1,2)).sum(0);nat.extend(cube[...,[56,36,17]]);fal.extend(cube[...,[85,50,18]])
 return {'features':np.concatenate(features),'spectral_mean_l1':float(np.abs(spectra/len(a)-ref['spectrum']).mean()),'edge':float(np.mean(edges)),'natural':np.stack(nat),'falsecolour':np.stack(fal)}
def savepages(chain,banks):
 for colour in ['natural','falsecolour']:
  for first in range(0,64,8):
   canvas=Image.new('RGB',(8*128,3*150),'white');draw=ImageDraw.Draw(canvas)
   for row,arm in enumerate(['base_replay','learned_cached_replay','deterministic_parent_difference_only']):
    draw.text((4,row*150+2),arm,fill='black')
    for j in range(8):
     im=(banks[arm][colour][first+j]*255).clip(0,255).astype('uint8');canvas.paste(Image.fromarray(im),(j*128,row*150+20));draw.text((j*128+2,row*150+7),str(first+j),fill='black')
   canvas.save(O/f'{chain}_{colour}_{first//8:02d}.png')
try:
 assert not (O/'complete.json').exists(),'Do not rerun a completed diagnostic'
 assert json.loads((O/'prelaunch_review.json').read_text(encoding='utf8'))['decision']=='PASS_TO_PREFLIGHT'
 cfg=json.loads((H/'psprd_p46_three_chain_dev64_protocol_20261003.json').read_text(encoding='utf8'));tp=H/cfg['target_file'];assert sha(tp)==cfg['target_sha256'];target={k:v.float() for k,v in load(tp).items() if torch.is_tensor(v)}
 refpath=H/'psprd_p46_three_chain_dev64_review_20261003/train_development_reference.npz';rec=json.loads((refpath.parent/'reference_prepared.json').read_text(encoding='utf8'));assert sha(refpath)==rec['reference_sha256'];ref=dict(np.load(refpath))
 package=[];checks=[];assets={'target_sha256':sha(tp),'reference_sha256':sha(refpath),'source_protocol_sha256':sha(H/'psprd_p46_three_chain_dev64_protocol_20261003.json')}
 status('preflight_control_replay')
 for chain in cfg['chains']:
  name=chain['name'];bf=H/chain['base_samples'];assert sha(bf)==chain['base_samples_sha256'];basepack=load(bf);gf=H/'psprd_p46_three_chain_dev64_review_20261003'/name/'graft_latents.pt';gp=load(gf);assert gp['base_sample_sha256']==chain['base_samples_sha256'];base=abundance(basepack['two_stage'],target);learned=abundance(gp['graft_z'],target);assert base.shape==learned.shape==(64,5,128,128)
  banks={arm:scorearm(a,target,ref) for arm,a in [('base_replay',base),('learned_cached_replay',learned)]};scores=ns['score_features'](ref['train'],ref['development'],{k:v['features'] for k,v in banks.items()});old=json.loads((gf.parent/'complete.json').read_text(encoding='utf8'));errors={}
  for arm,original in [('base_replay','base'),('learned_cached_replay','graft')]:
   errors[arm]={k:abs(scores[arm][k]-old['scores'][original][k]) for k in ['Frechet','KID']};errors[arm]['spectral']=abs(banks[arm]['spectral_mean_l1']-old['spectral_mean_l1'][original]);assert max(errors[arm]['Frechet'],errors[arm]['KID'])<=.001,(name,arm,errors);assert errors[arm]['spectral']<=.0001,(name,arm,errors)
  checks.append({'chain':name,'replay_errors':errors,'base_shape':list(base.shape),'base_source_sha256':sha(bf),'learned_cache_sha256':sha(gf)});package.append((name,base,banks,old));status('preflight_control_replay',chain=name,cohorts_done=len(package))
 write('preflight.json',{'status':'PASS','GPU_used':False,'replay_tolerances':{'FD_MMD_abs':.001,'spectral_abs':.0001},'checks':checks,'assets':assets,'cached_learned_FP16_approximation':True})
 results=[]
 for name,base,banks,old in package:
  parent=F.avg_pool2d(base,4);D64=F.interpolate(parent,(64,64),mode='nearest')-F.interpolate(parent,(64,64),mode='bilinear',align_corners=False);D128=F.interpolate(D64,(128,128),mode='bilinear',align_corners=False);raw=base+.5*D128;flat=proj(raw.permute(0,2,3,1).reshape(-1,5),0.);candidate=flat.reshape(64,128,128,5).permute(0,3,1,2).contiguous();banks['deterministic_parent_difference_only']=scorearm(candidate,target,ref)
  scores=ns['score_features'](ref['train'],ref['development'],{k:v['features'] for k,v in banks.items()});physical={'sum_max_abs':float((candidate.sum(1)-1).abs().max()),'minimum':float(candidate.min()),'projection_l1':float((candidate-raw).abs().mean()),'D64_rms':float(D64.square().mean().sqrt())};assert physical['sum_max_abs']<=1e-6 and physical['minimum']>=-1e-6,physical
  row={'chain':name,'scores':scores,'spectral_mean_l1':{k:v['spectral_mean_l1'] for k,v in banks.items()},'edge_strength':{k:v['edge'] for k,v in banks.items()},'physical':physical,'interpretation':'Developer diagnostic, no model promotion; exact deterministic term, approximate FP16 cached learned replay.'};write(name+'_scores.json',row);results.append(row);savepages(name,banks);np.savez_compressed(O/(name+'_display_arrays.npz'),**{colour+'_'+arm:v[colour] for arm,v in banks.items() for colour in ['natural','falsecolour']});status('candidate_complete',chain=name,cohorts_done=len(results));print(json.dumps({'chain':name,'scores':{k:{m:v[m] for m in ['Frechet','KID']} for k,v in scores.items() if isinstance(v,dict)} }),flush=True)
 matched=all(row['scores']['deterministic_parent_difference_only'][metric]<=row['scores']['learned_cached_replay'][metric]+.001 for row in results for metric in ['Frechet','KID'])
 write('complete.json',{'status':'numerical_complete_visual_review_pending','GPU_used':False,'new_training':False,'new_diffusion_sampling':False,'n_cohorts':3,'n_per_cohort':64,'results':results,'deterministic_equal_or_lower_both_metrics_all3':matched,'not_standard_Inception_FID_KID':True,'no_test_access':True,'elapsed_seconds':time.time()-START});status('numerical_complete_visual_review_pending')
except Exception as e:
 write('failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'elapsed_seconds':time.time()-START,'action':'Stopped; preserve assets and protocol, do not change tolerances or rerun old training.'});print(traceback.format_exc(),flush=True);sys.exit(1)
