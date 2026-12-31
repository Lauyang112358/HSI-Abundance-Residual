"""CPU-only common seven-metric evaluator and native-pixel galleries, no resampling."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import sys,json,ast,hashlib
import numpy as np
import torch
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];B=R/'outputs/P46_三类场景统一对比_20261027';H=Path('assets/projects/2026-09-09/gmail-plugin-gmail-openai-curated-remote-2/hsi_stage_audit');O=B/'evaluation';O.mkdir(exist_ok=True);torch.set_num_threads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
source=H/'run_unmix_aligned_evaluation_20261007.py';tree=ast.parse(source.read_text(encoding='utf8'));defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['descriptors','frechet','kid','prdc']];assert len(defs)==4;env={'np':np,'cdist':cdist};exec(compile(ast.Module(body=defs,type_ignores=[]),str(source),'exec'),env)
def evaluator():
 p=O/'frozen_pca.npz'
 if p.exists():return dict(np.load(p))
 review={'decision':'PASS_TO_PREFLIGHT','scope':'CPU-only evaluation of genuinely new3class generated samples; no neuraldiagnostic orGPU','1_question':'Quantify class-specific generated distributions under a single fixed evaluator; no n8significance orindependenttestclaim.','2_dedup':'Reuse original frozen805descriptors andoriginal metricfunctions; do not reread805rawcubes orrerunoldmetrics. Newgenerated samples/realclassdiagnostic reference are newscope. ParentcompletehistoryincludingP81/P82/P146/P148/P168/tail/full4D_RGB/persistentlayout/rollout/replay/S2/S4retained.','3_difference':'New3classoutputs; not anarchitecture/qualityrepair experiment.','4_code':'Extract unchanged CPUdescriptors/frechet/kid/prdc funcs; PCA16randomstate0 oncachedoriginal805descriptors; whitenbysqrtexplainedvariance. Replay cached36development features to1e-4 beforeclass scoring. Native128HSI normalizealready0..1, discloseoutputclipping. NoRGB-onlymetric.' ,'5_design':'All3classes,all8newgeneratedoutputs,all7metrics,allnatural56/36/17andfalse85/50/18views; references8classspecificalreadyseenrawcubes. D4nearestHSIMSEagainst16classfitonly plusfeatureNNagainst805; neitherprovesabsenceofmemorization. Failonshape/finite/PCAreplay;no metric/thresholdtuning.','6_exit':'Numericalmetrics+fullgalleries; AIactualvisualseparatefromhumanblind; noautomaticpromotion.','sources':{str(source):sha(source)}}
 write(O/'prelaunch_review.json',review);(O/'六项审查.txt').write_text('\n\n'.join(k+'\n'+str(v) for k,v in review.items()),encoding='utf8')
 ref=dict(np.load(H/'psprd_p46_three_chain_dev64_review_20261003/train_development_reference.npz'));pca=PCA(n_components=16,svd_solver='randomized',random_state=0).fit(ref['train']);scale=np.sqrt(np.maximum(pca.explained_variance_,1e-6));replay=pca.transform(ref['development'])/scale;expected=np.load(H/'unmix_aligned_evaluation_20261007/fixed_features_and_mean_spectra.npz')['real_hsi'];err=float(np.abs(replay-expected).max());assert err<1e-4,err
 np.savez(p,mean=pca.mean_,components=pca.components_,scale=scale,train=(ref['train']-pca.mean_)@pca.components_.T/scale);write(O/'cpu_preflight.json',{'status':'PASS','cached36_feature_replay_max_abs':err,'GPU_used':False,'metric_source_sha256':sha(source)});return dict(np.load(p))
def z(f,c):return (f-c['mean'])@c['components'].T/c['scale']
def nearest(x,fit):
 # Compare allD4fitpixelarrays without altering authoritative data.
 q=x.flatten(1);qn=q.square().sum(1);best=torch.full((len(x),),float('inf'));which=torch.full((len(x),),-1,dtype=torch.long)
 for code in range(8):
  b=torch.rot90(fit,code%4,(-2,-1));b=b.flip(-1) if code>=4 else b;b=b.flatten(1);dist=(qn[:,None]+b.square().sum(1)[None]-2*q@b.T)/q.shape[1];vals,ids=dist.min(1);mask=vals<best;best=torch.minimum(best,vals);which=torch.where(mask,ids,which)
 return {'min_MSE':best.clamp_min(0).tolist(),'fit_local_indices':which.tolist(),'scope':'Own16finetunefitD4only; original805onlycheckedinfeaturespace; notproofnooriginaltrainingmemorization'}
def main(name):
 c=evaluator();root=B/'models'/name;dest=O/name;dest.mkdir(exist_ok=True)
 if (dest/'metrics.json').exists():print('ALREADY_EVALUATED',name);return
 board=Image.new('RGB',(8*128,6*151),'white');draw=ImageDraw.Draw(board);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',12);metrics={}
 for ci,cat in enumerate(['urban','road','urban_road']):
  p=root/cat/'samples8.pt';assert (root/cat/'complete.json').exists();t=torch.load(p,map_location='cpu',weights_only=False,mmap=True);raw=t['raw_hsi'].float();assert raw.shape==(8,128,128,128) and torch.isfinite(raw).all();clip=float(((raw<0)|(raw>1)).float().mean());x=raw.clamp(0,1).contiguous();bank=torch.load(B/'data_cache'/f'{cat}_native128.pt',map_location='cpu',weights_only=False,mmap=True)['cubes01'];ref=bank[16:];a=x.permute(0,2,3,1).numpy();r=ref.permute(0,2,3,1).numpy();f,edge=env['descriptors'](a);rf,_=env['descriptors'](r);zf=z(f,c);zr=z(rf,c)
  metrics[cat]={'HSI_FD':env['frechet'](zr,zf),'MMD_squared':env['kid'](zr,zf),**env['prdc'](zr,zf),'mean_spectral_L1':float(np.abs(a.mean((0,1,2))-r.mean((0,1,2))).mean()),'raw_outside_fraction':clip,'mean_edge_magnitude_descriptive':float(edge.mean()),'reference_n':8,'generated_n':8,'reference_previously_seen':True,'copy_proxy':nearest(x,bank[:16]),'nearest_original805_feature_distance':cdist(zf,c['train']).min(1).tolist(),'mean_pixelwise_std_across8':float(x.std(0).mean()),'samples_sha256':sha(p)}
  np.savez(dest/(cat+'_features.npz'),generated=zf,reference=zr)
  for mode,bands in enumerate([[56,36,17],[85,50,18]]):
   row=ci*2+mode
   for i in range(8):
    draw.text((i*128+2,row*151+2),f'{cat} {i} '+('natural' if mode==0 else 'false'),font=font,fill='black');img=(a[i][...,bands]*255).clip(0,255).astype('uint8');board.paste(Image.fromarray(img),(i*128,row*151+22))
 board.save(dest/'all24_natural_false.png');write(dest/'metrics.json',{'status':'COMPLETE_METRICS_PENDING_ACTUAL_VISUAL','method':name,'classes':metrics,'PCA_SHA':sha(O/'frozen_pca.npz'),'metric_source_SHA':sha(source),'limitations':['n8perclass smallsampledescriptive','allreferencespreviouslyseenoriginalmodels','classspecialistadaptationnotwhole-scenedistributionranking'],'GPU_used':False});print(json.dumps({'method':name,'scores':{k:{n:v[n] for n in ['HSI_FD','MMD_squared','mean_spectral_L1']} for k,v in metrics.items()}}))
if __name__=='__main__':main(sys.argv[1])
