# Original Pavia Centre training, sampling and evaluation with portable paths.
from pathlib import Path
import argparse, sys, os, json, time, hashlib, random, copy, math, types
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA
import ast
R=Path(__file__).resolve().parent
os.chdir(R)
sys.path[:0]=[str(R/d) for d in ('pipeline','support','support/hsi_research_v2')]
from chikusei_strict_n64_confirm import score_features
from chikusei_5e_affine_preflight import project_box_sum1
from chikusei_global_token_prior_train import GlobalTokenPrior
from v158_reference_recipe import module
H=R/'pipeline'
env=dict(torch=torch,np=np,nn=nn,F=F,math=math,project_box_sum1=project_box_sum1)
source=(H/'psprd_p40_a64_haar_diffusion_train.py').read_text(encoding='utf-8');tree=ast.parse(source);nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ['tembed','Block','Net']];code=ast.unparse(ast.Module(body=nodes,type_ignores=[])).replace('nn.Conv2d(17, b,','nn.Conv2d(33, b,').replace('nn.Conv2d(b, 12,','nn.Conv2d(b, 24,');exec(compile(code,'generic_K9_detail_Net','exec'),env);Net=env['Net']
SCHEDULE=dict(schedule='linear',n_timestep=2000,linear_start=1e-6,linear_end=1e-2)
CONFIG=dict(in_channel=8,out_channel=8,inner_channel=64,norm_groups=32,channel_mults=[1,2,4,8,8],attn_res=[16],res_blocks=2,dropout=.2,image_size=128)
def synthesis(ll,c,B):
 d=torch.einsum('ndlhw,kl->ndkhw',c.reshape(len(c),3,8,32,32),B);h,v,q=d[:,0],d[:,1],d[:,2];out=torch.empty(len(ll),9,64,64,device=ll.device);out[:,:,0::2,0::2]=ll+h+v+q;out[:,:,0::2,1::2]=ll+h-v-q;out[:,:,1::2,0::2]=ll-h+v-q;out[:,:,1::2,1::2]=ll-h-v+q;return out
def analysis(a,B):
 x00,x01,x10,x11=a[:,:,0::2,0::2],a[:,:,0::2,1::2],a[:,:,1::2,0::2],a[:,:,1::2,1::2];ll=(x00+x01+x10+x11)/4;d=torch.stack([(x00+x01-x10-x11)/4,(x00-x01+x10-x11)/4,(x00-x01-x10+x11)/4],1);c=torch.einsum('ndkhw,kl->ndlhw',d,B).reshape(len(a),24,32,32);return ll,c

N=types.SimpleNamespace(env=env,Net=Net,GlobalTokenPrior=GlobalTokenPrior,CONFIG=CONFIG,SCHEDULE=SCHEDULE,analysis=analysis,synthesis=synthesis)
def status(stage,**kw):print(stage,kw,flush=True)
def load(path):
 return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(n,d):
 p=O/n;q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def save(p,x):
 t=p.with_suffix('.tmp');torch.save(x,t);t.replace(p)
def augment(x,codes):return torch.stack([torch.flip(torch.rot90(v,c%4,(-2,-1)),(-1,)) if c>=4 else torch.rot90(v,c%4,(-2,-1)) for v,c in zip(x,codes)])
def ids_for(step,batch,seed):
 epoch,j=divmod(step-1,(323+batch-1)//batch);return torch.randperm(323,generator=torch.Generator().manual_seed(seed+epoch))[j*batch:(j+1)*batch]
def build(stage,p):
 torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
 if stage=='scene':
  m=N.A.GaussianDiffusion(N.A.UNet(**N.CONFIG),image_size=128,channels=8,loss_type='l1',conditional=False).cuda();m.set_loss('cuda');m.set_new_noise_schedule(N.SCHEDULE,'cuda');opt=torch.optim.Adam(m.parameters(),lr=1e-4)
 elif stage=='layout':m=N.GlobalTokenPrior().cuda();opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
 else:m=N.Net(64).cuda();opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
 ema=copy.deepcopy(m).eval().requires_grad_(False);return m,ema,opt
def update(stage,step,m,ema,opt,d,p):
 seed=p['seed'];torch.manual_seed(seed*100000+step);np.random.seed((seed*100000+step)%2**32);batch=16 if stage in ['scene','layout'] else 8;ids=ids_for(step,batch,seed);codes=[(seed+17*step+13*int(i))%8 for i in ids];opt.zero_grad(set_to_none=True);m.train();total=0.
 if stage=='scene':
  for first in range(0,len(ids),8):
   x=augment(d['train_z'][ids[first:first+8]],codes[first:first+8]).cuda();loss=m({'Abu':x})/x.numel()*(len(x)/len(ids));assert torch.isfinite(loss);loss.backward();total+=float(loss.detach())
 elif stage=='layout':
  x=augment(d['tokens'][ids],codes).cuda().flatten(1);previous=torch.cat([torch.full((len(x),1),64,device='cuda'),x[:,:-1]],1);logits=m(previous);loss=F.cross_entropy(logits.reshape(-1,64),x.reshape(-1));assert torch.isfinite(loss);loss.backward();total=float(loss.detach())
 else:
  a64=augment(d['train_a64'][ids],codes).cuda();parent,c=N.analysis(a64,d['basis'].cuda());x0=(c-d['coeff_mean'].cuda())/d['coeff_std'].cuda();t=torch.randint(0,1000,(len(ids),),device='cuda');noise=torch.randn_like(x0);abar=torch.cumprod(1-torch.linspace(.0001,.02,1000,device='cuda'),0);a=abar[t,None,None,None];xt=a.sqrt()*x0+(1-a).sqrt()*noise;pred=m(xt,t,parent);loss=(pred-noise).abs().mean();mask=t<=500
  if mask.any():
   clean=(xt[mask]-(1-a[mask]).sqrt()*pred[mask])/a[mask].sqrt();truth=x0[mask];loss=loss+.05*((clean[:,:,:,1:]-clean[:,:,:,:-1]-(truth[:,:,:,1:]-truth[:,:,:,:-1])).abs().mean()+(clean[:,:,1:,:]-clean[:,:,:-1,:]-(truth[:,:,1:,:]-truth[:,:,:-1,:])).abs().mean())
  assert torch.isfinite(loss);loss.backward();total=float(loss.detach())
 gn=nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(gn);opt.step()
 decay=p['ema'][stage]
 with torch.no_grad():
  for e,v in zip(ema.parameters(),m.parameters()):e.mul_(decay).add_(v,alpha=1-decay)
 return total,ids
@torch.no_grad()
def sample(d,p):
 prior=N.GlobalTokenPrior().cuda().eval();prior.load_state_dict(load(MODEL/'layout/endpoint.pt')['ema']);scene,_,_=build('scene',p);scene.load_state_dict(load(MODEL/'scene/endpoint.pt')['ema']);scene.eval();detail=N.Net(64).cuda().eval();detail.load_state_dict(load(MODEL/'detail/endpoint.pt')['ema']);B=d['basis'].cuda();scale=d['scale'].cuda()[None,:,None,None];centers=d['centers'].cuda();abar=torch.cumprod(1-torch.linspace(.0001,.02,1000,device='cuda'),0);betas=torch.linspace(.0001,.02,1000,device='cuda');started=time.time();previous_seconds=read(O/'sampling_time.json')['seconds'] if (O/'sampling_time.json').exists() else 0.
 def timed():pass
 for first in range(0,64,8):
  dest=O/f'samples_{first:02d}.pt'
  if dest.exists():assert False, 'Choose a clean run folder';continue
  timed();torch.manual_seed(p['sample_seed']+first);n=8;tokens=torch.empty(n,0,device='cuda',dtype=torch.long)
  for pos in range(256):
   prev=torch.cat([torch.full((n,1),64,device='cuda'),tokens],1);prob=prior(prev)[:,-1].softmax(-1);tokens=torch.cat([tokens,torch.multinomial(prob,1)],1)
  coarse=centers[tokens].reshape(n,16,16,8).permute(0,3,1,2);coarse=F.interpolate(coarse,128,mode='nearest');a=float(scene.sqrt_alphas_cumprod_prev[1000]);x=a*coarse+(1-a*a)**.5*torch.randn_like(coarse)
  for t in range(999,-1,-1):
   if t%50==0:timed()
   x=scene.p_sample(x,t)
  raw=1/9+torch.einsum('kc,nchw->nkhw',B,x*scale);base=N.env['project_box_sum1'](raw.permute(0,2,3,1).reshape(-1,9),0.).reshape(n,128,128,9).permute(0,3,1,2);parent=F.avg_pool2d(base,4);coeff=torch.randn(n,24,32,32,device='cuda')
  for t in range(999,-1,-1):
   if t%100==0:timed()
   pred=detail(coeff,torch.full((n,),t,device='cuda',dtype=torch.long),parent);at=abar[t];prev=abar[t-1] if t>0 else torch.ones((),device='cuda');x0=(coeff-(1-at).sqrt()*pred)/at.sqrt();mean=(coeff-betas[t]/(1-at).sqrt()*pred)/(1-betas[t]).sqrt();var=betas[t]*(1-prev)/(1-at);coeff=mean+var.clamp_min(1e-20).sqrt()*torch.randn_like(coeff) if t>0 else x0
  c=coeff*d['coeff_std'].cuda()+d['coeff_mean'].cuda();reconstructed=N.synthesis(parent,c,B);residual=F.interpolate(reconstructed-F.interpolate(parent,64,mode='bilinear',align_corners=False),128,mode='bilinear',align_corners=False);raw=base+.5*residual;full=N.env['project_box_sum1'](raw.permute(0,2,3,1).reshape(-1,9),0.).reshape(n,128,128,9).permute(0,3,1,2);assert torch.isfinite(full).all() and (full.sum(1)-1).abs().max()<3e-6;save(dest,dict(base=base.cpu(),full=full.cpu(),tokens=tokens.cpu(),base_z=x.cpu(),protocol_sha256=sha(R/'paper_assets/pavia.json')));status('sampling',completed=first+8,total=64)
 write('sampling_time.json',dict(seconds=previous_seconds+time.time()-started));write('sampling_complete.json',dict(status='COMPLETE_PAIRED64',samples_per_setting=64,external_inputs='random seeds only; coarse tokens internally sampled',source_test_access=False))
def evaluate(d,p):
 from scipy.io import loadmat
 cube=loadmat(args.mat)['pavia'];split=read(R/'paper_assets/pavia_split.json');low=d['low'].numpy();span=np.maximum(d['high'].numpy()-low,1e-6)
 def descriptor(x):
  rgb=x[...,[85,50,18]];gray=rgb.mean(-1);edge=float(np.sqrt((gray[1:,:-1]-gray[:-1,:-1])**2+(gray[:-1,1:]-gray[:-1,:-1])**2).mean());return np.concatenate([rgb.reshape(16,8,16,8,3).mean((1,3)).ravel(),x.mean((0,1)),[edge]])
 refs={};devmean=[]
 for part in ['train','development']:
  features=[]
  for y,x in split['coordinates'][part]:
   raw=np.clip((cube[y:y+128,x:x+128].astype('float32')-low)/span,0,1);features.append(descriptor(raw))
   if part=='development':devmean.append(raw.mean((0,1)))
  refs[part]=np.stack(features)
 del cube;generated={arm:torch.cat([load(SAMPLES/f'samples_{i:02d}.pt')[arm] for i in range(0,64,8)]) for arm in ['base','full']};features={};metrics={};endmembers=d['endmembers']
 for arm,a in generated.items():
  values=[];spectra=[];near=[]
  for i in range(64):
   x=torch.einsum('kb,nkhw->nbhw',endmembers,a[i:i+1]).clamp(0,1)[0].permute(1,2,0).numpy();values.append(descriptor(x));spectra.append(x.mean((0,1)));nearest=((d['train_a64']-F.avg_pool2d(a[i:i+1],2))**2).mean((1,2,3));near.append(float(nearest.min()))
  features[arm]=np.stack(values);metrics[arm]=dict(mean_spectral_L1=float(np.abs(np.mean(spectra,0)-np.mean(devmean,0)).mean()),min_nearest_train_a64_MSE=min(near),physical_min=float(a.min()),physical_sum_error=float((a.sum(1)-1).abs().max()))
 for view,bands in [('viewA',[60,35,10]),('viewB',[85,50,18])]:
  for page in range(8):
   board=Image.new('RGB',(8*192,2*216),'white');draw=ImageDraw.Draw(board)
   for row,arm in enumerate(['base','full']):
    x=torch.einsum('kb,nkhw->nbhw',endmembers,generated[arm][page*8:page*8+8])[:,bands].permute(0,2,3,1).clamp(0,1)
    for j in range(8):draw.text((j*192+2,row*216+2),f'{arm} / {page*8+j}',fill='black');tile=Image.fromarray((x[j].numpy()*255).astype('uint8'));board.paste(tile.resize((192,192),Image.Resampling.NEAREST),(j*192,row*216+20))
   board.save(O/f'{view}_page{page+1}.png')
 scores=score_features(refs['train'],refs['development'],features);write('scores.json',dict(feature_scores=scores,metrics=metrics,display_bands={'viewA':[60,35,10],'viewB':[85,50,18]},limitations='Pavia-specific independently trained9E model; one training seed;10dev patches, spatially dependent patches; small reference covariance rank<=9; custom descriptors/PCA16, not InceptionFID; no significance claims; nearest is unaugmented proxy only'));write('complete.json',dict(status='COMPLETE_NUMERICS_PENDING_ALL_VISUAL_REVIEW',samples=64,paired_settings=2,training_replicates=1,source_test_access=False,protocol_sha256=sha(R/'paper_assets/pavia.json')))

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('stage',choices=['train','sample','score','score-cache'])
 parser.add_argument('--run',type=Path,default=Path('runs/pavia'))
 parser.add_argument('--mat',type=Path,default=Path('assets/Pavia.mat'))
 parser.add_argument('--trained',action='store_true')
 args=parser.parse_args()
 O=args.run
 O.mkdir(parents=True,exist_ok=True)
 CACHE=R/'assets/pavia'
 MODEL=O if args.trained else CACHE
 SAMPLES=CACHE if args.stage=='score-cache' else O
 torch.set_num_threads(2)
 torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.deterministic=True
 p=read(R/'paper_assets/pavia.json')
 d=load(CACHE/'targets.pt')
 if args.stage.startswith('score'):
  evaluate(d,p)
  got=read(O/'scores.json')
  print(got['feature_scores'],got['metrics'])
  if args.stage=='score-cache':
   def compare(x,y):
    if isinstance(x,dict):
     for k in x:compare(x[k],y[k])
    else:np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-6)
   ref=read(CACHE/'scores.json')
   for k in ['feature_scores','metrics']:compare(got[k],ref[k])
   print('Pavia Centre: all paired metrics matched')
 else:
  N.A=module()
  if args.stage=='sample':sample(d,p)
  else:
   for stage in ['layout','scene','detail']:
    folder=O/stage
    folder.mkdir(exist_ok=False)
    m,e,opt=build(stage,p)
    for step in range(1,p['updates'][stage]+1):
     loss,ids=update(stage,step,m,e,opt,d,p)
     if step%100==0:print(stage,step,loss,flush=True)
    save(folder/'endpoint.pt',dict(ema=e.state_dict(),step=step))
    del m,e,opt
    torch.cuda.empty_cache()
