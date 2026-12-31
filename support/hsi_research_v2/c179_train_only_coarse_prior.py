"""C179 train-only 8x8 coarse-layout prior plus frozen 4D reverse diffusion."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as TF
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hsi_research_v2'))
import c174_affine_direct5e_review as C174
import c178_oracle_coarse_layout_probe as C178
from hsi_research_v2 import c164_latent4_budget_review as R
from hsi_research_v2 import c156_matched_representation_train as TR
from hsi_research_v2 import evaluator as EV
D=ROOT/'diagnostics';OUT=D/'c179_train_only_coarse_prior_20260924';PROTOCOL=OUT/'protocol.json'
CKPT=C174.CKPTS['simplex24k'];TARGET=C174.SIMPLEX;RAW=C174.RAW
ENCODER=D/'c145_train_only_evaluator_20260923/hsi_encoder.pt'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def nearest_coarse(fake,support):
    a=fake.cuda().flatten(1).double();base=support.cuda();best=torch.full((len(fake),),float('inf'),device='cuda')
    for k in range(4):
        rot=torch.rot90(base,k,dims=(-2,-1))
        for b in (rot,torch.flip(rot,dims=(-1,))):
            b=b.flatten(1).double();mse=((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T).clamp_min(0)/a.shape[1]
            best=torch.minimum(best,mse.min(1).values.float())
    return {'mean_mse':float(best.mean()),'min_mse':float(best.min()),
            'near_copy_fraction_mse_le_1e4':float((best<=1e-4).float().mean())}

def main():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['checkpoint_sha256']==sha(CKPT) and p['target_sha256']==sha(TARGET)
    assert p['raw_sha256']==sha(RAW) and p['c141_test_access'] is False
    assert not (OUT/'complete.json').exists()
    TR.setup();torch.manual_seed(p['seed'])
    target=torch.load(TARGET,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(RAW,map_location='cpu',weights_only=True,mmap=True)
    train_z=target['train_z4'].float();train_coarse=TF.avg_pool2d(train_z,p['pool']).flatten(1).numpy()
    pca=PCA(n_components=p['pca_dim'],svd_solver='randomized',random_state=p['seed'])
    reduced=pca.fit_transform(train_coarse)
    gmm=GaussianMixture(n_components=p['mixture_components'],covariance_type='diag',
                        reg_covar=p['reg_covar'],n_init=1,max_iter=200,random_state=p['seed'])
    gmm.fit(reduced)
    sampled_reduced,_=gmm.sample(p['sample_count'])
    sampled_reduced=np.clip(sampled_reduced,np.quantile(reduced,.005,axis=0),np.quantile(reduced,.995,axis=0))
    sampled=pca.inverse_transform(sampled_reduced).astype(np.float32)
    coarse=torch.from_numpy(sampled.reshape(p['sample_count'],4,8,8))
    np.savez_compressed(OUT/'prior_fit.npz',pca_mean=pca.mean_,pca_components=pca.components_,
                        mixture_weights=gmm.weights_,mixture_means=gmm.means_,mixture_covars=gmm.covariances_,
                        sampled_coarse=sampled,train_source_sha256=p['target_sha256'])
    ids=np.load(R.IDS,allow_pickle=False)[2,:p['sample_count']]
    real=raw['validation'][ids].float()
    train_center=raw['train'][12+25*torch.arange(46)].float()
    train_center_coarse=TF.avg_pool2d(train_z[12+25*torch.arange(46)],8)
    real_coarse=TF.avg_pool2d(target['development_z4'][ids].float(),8)
    coarse_copy={'prior_to_train_centers':nearest_coarse(coarse,train_center_coarse),
                 'real_dev_to_train_centers':nearest_coarse(real_coarse,train_center_coarse)}
    state=torch.load(CKPT,map_location='cpu',weights_only=True,mmap=True)
    model,_=TR.build(4);model.load_state_dict(state['ema_model']);model.eval();del state
    alpha=model.alphas_cumprod[p['start_t']]
    noise=torch.randn((p['sample_count'],4,64,64),device='cuda')
    learned=TF.interpolate(coarse.cuda(),size=(64,64),mode='bilinear',align_corners=False)
    starts={'zero_layout':torch.sqrt(1-alpha)*noise,
            'train_only_gmm_layout':torch.sqrt(alpha)*learned+torch.sqrt(1-alpha)*noise}
    rows={};metrics={};started=time.perf_counter()
    for arm,xt in starts.items():
        z=C178.reverse(model,xt,p['seed'],p['start_t'])
        cube,phys=C174.decode(z,target,'simplex24k')
        rows[arm]=cube
        metrics[arm]={'image':R.image_stats(cube,real),
                      'latent_structure':R.pooled_gap(z,target['development_z4'][ids].float()),
                      'physical':phys,'d4_train_center_proxy':C174.d4_proxy(cube,train_center)}
        (OUT/'status.json').write_text(json.dumps({'arm':arm,'elapsed':time.perf_counter()-started}),encoding='utf-8')
    R.panel(real,rows,0,OUT/'first8.png');R.panel(real,rows,8,OUT/'second8.png')
    state=torch.load(ENCODER,map_location='cpu',weights_only=False)
    enc=EV.HSIEncoder().cuda().eval();enc.load_state_dict(state['model'])
    rfeat=EV.descriptors(enc,real,torch.device('cuda'))
    for arm,cube in rows.items():
        ffeat=EV.descriptors(enc,cube,torch.device('cuda'))
        kid,kidsd=EV.kid(rfeat,ffeat,p['seed'],repeats=20,subset=p['sample_count'])
        metrics[arm]['distribution_n16']={'kid':kid,'kid_resample_sd':kidsd,**C174.prdc(rfeat,ffeat,3)}
    result={'status':'complete','n':p['sample_count'],'seconds':time.perf_counter()-started,
            'prior':{'pca_dim':p['pca_dim'],'components':p['mixture_components'],
                     'train_images':len(train_z),'fit_log_likelihood_per_sample':float(gmm.score(reduced)),
                     'coarse_copy':coarse_copy,'prior_fit_sha256':sha(OUT/'prior_fit.npz')},
            'metrics':metrics,'visual_gate':'manual_review_required','protocol_sha256':sha(PROTOCOL),
            'c141_test_access':False,
            'interpretation':'Two-stage unconditional development preflight using a training-only statistical coarse prior; n16 cannot prove paper-level gain.'}
    torch.save({'hsi':rows,'sampled_coarse':coarse},OUT/'samples.pt')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','prior':result['prior'],'distribution':{k:v['distribution_n16'] for k,v in metrics.items()}}),flush=True)
if __name__=='__main__':main()
