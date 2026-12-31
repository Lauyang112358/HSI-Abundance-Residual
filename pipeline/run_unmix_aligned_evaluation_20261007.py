"""Retrospective common evaluation of fixed archives, never model selection or training."""
from pathlib import Path
import csv, hashlib, json, sys, time, traceback
import numpy as np
import torch
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
O = H / 'unmix_aligned_evaluation_20261007'
sys.path.insert(0, str(H / 'evaluation_dependencies'))
from pytorch_fid.inception import InceptionV3

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(name,x):
    (O/name).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')

def project(v):
    lo = v.min(1).values-1.00001
    hi = v.max(1).values+0.00001
    for _ in range(30):
        m = (lo+hi)/2
        s = (v-m[:,None]).clamp(0,1).sum(1)
        lo = torch.where(s>1,m,lo)
        hi = torch.where(s>1,hi,m)
    return (v-((lo+hi)/2)[:,None]).clamp(0,1)

def abundance(z,t):
    flat = z.float().permute(0,2,3,1).reshape(-1,4)*t['latent_scale']
    a = project(0.2+flat@t['tangent_basis'].T)
    return a.reshape(len(z),128,128,5)

def descriptors(cubes):
    rgb = cubes[...,[85,50,18]]
    pool = rgb.reshape(len(rgb),16,8,16,8,3).mean((2,4)).reshape(len(rgb),-1)
    spec = cubes.mean((1,2))
    gray = rgb.mean(-1)
    dx = gray[:,:-1,1:]-gray[:,:-1,:-1]
    dy = gray[:,1:,:-1]-gray[:,:-1,:-1]
    edge = np.sqrt(dx*dx+dy*dy).mean((1,2))
    return np.concatenate([pool,spec,edge[:,None]],axis=1),edge

def frechet(a,b):
    # Exact empirical-covariance Bures trace via low-rank factors. Avoid 2048x2048 sqrtm.
    a,b = np.asarray(a,np.float64),np.asarray(b,np.float64)
    am,bm = a.mean(0),b.mean(0)
    ac = (a-am)/np.sqrt(len(a)-1)
    bc = (b-bm)/np.sqrt(len(b)-1)
    ans = np.square(am-bm).sum()+np.square(ac).sum()+np.square(bc).sum()-2*np.linalg.svd(ac@bc.T,compute_uv=False).sum()
    if ans < -1e-6:
        raise ValueError('Negative Frechet distance')
    return float(max(ans,0))

def kid(a,b):
    d=a.shape[1]
    aa=(a@a.T/d+1)**3;bb=(b@b.T/d+1)**3;ab=(a@b.T/d+1)**3
    return float((aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))+(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))-2*ab.mean())

def prdc(r,f,k=5):
    rr=cdist(r,r);ff=cdist(f,f);rf=cdist(r,f)
    rad_r=np.partition(rr,k,axis=1)[:,k];rad_f=np.partition(ff,k,axis=1)[:,k]
    return {'precision':float((rf<=rad_r[:,None]).any(0).mean()),
            'recall':float((rf<=rad_f[None,:]).any(1).mean()),
            'density':float((rf<=rad_r[:,None]).sum(0).mean()/k),
            'coverage':float((rf.min(1)<=rad_r).mean())}

def sid(x,y):
    x=np.maximum(np.asarray(x,np.float64),1e-8);y=np.maximum(np.asarray(y,np.float64),1e-8)
    p=x/x.sum(-1,keepdims=True);q=y/y.sum(-1,keepdims=True)
    return ((p-q)*np.log(p/q)).sum(-1)

def paired(x,y):
    x,y=x.astype(np.float64),y.astype(np.float64)
    e=x-y;mse=np.square(e).mean();bmse=np.square(e).mean((0,1))
    norm=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    valid=norm>1e-12
    angle=np.rad2deg(np.arccos(np.clip((x*y).sum(-1)[valid]/norm[valid],-1,1)))
    return {'PSNR_global_dB':float(-10*np.log10(max(mse,1e-16))),
            'MPSNR_data_range1_dB':float((-10*np.log10(np.maximum(bmse,1e-16))).mean()),
            'rRMSE':float(np.sqrt(mse)),'rSAD_deg':float(angle.mean()),
            'paired_SID_natural_log':float(sid(x,y)[valid].mean()),
            'valid_spectral_pixels':int(valid.sum())}

@torch.no_grad()
def inception(net,rgb,device):
    # Equivalent to fixed-band uint8 PNG -> [0,1], with no per-image stretch.
    x=(np.clip(rgb,0,1)*255).astype(np.uint8)
    out=[]
    for i in range(0,len(x),8):
        a=torch.from_numpy(x[i:i+8].transpose(0,3,1,2).copy()).to(device).float()/255
        out.append(net(a)[0].flatten(1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)

def gallery(rgbs,dev):
    names=['base','unmix_style','p46']
    labels={'base':'Two-stage base','unmix_style':'Local direct 5A','p46':'P46 pyramid'}
    for page in range(8):
        fig,ax=plt.subplots(4,8,figsize=(14,7.1),layout='constrained')
        for col in range(8):
            idx=page*8+col
            ref=idx%len(dev)
            ax[0,col].imshow(dev[ref],interpolation='nearest');ax[0,col].set_title(f'Dev {ref:02d} (unpaired)',fontsize=8)
            for row,name in enumerate(names,1):
                ax[row,col].imshow(rgbs[name][idx],interpolation='nearest')
                ax[row,col].set_title(f'{labels[name]} / {idx:02d}',fontsize=7)
        for a in ax.flat:a.set_axis_off()
        fig.suptitle('Fixed sample order; base/P46 paired; direct 5A and real references unpaired\nFalse colour bands [85,50,18], fixed [0,1], no contrast enhancement',fontsize=10)
        fig.savefig(O/f'all_samples_{page+1}.png',dpi=190)
        if page==0:fig.savefig(O/'generation_comparison_first8.pdf')
        plt.close(fig)

def main():
    started=time.perf_counter();torch.set_num_threads(4)
    bind=json.loads((O/'input_and_evaluator_binding.json').read_text(encoding='utf-8'))
    paths={k:Path(v['path']) for k,v in bind['inputs'].items()}
    for k,p in paths.items():assert sha(p)==bind['inputs'][k]['sha256'],k
    assert sha(bind['weights_path'])==bind['weights_sha256']
    coord=json.loads(paths['coordinate_manifest'].read_text(encoding='utf-8'))
    assert len(coord['train_coordinates'])==805 and len(coord['development_coordinates'])==36
    assert all(c+128<=1664 for r,c in coord['train_coordinates'])
    assert all(1664<=c and c+128<=1920 for r,c in coord['development_coordinates'])
    protocol={'status':'fixed_before_new_metric_computation','purpose':'retrospective common evaluation; no model selection',
      'generated_n_per_method':64,'reference_n':36,'reference_independent_parent_blocks':9,
      'input_binding_sha256':sha(O/'input_and_evaluator_binding.json'),
      'methods':['paired cached frozen two-stage base','cached local direct 5A DDPM','paired cached P46'],
      'decoder':'same train-only five-endmember linear decoder; strict tangent projection for archived 4D latents',
      'FID':'pytorch-fid 0.3.0 pretrained Inception pool3 2048; fixed falsecolour bands [85,50,18], uint8 truncation, default resize299 and normalize[-1,1]; not the verified original UnmixDiff protocol',
      'PRDC':'Euclidean Inception2048 features, k=5, inclusive <= radii; not identical to unverified paper implementation',
      'HSI_Frechet':'train805-only whitened PCA16 of pooled16 falsecolour+128band means+mean gradient; separate from FID',
      'paired_reconstruction':'same development image versus stored 4D encoding + strict shared 5E decode; global PSNR range1, rRMSE, rSAD degrees; additionally MPSNR range1 and normalized natural-log SID eps1e-8',
      'generation_SID':'nearest of 36 real image-mean spectra by L2, then normalized natural-log SID; descriptive, not paired reconstruction or original-paper metric',
      'figures':'all64 fixed-order samples, base/P46 paired, UnmixDiff-style samples and references unpaired; mean-spectrum curves show bands, not wavelength or calibrated reflectance',
      'limitations':['n64 versus n36 is small and reference has only nine independent blocks','single training chain','archives are float16: retrospective redecoding need not be bitwise identical','new RGB FID protocol is not cross-paper comparable','spatial test previously accessed historically but no test pixels accessed by this analysis','local baseline shares fixed5E and is not official UnmixDiff UAE reproduction'],
      'no_training_or_new_sampling':True,'sealed_test_pixels_accessed':False,'script_sha256':sha(Path(__file__))}
    write('evaluation_protocol.json',protocol)
    assert not (O/'complete.json').exists(),'Do not overwrite completed evaluation'
    rng=np.random.default_rng(1);a=rng.normal(size=(40,12));b=rng.normal(size=(31,12))
    cov_a,cov_b=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    scipy_ref=float(np.square(a.mean(0)-b.mean(0)).sum()+np.trace(cov_a+cov_b-2*sqrtm(cov_a@cov_b)).real)
    assert abs(frechet(a,b)-scipy_ref)<1e-9
    assert frechet(a,a)<1e-9 and np.max(sid(a*a,a*a))==0
    write('implementation_checks.json',{'low_rank_FID_vs_scipy_abs_error':abs(frechet(a,b)-scipy_ref),'identical_feature_FID':frechet(a,a),'identical_spectrum_SID':0,'checks_passed':True})
    t=torch.load(paths['target'],map_location='cpu',weights_only=True,mmap=True)
    samples=torch.load(paths['base_and_p46'],map_location='cpu',weights_only=True,mmap=True)
    direct=torch.load(paths['local_unmixdiff_style'],map_location='cpu',weights_only=True,mmap=True)['strict_abundance5']
    assert len(samples['base_z'])==len(samples['graft_z'])==len(direct)==64
    src=json.loads((H/'chikusei_5e_representation_protocol_20260930.json').read_text(encoding='utf-8'))
    scene=np.load(src['source_scene'],mmap_mode='r')
    low=t['spectral_low'].numpy();span=np.maximum((t['spectral_high']-t['spectral_low']).numpy(),1e-6)
    e=t['endmembers5'].float()
    train_f=[];dev_f=[];dev_rgb=[];dev_means=[];recon=[]
    for split,points in [('train',coord['train_coordinates']),('development',coord['development_coordinates'])]:
        for i,(r,c) in enumerate(points):
            cube=np.clip((np.asarray(scene[r:r+128,c:c+128],np.float32)-low)/span,0,1)
            f,_=descriptors(cube[None]);(train_f if split=='train' else dev_f).append(f[0])
            if split=='development':
                dev_rgb.append(cube[...,[85,50,18]]);dev_means.append(cube.mean((0,1)))
                aa=abundance(t['development_z4'][i:i+1],t)
                rebuilt=(aa@e)[0].numpy().clip(0,1)
                recon.append({'index':i,'coordinate':[r,c],**paired(cube,rebuilt)})
        write('status.json',{'stage':split+'_reference_complete','count':len(points)})
    train_f=np.stack(train_f);dev_f=np.stack(dev_f);dev_rgb=np.stack(dev_rgb);dev_means=np.stack(dev_means)
    pca=PCA(n_components=16,svd_solver='randomized',random_state=0).fit(train_f)
    pscale=np.sqrt(np.maximum(pca.explained_variance_,1e-6));real_hsi=pca.transform(dev_f)/pscale
    torch.hub.set_dir(str(O/'evaluator_cache'))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=InceptionV3([3]).eval().to(device)
    real_inc=inception(net,dev_rgb,device)
    outputs={};rgbs={};means={};features={'real_inception':real_inc,'real_hsi':real_hsi}
    for name,z in [('base',samples['base_z']),('unmix_style',direct),('p46',samples['graft_z'])]:
        gf=[];rgb=[];sm=[];edges=[];phys=[]
        with torch.no_grad():
            for i in range(0,64,4):
                aa=z[i:i+4].float().permute(0,2,3,1) if name=='unmix_style' else abundance(z[i:i+4],t)
                before=aa@e;cubes=before.clamp(0,1).numpy()
                f,ed=descriptors(cubes);gf.append(f);edges.extend(ed.tolist());rgb.append(cubes[...,[85,50,18]])
                sm.append(cubes.mean((1,2)))
                phys.append({'sum1_max_abs':float((aa.sum(-1)-1).abs().max()),'negative':int((aa<-1e-6).sum()),'above_one':int((aa>1+1e-6).sum()),'preclamp_spectrum_outside':int(((before<-1e-6)|(before>1+1e-6)).sum())})
        rgbs[name]=np.concatenate(rgb);means[name]=np.concatenate(sm)
        fi=inception(net,rgbs[name],device);fh=pca.transform(np.concatenate(gf))/pscale
        near=np.argmin(cdist(means[name],dev_means),axis=1)
        gen_sid=sid(means[name],dev_means[near])
        outputs[name]={'FID_falsecolour_Inception2048':frechet(real_inc,fi),'Inception_PRDC':prdc(real_inc,fi),
          'HSI_Frechet_PCA16':frechet(real_hsi,fh),'KID_PCA16':kid(real_hsi,fh),'HSI_PRDC':prdc(real_hsi,fh),
          'spectral_mean_L1':float(np.abs(means[name].mean(0)-dev_means.mean(0)).mean()),
          'NN_mean_spectrum_SID':{'mean':float(gen_sid.mean()),'median':float(np.median(gen_sid)),'values':gen_sid.tolist(),'nearest_dev_indices':near.tolist()},
          'edge_mean':float(np.mean(edges)),'archive_physical':{'sum1_max_abs':max(x['sum1_max_abs'] for x in phys),'negative':sum(x['negative'] for x in phys),'above_one':sum(x['above_one'] for x in phys),'preclamp_spectrum_outside':sum(x['preclamp_spectrum_outside'] for x in phys)},
          'samples':64}
        features[name+'_inception']=fi;features[name+'_hsi']=fh
        write('status.json',{'stage':name+'_metrics_complete','elapsed_seconds':time.perf_counter()-started})
    aggregate={k:float(np.mean([row[k] for row in recon])) for k in recon[0] if k not in ['index','coordinate','valid_spectral_pixels']}
    write('paired_shared_decoder_reconstruction.json',{'method':'Common strict5E decoder on archived development4D encoding; shared by all three methods, not an independently trained official UAE','n':36,'independent_parent_blocks':9,'mean_per_image':aggregate,'per_image':recon,'sealed_test_pixels_accessed':False})
    np.savez_compressed(O/'fixed_features_and_mean_spectra.npz',**features,dev_mean_spectra=dev_means,**{k+'_mean_spectra':v for k,v in means.items()})
    gallery(rgbs,dev_rgb)
    plt.rcParams.update({'font.size':10})
    fig,ax=plt.subplots(figsize=(7.2,3.6),layout='constrained')
    for label,arr,color in [('Real development',dev_means,'black'),('Frozen base',means['base'],'#0072B2'),('Local UnmixDiff-style',means['unmix_style'],'#D55E00'),('P46',means['p46'],'#009E73')]:
        ax.plot(np.arange(128),arr.mean(0),label=label,color=color,lw=1.6)
    ax.set(xlabel='Spectral band index (0-127)',ylabel='Train-normalized mean intensity',title='Unpaired whole-image spectral means; not pixel reconstruction')
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2)
    fig.savefig(O/'mean_spectrum_comparison.png',dpi=300);fig.savefig(O/'mean_spectrum_comparison.pdf');plt.close(fig)
    fields=['method','FID_falsecolour_Inception2048','Precision_Inception_k5','Recall_Inception_k5','HSI_Frechet_PCA16','KID_PCA16','spectral_mean_L1','NN_mean_spectrum_SID']
    with (O/'generation_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for name,x in outputs.items():
            w.writerow({'method':name,'FID_falsecolour_Inception2048':x['FID_falsecolour_Inception2048'],'Precision_Inception_k5':x['Inception_PRDC']['precision'],'Recall_Inception_k5':x['Inception_PRDC']['recall'],'HSI_Frechet_PCA16':x['HSI_Frechet_PCA16'],'KID_PCA16':x['KID_PCA16'],'spectral_mean_L1':x['spectral_mean_L1'],'NN_mean_spectrum_SID':x['NN_mean_spectrum_SID']['mean']})
    result={'status':'complete','protocol_sha256':sha(O/'evaluation_protocol.json'),'methods':outputs,'shared_decoder_reconstruction':aggregate,'elapsed_seconds':time.perf_counter()-started,'test_pixels_accessed':False,'no_new_training_or_sampling':True,'promotion_decision':'none; retrospective descriptive evaluation only','claim_boundary':protocol['limitations']}
    write('complete.json',result)
    report=['# UnmixDiff式评价结构：本地统一补算','', '这是固定旧样本的追溯性开发评价，不是官方UnmixDiff复现或新的盲测；不修改模型、检查点或原门槛。','', '| 方法 | 伪彩色Inception FID↓ | Precision↑ | Recall↑ | HSI-Fréchet↓ | KID↓ | 光谱均值L1↓ | 最近邻图均值光谱SID↓ |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,x in outputs.items():
        report.append(f"| {name} | {x['FID_falsecolour_Inception2048']:.4f} | {x['Inception_PRDC']['precision']:.4f} | {x['Inception_PRDC']['recall']:.4f} | {x['HSI_Frechet_PCA16']:.4f} | {x['KID_PCA16']:.4f} | {x['spectral_mean_L1']:.5f} | {x['NN_mean_spectrum_SID']['mean']:.5f} |")
    report+=['','FID/Precision/Recall均使用同一个固定Inception2048评价器；HSI列使用805训练图拟合的PCA16，不能混成同一指标。36开发图只有9独立父块，FID样本少，不作显著性或跨论文数值排名。基线/P46同源配对；直接5A对照使用旧独立采样种子。','', '## 配对重建：公共五端元解码器','']
    report += [f'- {k}: {v:.6f}' for k,v in aggregate.items()]
    report+=['','这些指标来自真实开发图与其编码后重建；不是纯噪声生成图的PSNR。三个方法共用该端元表示，所以不能伪造三个不同解码器的重建成绩。','', '## 展示与边界','', 'all_samples_1.png至8共全部64固定索引，真实参考不配对；第一张图对应固定0至7，未按好看程度选择。均值光谱以波段索引作横轴，不声称已校准反射率。最近邻SID仅针对图均值光谱，不是逐像素对应SID。','', '半精度样本存档重解码有量化差异，特别是直接5A丰度和为一会出现半精度误差；不据此改写原全精度物理门槛结果。','', '评价器来源：https://github.com/mseitzer/pytorch-fid ，固定版本0.3.0及权重哈希见input_and_evaluator_binding.json。']
    (O/'统一评价结果与口径.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps({'status':'complete','methods':{k:{'FID':v['FID_falsecolour_Inception2048'],'PRDC':v['Inception_PRDC'],'HSI_Frechet':v['HSI_Frechet_PCA16'],'NN_mean_SID':v['NN_mean_spectrum_SID']['mean']} for k,v in outputs.items()},'reconstruction':aggregate,'seconds':result['elapsed_seconds']},indent=2))

if __name__=='__main__':
    try:main()
    except Exception:
        O.mkdir(exist_ok=True);write('failure.json',{'error':traceback.format_exc()});raise
