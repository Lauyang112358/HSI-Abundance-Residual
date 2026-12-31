"""Own author UAE decode; frozen common full-band development evaluation."""
import argparse, gc, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
import unmixdiff_adm_stage as T

H=T.H; OUT=T.BASE/'unmixdiff_adm_n64_review'; PRE=T.BASE/'unmixdiff_adm_sampling_preflight'
sys.path.insert(0,str(T.BASE/'evaluation_runtime'));sys.path.insert(0,str(H))
import run_unmix_aligned_evaluation_20261007 as E
def write(root,name,value):return T.write(root,name,value)
def own_decoder():
    weight=torch.load(T.UAE/'uae_epoch40.pt',map_location='cpu',weights_only=True)['state_dict']['decoderlayer.weight']
    return (weight-weight.min())/(weight.max()-weight.min())
def preflight():
    if PRE.exists():raise FileExistsError('Existing sampling preflight')
    PRE.mkdir();T.inputs();T.setup(10081002);dm=T.build(initialize=False).eval()
    weight=own_decoder().cuda();started=time.perf_counter()
    x=torch.randn((1,5,128,128),device='cuda')
    with torch.no_grad():
        for t in range(1999,-1,-1):
            x=dm.p_sample(x,t)
            if t%100==0 and not torch.isfinite(x).all():raise RuntimeError('Nonfinite unconditional sampling interface')
        a=(x+1)/2;cube=torch.nn.functional.conv2d(a,weight)
    assert list(cube.shape)==[1,128,128,128] and torch.isfinite(cube).all()
    # Exact native author conv decode equals explicit learned-E multiplication.
    direct=torch.einsum('bk,nkhw->nbhw',weight[:,:,0,0],a)
    error=float((cube-direct).abs().max());assert error<=1e-5
    write(PRE,'complete.json',{'status':'passed_discarded_untrained_sampling','steps':2000,'noise_only':True,'shape':list(cube.shape),
        'own_UAE_decoder_vs_linear_decode_error':error,'sampling_seconds':time.perf_counter()-started,
        'quality_interpretation':'none; untrained random ADM, output not saved or used for ranking','test_accessed':False,'script_sha256':T.sha(__file__)})
    print(json.dumps({'sampling_preflight':'passed','seconds':time.perf_counter()-started}),flush=True)

def real_setup():
    target=torch.load(H/'chikusei_4d_targets_batched_20260930/targets.pt',map_location='cpu',weights_only=True,mmap=True)
    coords=json.loads((H/'chikusei_128_coordinates_20260930.json').read_text())
    assert len(coords['train_coordinates'])==805 and len(coords['development_coordinates'])==36
    scene=np.load(json.loads((H/'chikusei_5e_representation_protocol_20260930.json').read_text())['source_scene'],mmap_mode='r')
    low=target['spectral_low'].numpy();span=np.maximum((target['spectral_high']-target['spectral_low']).numpy(),1e-6)
    def cube(point):
        r,c=point;return np.clip((np.array(scene[r:r+128,c:c+128],dtype=np.float32)-low)/span,0,1)
    train_f=[];dev_f=[];dev_means=[];dev_rgb=[];dev_cubes=[]
    for split,points in (('train',coords['train_coordinates']),('development',coords['development_coordinates'])):
        for r,c in points:
            assert c+128<=1664 if split=='train' else 1664<=c and c+128<=1920
            x=cube((r,c));f,_=E.descriptors(x[None]);(train_f if split=='train' else dev_f).append(f[0])
            if split=='development':dev_means.append(x.mean((0,1)));dev_rgb.append(x[..., [85,50,18]]);dev_cubes.append(x)
    pca=PCA(n_components=16,svd_solver='randomized',random_state=0).fit(np.stack(train_f))
    scale=np.sqrt(np.maximum(pca.explained_variance_,1e-6));real_hsi=pca.transform(np.stack(dev_f))/scale
    cache=np.load(H/'unmix_aligned_evaluation_20261007/fixed_features_and_mean_spectra.npz')
    error=float(np.abs(real_hsi-cache['real_hsi']).max());assert error<1e-4,error
    return coords,cube,pca,scale,real_hsi,np.stack(dev_means),np.stack(dev_rgb),np.stack(dev_cubes),error

def copy_audit(coords,reader,query):
    # Full128-band HSI distance, rather than comparing incompatible abundance bases.
    q=torch.from_numpy(query).cuda().flatten(1);qnorm=q.square().sum(1)
    result=torch.full((len(q),),float('inf'),device='cuda');index=torch.full((len(q),),-1,device='cuda',dtype=torch.long);variant=['']*len(q)
    for start in range(0,len(coords['train_coordinates']),8):
        bank=torch.from_numpy(np.stack([reader(p) for p in coords['train_coordinates'][start:start+8]])).cuda()
        for rotation in range(4):
            rotated=torch.rot90(bank,rotation,(1,2))
            for flip in (False,True):
                block=(rotated.flip(2) if flip else rotated).flatten(1)
                dist=(qnorm[:,None]+block.square().sum(1)[None,:]-2*q@block.T)/q.shape[1]
                vals,ids=dist.min(1);mask=vals<result
                for j in torch.nonzero(mask).flatten().tolist():variant[j]=f'rot{rotation}_flip{int(flip)}'
                result=torch.where(mask,vals,result);index=torch.where(mask,start+ids,index)
    return result.clamp_min(0).cpu().tolist(),index.cpu().tolist(),variant

def gallery(page,generated,refs):
    board=Image.new('RGB',(8*128,2*154),'white');draw=ImageDraw.Draw(board)
    for row,(label,images) in enumerate((('Real dev (unpaired)',refs),('Author UnmixDiff',generated))):
        for j,rgb in enumerate(images):
            draw.text((128*j+2,154*row+3),f'{label} {page*8+j:02d}',fill='black')
            board.paste(Image.fromarray((np.clip(rgb,0,1)*255).astype('uint8')),(128*j,154*row+24))
    board.save(OUT/f'all_samples_{page+1}.png')

def run():
    p=T.verify();assert json.loads((PRE/'complete.json').read_text())['status']=='passed_discarded_untrained_sampling'
    training=json.loads((T.OUT/'complete.json').read_text());endpoint=T.OUT/'endpoint.pt'
    assert T.sha(endpoint)==training['endpoint_sha256'] and training['step']==12800
    if OUT.exists():raise FileExistsError('Review already started; no duplicate')
    OUT.mkdir();started=time.time();T.setup(10864000)
    write(OUT,'runtime.json',{'pid':os.getpid(),'started_unix':started,'python':sys.executable,'test_accessed':False})
    write(OUT,'endpoint_binding.json',{'checkpoint_sha256':T.sha(endpoint),'protocol_sha256':T.sha(T.P),'bound_before_sampling':True,'test_accessed':False})
    dm=T.build(initialize=False);saved=torch.load(endpoint,map_location='cpu',weights_only=False,mmap=True)
    assert saved['protocol_sha256']==T.sha(T.P);dm.load_state_dict(saved['model']);del saved;dm.eval()
    weight=own_decoder().cuda();arrays=[];native=[];times=[]
    with torch.no_grad():
        for batch in range(8):
            torch.manual_seed(p['n64_review']['sample_seed_first_batch']+batch)
            x=torch.randn((8,5,128,128),device='cuda');begin=time.perf_counter()
            for t in range(1999,-1,-1):
                x=dm.p_sample(x,t)
                if t%400==0:
                    if not torch.isfinite(x).all():raise RuntimeError('Nonfinite sampled abundance')
                    write(OUT,'status.json',{'stage':'sampling','batch':batch+1,'reverse_t':t,'elapsed_seconds':time.time()-started})
            a=(x+1)/2;cube=torch.nn.functional.conv2d(a,weight);torch.cuda.synchronize();times.append(time.perf_counter()-begin)
            if not torch.isfinite(cube).all():raise RuntimeError('Nonfinite own decoded cube')
            native.append({'abundance_sum1_mean_abs':float((a.sum(1)-1).abs().mean()),'abundance_min':float(a.min()),'abundance_max':float(a.max()),
                'cube_min':float(cube.min()),'cube_max':float(cube.max()),'cube_clipping_fraction':float(((cube<0)|(cube>1)).float().mean())})
            torch.save({'normalized_abundance':x.cpu(),'native_abundance':a.cpu(),'own_decoder_weights':weight.cpu(),
                'sample_ids':list(range(batch*8,batch*8+8)),'endpoint_sha256':training['endpoint_sha256']},OUT/f'samples_batch{batch}.pt')
            arrays.append(cube.clamp(0,1).permute(0,2,3,1).cpu().numpy())
    cubes=np.concatenate(arrays);del arrays,dm,x,a,cube,weight;gc.collect();torch.cuda.empty_cache()
    coords,reader,pca,scale,rhsi,rspec,rrgb,real_cubes,feature_error=real_setup()
    binding=json.loads((H/'unmix_aligned_evaluation_20261007/input_and_evaluator_binding.json').read_text())
    torch.hub.set_dir(str(H/'unmix_aligned_evaluation_20261007/evaluator_cache'))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=True
    net=E.InceptionV3([3]).cuda().eval();fi=E.inception(net,cubes[..., [85,50,18]],'cuda');del net;torch.cuda.empty_cache()
    cache=np.load(H/'unmix_aligned_evaluation_20261007/fixed_features_and_mean_spectra.npz');rinc=cache['real_inception']
    f,edge=E.descriptors(cubes);fh=pca.transform(f)/scale;spec=cubes.mean((1,2));near=np.argmin(cdist(spec,rspec),axis=1)
    nn_sid=E.sid(spec,rspec[near]);scores={'FID_falsecolour_Inception2048':E.frechet(rinc,fi),'Inception_PRDC':E.prdc(rinc,fi),
        'HSI_Frechet_PCA16':E.frechet(rhsi,fh),'KID_PCA16':E.kid(rhsi,fh),'HSI_PRDC':E.prdc(rhsi,fh),
        'spectral_mean_L1':float(np.abs(spec.mean(0)-rspec.mean(0)).mean()),'NN_mean_spectrum_SID':float(nn_sid.mean()),'edge_mean':float(edge.mean())}
    for page in range(8):gallery(page,cubes[page*8:page*8+8,...,[85,50,18]],rrgb[np.arange(page*8,page*8+8)%36])
    write(OUT,'status.json',{'stage':'full805xD4_HSI_copy_diagnostic','elapsed_seconds':time.time()-started})
    distances,idx,d4=copy_audit(coords,reader,np.concatenate([cubes,real_cubes]));cutoff=.5*float(np.percentile(distances[64:],5))
    np.savez_compressed(OUT/'fixed_features_and_spectra.npz',inception=fi,hsi=fh,mean_spectra=spec)
    p46=json.loads((H/'unmix_aligned_evaluation_20261007/complete.json').read_text())['methods']['p46']
    result={'status':'complete_visual_review_pending','generated_n':64,'reference_n':36,'reference_parent_blocks':9,'protocol_sha256':T.sha(T.P),
        'endpoint_sha256':training['endpoint_sha256'],'method_label':p['method'],'scores':scores,'same_evaluator_cached_P46':p46,
        'reference_PCA_replay_max_error':feature_error,'native_physical':native,'sampling_seconds':sum(times),'sampling_seconds_per_image':sum(times)/64,
        'UAE_training_seconds':json.loads((T.UAE/'complete.json').read_text())['elapsed_seconds'],'ADM_training_seconds':training['elapsed_this_run_seconds'],
        'full_HSI_copy_proxy':{'train_count':805,'D4_variants':8,'generated_MSE':distances[:64],'nearest_train_index':idx[:64],'nearest_D4':d4[:64],
            'dev_MSE':distances[64:],'descriptive_threshold_half_dev_p05':cutoff,'below_threshold_generated':sum(d<cutoff for d in distances[:64])},
        'test_accessed':False,'claims':'Local budget-limited author implementation, not published all-scene scores/full convergence. Cached P46 and official ADM are unpaired. No promotion threshold or winner selected automatically.'}
    write(OUT,'complete.json',result);print(json.dumps({'stage':'complete_visual_pending','scores':scores}),flush=True)
def wait():
    marker=T.BASE/'unmixdiff_adm_review_wait_runtime.json'
    if marker.exists():raise FileExistsError('Wait orchestrator already launched')
    write(T.BASE,marker.name,{'pid':os.getpid(),'started_unix':time.time(),'test_accessed':False})
    while not (T.OUT/'complete.json').exists():
        if (T.OUT/'failure.json').exists():raise RuntimeError('ADM failure; no automatic restart')
        time.sleep(30)
    run()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['preflight','run','wait']);args=ap.parse_args()
    try:globals()[args.command]()
    except FileExistsError:raise
    except Exception:
        write(PRE if args.command=='preflight' else OUT,'failure.json',{'traceback':traceback.format_exc(),'test_accessed':False});raise
