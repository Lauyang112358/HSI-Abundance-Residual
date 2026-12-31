"""Independent CPU verification of the existing N8 table, not a new experiment."""
from pathlib import Path
import json, hashlib, time, importlib.util, csv
import numpy as np
import torch
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

R=Path(__file__).resolve().parents[1]
B=R/'outputs/P46_PaviaCentre多模型对比_20261029'
O=R/'outputs/P46_Pavia指标独立复核_20261029'
H=Path('assets/projects/2026-09-09/gmail-plugin-gmail-openai-curated-remote-2/hsi_stage_audit')
def save(n,v): (O/n).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read(p): return json.loads(p.read_text(encoding='utf8'))
def load(p): return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def descriptor(x):
    rgb=x[:,:,[85,50,18]];g=rgb.mean(-1)
    edge=np.hypot(g[1:,:-1]-g[:-1,:-1],g[:-1,1:]-g[:-1,:-1]).mean()
    return np.concatenate((rgb.reshape(16,8,16,8,3).mean((1,3)).ravel(),x.mean((0,1)),[float(edge)]))
def independent(a,b):
    # FD via symmetric PSD square roots, independent of the original sqrtm(A@B).
    ca=np.cov(a,rowvar=False); cb=np.cov(b,rowvar=False)
    w,v=np.linalg.eigh(ca); root=(v*np.sqrt(np.maximum(w,0)))@v.T
    middle=root@cb@root
    fd=float(np.square(a.mean(0)-b.mean(0)).sum()+np.trace(ca)+np.trace(cb)-2*np.sqrt(np.maximum(np.linalg.eigvalsh((middle+middle.T)/2),0)).sum())
    aa=(a@a.T/16+1)**3;bb=(b@b.T/16+1)**3;ab=(a@b.T/16+1)**3
    mmd=float(aa[~np.eye(len(a),dtype=bool)].mean()+bb[~np.eye(len(b),dtype=bool)].mean()-2*ab.mean())
    rr=cdist(a,a);ff=cdist(b,b);rf=cdist(a,b)
    np.fill_diagonal(rr,np.inf);np.fill_diagonal(ff,np.inf)
    rad_a=np.sort(rr,axis=1)[:,4];rad_b=np.sort(ff,axis=1)[:,4]
    hit_a=rf<=rad_a[:,None];hit_b=rf<=rad_b[None,:]
    counts={'precision_hits':int(hit_a.any(0).sum()),'precision_denominator':len(b),'recall_hits':int(hit_b.any(1).sum()),'recall_denominator':len(a),'density_total_hits':int(hit_a.sum()),'density_denominator':5*len(b),'coverage_hits':int((rf.min(1)<=rad_a).sum()),'coverage_denominator':len(a),'real_radius_min_max':[float(rad_a.min()),float(rad_a.max())],'fake_radius_min_max':[float(rad_b.min()),float(rad_b.max())],'real_covariance_rank':int(np.linalg.matrix_rank(ca)),'fake_covariance_rank':int(np.linalg.matrix_rank(cb))}
    return {'HSI_FD':fd,'MMD2':mmd,'precision':float(hit_a.any(0).mean()),'recall':float(hit_b.any(1).mean()),'density':float(hit_a.sum()/len(b)/5),'coverage':float((rf.min(1)<=rad_a).mean())},counts
def prepare():
    O.mkdir(exist_ok=True)
    assert not (O/'prelaunch_review.json').exists()
    review={'decision':'PASS_TO_PREFLIGHT','question':'Audit suspected artificial/repeated table values and equivalence with manuscript, not model improvement. Hypotheses: copy error, wrong reference/cohort, metric implementation error, or small-N neighborhood saturation. Counterexample: raw recomputation agrees but design is not main-paper-equivalent.', 'history_dedup':{'exact_prior':'paper_comparison8_20261029 computed 3 cohorts and copied 4 scores; read source/protocol/results. Original Pavia64 completed; no repeat of its scoring or visual review.','historical_source':'Read historical chikusei_strict_n64_confirm.py descriptors/score_features and chikusei_two_stage_n64_review.py kid/frechet/prdc; current helper extracts them.','difference':'All seven raw N8 cohorts independently recomputed, original raw-reference features regenerated, independent PSD FD and count-based PRDC implementation; explicit current user audit request. No previous completed audit at this output.','unrelated':'P81/P82/P146/P148/P168, tail, full4D/RGB, persistent layout, Oct11 rollout/Oct12 replay/S2/S4 do not change the arithmetic question; no mechanism proposal or neural rerun.'},'code_audit':'raw native102 HSI or fixed9-endmember decoding -> clip01 -> 3band16x16 means +102 spectral means +edge -> train-only PCA16 whitening ->dev10 FD/cubic unbiased MMD/k5 PRDC/Spec. No D4 or gradients/NN/schedule/recovery changes. Read manuscript: N64, dev36, train805,128bands descriptor897 vs current N8/dev10/train323/102bands descriptor871.','design':{'cohorts':'exact frozen old table cohorts, IFADiff0..3+8..11, all others0..7','budget_seconds':180,'CPU_only':True,'stop':'Stop nonfinite, shape/input/hash mismatch or unexplained metric disagreement; do not tune k/features/seed to improve ranking. No new sampling.','expected_output':'full precision numbers, old-versus-recomputed differences, source hashes, neighborhood integer counts, reference/cache and normalization checks, equivalence report'},'launch':'CPU shape/hash preflight only; training not applicable or authorized by this audit'}
    save('prelaunch_review.json',review)
    (O/'six_item_review.txt').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf8')
    save('protocol.json',{'runner_sha256':sha(__file__),'old_table_sha256':sha(B/'paper_comparison8_20261029/table_scores.json'),'reference_cache_sha256':sha(B/'comparison_reference_features.npz'),'independent_FD_tolerance':1e-5,'other_tolerance':1e-6,'n':8,'k':5,'development_n':10,'no_changes_to_original_assets':True})
def run():
    started=time.time();torch.set_num_threads(2)
    p=read(O/'protocol.json');assert p['runner_sha256']==sha(__file__)
    assert not (O/'complete.json').exists()
    assert sha(B/'paper_comparison8_20261029/table_scores.json')==p['old_table_sha256']
    refs=dict(np.load(B/'comparison_reference_features.npz'))
    assert refs['train'].shape==(323,871) and refs['development'].shape==(10,871)
    assert all(np.isfinite(x).all() for x in refs.values())
    save('cpu_preflight.json',{'status':'PASS_CPU_ONLY','reference_shapes':{k:list(v.shape) for k,v in refs.items()},'GPU_initialized':torch.cuda.is_initialized()})
    inputs={};raw_features={};raw_means={};shard_mismatch=0.
    targets=R/'outputs/P46_PaviaCentre第二数据集审查_20261018/native9_preflight/targets.pt';d=load(targets);inputs[str(targets)]=sha(targets)
    cube=loadmat(R/'work/pavia_download/Pavia.mat')['pavia'];split=read(R/'outputs/PaviaCentre/split.json')
    low=d['low'].numpy();span=np.maximum(d['high'].numpy()-low,1e-6)
    for part in ['train','development']:
        feats=[];means=[]
        for y,x in split['coordinates'][part]:
            c=np.clip((cube[y:y+128,x:x+128].astype('float32')-low)/span,0,1);feats.append(descriptor(c));means.append(c.mean((0,1)))
        raw_features[part]=np.stack(feats);raw_means[part]=np.mean(means,0)
    # Validate the baseline training shards match the raw training normalization.
    shard_features=[]
    for f in read(B/'train102_manifest.json')['shards']:
        for c in load(B/f)['cubes01']:shard_features.append(descriptor(c.permute(1,2,0).numpy()))
    cache_diffs={part:float(np.max(np.abs(raw_features[part]-refs[part]))) for part in ['train','development']}
    cache_diffs['mean_spectrum']=float(np.max(np.abs(raw_means['development']-refs['mean_spectrum'])))
    cache_diffs['training_shards_vs_raw']=float(np.max(np.abs(np.stack(shard_features)-raw_features['train'])))
    assert max(cache_diffs.values())<1e-6,cache_diffs
    del cube
    features={};spec_errors={};raw_stats={};tensor_hashes={}
    names=['DCGAN','DDPM','UnmixDiff','LDM','IFADiff','HSIGene','Ours']
    for name in names:
        if name=='Ours':
            f=R/'outputs/P46_PaviaCentre正式跨数据集_20261019/samples_00.pt';inputs[str(f)]=sha(f)
            raw=torch.einsum('kb,nkhw->nbhw',d['endmembers'],load(f)['full'])
        else:
            paths=[B/'models'/('UnmixDiff-adapted' if name=='UnmixDiff' else name)/f'pilot_{i:02}.pt' for i in range(8)]
            if name=='IFADiff':paths=paths[:4]+[B/'models/IFADiff_new4_20261029'/f'sample_{i:02}.pt' for i in range(8,12)]
            raw=torch.cat([load(f)['raw_hsi'] for f in paths]);inputs.update({str(f):sha(f) for f in paths})
        assert raw.shape==(8,102,128,128) and torch.isfinite(raw).all(),name
        tensor_hashes[name]=[hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest() for a in raw]
        raw_stats[name]={'min':float(raw.min()),'max':float(raw.max()),'clipped_fraction':float(((raw<0)|(raw>1)).float().mean()),'unique_samples':len(set(tensor_hashes[name]))}
        cubes=raw.clamp(0,1).permute(0,2,3,1).numpy()
        features[name]=np.stack([descriptor(c) for c in cubes])
        spec_errors[name]=float(np.abs(np.mean([c.mean((0,1)) for c in cubes],0)-refs['mean_spectrum']).mean())
    pca=PCA(n_components=16,svd_solver='randomized',random_state=0).fit(refs['train'])
    scale=np.sqrt(np.maximum(pca.explained_variance_,1e-6));a=pca.transform(refs['development'])/scale
    old=read(B/'paper_comparison8_20261029/table_scores.json')['scores'];results={};counts={};diffs={}
    for name in names:
        results[name],counts[name]=independent(a,pca.transform(features[name])/scale)
        results[name]['mean_spectrum_L1']=spec_errors[name]
        diffs[name]={k:float(results[name][k]-old[name][k]) for k in results[name]}
    np.savez(O/'verified_features.npz',reference=a,**{n:pca.transform(f)/scale for n,f in features.items()})
    save('raw_inputs_sha256.json',inputs);save('tensor_hashes.json',tensor_hashes)
    save('independent_scores.json',results);save('neighborhood_counts.json',counts)
    save('old_table_differences.json',diffs);save('raw_data_checks.json',{'reference_cache_differences':cache_diffs,'generated':raw_stats,'cross_model_exact_duplicates':[(a,b) for i,a in enumerate(names) for b in names[i+1:] if set(tensor_hashes[a]) & set(tensor_hashes[b]) ]})
    agree=all(abs(v)<(1e-5 if k=='HSI_FD' else 1e-6) for dd in diffs.values() for k,v in dd.items())
    save('complete.json',{'status':'COMPLETE_MATCH' if agree else 'STOP_DISAGREEMENT','all_49_metrics_agree':agree,'max_absolute_difference':max(abs(v) for dd in diffs.values() for v in dd.values()),'elapsed_seconds':time.time()-started,'no_GPU_initialized':not torch.cuda.is_initialized(),'same_formula_family_as_paper':True,'same_sample_size_as_paper':False,'old_assets_changed':False,'pilot_only':True})
    print(json.dumps({'agree':agree,'differences':diffs,'counts':counts,'raw_stats':raw_stats,'cache_diffs':cache_diffs,'seconds':time.time()-started},ensure_ascii=False))
if __name__=='__main__':
    import sys
    {'prepare':prepare,'run':run}[sys.argv[1]]()
