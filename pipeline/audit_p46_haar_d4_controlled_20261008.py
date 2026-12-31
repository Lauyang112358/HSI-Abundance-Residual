"""Read-only numeric verification and measured CSV export for the frozen D4 pair."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
H=Path(__file__).resolve().parent
O=H/'p46_haar_d4_controlled_20261008'
P=H/'p46_haar_d4_controlled_protocol_20261008.json'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(name,value):
    tmp=O/(name+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False),encoding='ascii');tmp.replace(O/name)

def run():
    protocol=json.loads(P.read_text());digest=sha(P)
    assert digest=='ad8c33aef9b08e001095c8440f770233f7d0555e25b39f0dc586495b7a1e04b6'
    for file,value in protocol['source_sha256'].items():assert sha(file)==value,file
    result=json.loads((O/'complete.json').read_text());assert result['protocol_sha256']==digest
    base=torch.load(H/'p46_haar_d4_preflight_20261008/canonical_base64.pt',map_location='cpu',weights_only=True)['abundance']
    rows=[];arms={};init=[];streams=[];visits=[];parents=[]
    for arm in ['legacy','corrected']:
        root=O/arm;train=json.loads((root/'train_complete.json').read_text())
        rec=torch.load(root/'recovery.pt',map_location='cpu',weights_only=False,mmap=True)
        end=torch.load(root/'detail_endpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        assert rec['step']==end['step']==train['step']==3000
        assert rec['protocol_sha256']==end['protocol_sha256']==train['protocol_sha256']==digest
        assert sha(root/'detail_endpoint.pt')==train['endpoint_sha256']
        assert all(torch.equal(value,rec['ema'][key]) for key,value in end['ema'].items())
        assert all(torch.equal(value,rec['model'][key]) for key,value in end['model'].items())
        assert all(torch.isfinite(v).all() for group in ['model','ema'] for v in end[group].values())
        assert len(rec['optimizer']['state'])>0 and 'torch_rng' in rec and 'cuda_rng' in rec
        assert len(rec['history'])==3000 and all(np.isfinite([x['loss'],x['gradient_norm']]).all() for x in rec['history'])
        v=rec['visits'];assert v.tolist()==train['visits'] and len(v)==805 and int(v.sum())==23913 and int(v.min())==29 and int(v.max())==30
        init.append(train['initial_model_hash']);streams.append(train['randomness_sha256']);visits.append(v)
        s=json.loads((root/'sampling_complete.json').read_text());assert s['n']==64 and s['steps']==1000 and s['seeds']==[10032201+i for i in range(4)]
        sample_hashes={};image_count=0
        for batch in range(4):
            path=root/f'samples_batch{batch}.pt';sample_hashes[str(path)]=sha(path)
            a=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            assert a['seed']==10032201+batch and tuple(a['abundance'].shape)==(16,5,128,128)
            assert torch.isfinite(a['abundance']).all() and torch.isfinite(a['coefficients']).all() and torch.isfinite(a['residual64']).all()
            assert float(a['abundance'].min())>=-1e-6 and float((a['abundance'].sum(1)-1).abs().max())<=1e-6
            image_count+=len(a['abundance'])
        assert image_count==64
        f=np.load(root/'evaluation_features.npz');assert f['hsi'].shape==(64,16) and f['inception'].shape==(64,2048)
        assert all(np.isfinite(f[k]).all() for k in f.files)
        c=json.loads((root/'complete.json').read_text());assert c['reference_PCA_replay_error']<1e-4
        assert c['detail_endpoint_sha256']==train['endpoint_sha256']
        score=c['scores'];pr=score['HSI_PRDC_k5'];ip=score['Inception_PRDC_k5']
        rows.append(dict(Method='P46 detail D4 '+arm,n=64,training_updates=3000,HSI_FD=score['HSI_Frechet_PCA16'],KID_form_MMD=score['KID_form_PCA16'],
            HSI_Precision=pr['precision'],HSI_Recall=pr['recall'],HSI_Density=pr['density'],HSI_Coverage=pr['coverage'],
            Spectral_mean_L1=score['spectral_mean_L1'],Falsecolour_Inception_FID=score['FID_falsecolour_Inception2048'],
            Inception_Precision=ip['precision'],Inception_Recall=ip['recall'],Inception_Coverage=ip['coverage'],
            NN_mean_spectrum_SID=score['NN_mean_spectrum_SID'],training_seconds=train['training_seconds'],
            sampling_seconds=s['seconds'],Status='Measured single matched training seed; all64 visual review pending'))
        arms[arm]=dict(endpoint_sha256=train['endpoint_sha256'],recovery_sha256=sha(root/'recovery.pt'),samples_sha256=sample_hashes,
            finite=True,updates=3000,visits_total=23913,visits29_count=237,visits30_count=568,physical=s['physical'],scores=score)
    assert init[0]==init[1] and streams[0]==streams[1] and torch.equal(visits[0],visits[1])
    write('completion_audit.json',dict(status='numeric_pair_audit_complete_visual_pending',protocol_sha256=digest,
        frozen_input_hashes_verified=len(protocol['source_sha256']),arms=arms,matched_initial_model_hash=init[0],matched_randomness_sha256=streams[0],
        shared_base_sha256=sha(H/'p46_haar_d4_preflight_20261008/canonical_base64.pt'),
        historical_P46_and_global_checkpoint_hashes_unchanged=True,test_accessed=False))
    with (O/'paired_measured_n64.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2))

if __name__=='__main__':run()
