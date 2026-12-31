"""Posthoc scene-support audit of C182, using only C141 train/dev and train-only C145 evaluator."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'hsi_research_v2'))
from hsi_research_v2 import evaluator as EV
import c174_affine_direct5e_review as C174
from hsi_research_v2 import c164_latent4_budget_review as R
D=ROOT/'diagnostics';OUT=D/'c183_scene_support_audit_20260924'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def classify(net,cubes):
    all_p=[]
    with torch.no_grad():
        for img in cubes:
            patches=F.unfold(img[None],kernel_size=7,stride=4)
            patches=patches[0].T.contiguous().reshape(-1,102,7,7)
            out=[]
            for i in range(0,len(patches),128):
                out.append(net(patches[i:i+128].cuda()).softmax(1).cpu())
            all_p.append(torch.cat(out).numpy())
    return np.stack(all_p)

def summarize(probs):
    mean=probs.mean((0,1));perimg=probs.mean(1)
    top=probs.max(2)
    hard=probs.argmax(2)
    return {'soft_class_share':mean.tolist(),
            'hard_class_share':(np.bincount(hard.ravel(),minlength=9)/hard.size).tolist(),
            'dominant_class_per_image_1based':(perimg.argmax(1)+1).tolist(),
            'mean_confidence':float(top.mean()),
            'fraction_confidence_ge_0p6':float((top>=.6).mean()),
            'per_image_soft_class_share':perimg.tolist()}

def js(a,b):
    a=np.asarray(a);b=np.asarray(b);m=(a+b)/2
    return float((np.sum(a*np.log((a+1e-12)/(m+1e-12)))+np.sum(b*np.log((b+1e-12)/(m+1e-12))))/2)

def main():
    t0=time.perf_counter();p=json.loads((OUT/'protocol.json').read_text())
    samples=D/'c182_learned_layout_fresh16_20260924/samples.pt'
    assert p['samples_sha256']==sha(samples)
    model_file=D/'c145_train_only_evaluator_20260923/hsi_encoder.pt'
    assert p['classifier_sha256']==sha(model_file)
    spec=json.loads((D/'c141_spatial_benchmark_split_20260923/protocol.json').read_text())
    eproto=json.loads((D/'c145_train_only_evaluator_20260923/protocol.json').read_text())
    assert eproto['development_or_test_pixels_used'] is False
    data=torch.load(samples,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(C174.RAW,map_location='cpu',weights_only=True,mmap=True)
    target=torch.load(C174.SIMPLEX,map_location='cpu',weights_only=True,mmap=True)
    ids=np.load(R.IDS,allow_pickle=False)[3,:16]
    real=raw['validation'][ids].float()
    coarse=F.interpolate(data['coarse'].float(),size=(64,64),mode='bilinear',align_corners=False)
    coarse_cube,_=C174.decode(coarse,target,'simplex24k')
    state=torch.load(model_file,map_location='cpu',weights_only=False)
    net=EV.HSIEncoder().cuda().eval();net.load_state_dict(state['model'])
    sources={'real_dev_n16':real,'coarse_input':coarse_cube,
             'full_DDPM2000':data['hsi']['full_DDPM2000'].float(),
             'two_stage_final':data['hsi']['learned_layout_two_stage'].float()}
    probs={k:classify(net,v) for k,v in sources.items()}
    summary={k:summarize(v) for k,v in probs.items()}
    reference=summary['real_dev_n16']['soft_class_share']
    for k in summary:
        summary[k]['js_to_real_dev_n16']=js(summary[k]['soft_class_share'],reference)
    output={'status':'complete','scope':'descriptive posthoc diagnostic; no model selection or tuning',
            'sample_count':16,'reference_dev_blocks':int(len(np.unique(ids//25))),
            'train_gt_class_share':spec['arms']['train']['class_pixel_proportions'],
            'dev_gt_class_share':spec['arms']['development']['class_pixel_proportions'],
            'train_gt_support_blocks':spec['arms']['train']['class_support_blocks'],
            'dev_gt_support_blocks':spec['arms']['development']['class_support_blocks'],
            'classifier_internal_holdout':json.loads((D/'c145_train_only_evaluator_20260923/complete.json').read_text())['validation'],
            'classifier_proxy':summary,'seconds':time.perf_counter()-t0,
            'c141_test_pixels_accessed':False,
            'limitations':'Classifier labels on synthetic or blurred generated inputs may be unreliable; n16 samples are descriptive and correlated; compare soft shares and confidence, not hard classes alone.'}
    (OUT/'complete.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','seconds':output['seconds'],
          'js':{k:v['js_to_real_dev_n16'] for k,v in summary.items()},
          'confidence':{k:v['mean_confidence'] for k,v in summary.items()}}),flush=True)
if __name__=='__main__':main()