"""C182 frozen fresh-seed two-stage learned coarse prior versus full DDPM2000."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as TF
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hsi_research_v2'))
import c174_affine_direct5e_review as C174
import c178_oracle_coarse_layout_probe as C178
import c179_train_only_coarse_prior as C179
import c181_train_only_coarse_diffusion as C181
from hsi_research_v2 import c164_latent4_budget_review as R
from hsi_research_v2 import c156_matched_representation_train as TR
from hsi_research_v2 import evaluator as EV
D=ROOT/'diagnostics';OUT=D/'c182_learned_layout_fresh16_20260924';PROTOCOL=OUT/'protocol.json'
COARSE=D/'c181_train_only_coarse_diffusion_20260924';CKPT=C174.CKPTS['simplex24k']
TARGET=C174.SIMPLEX;RAW=C174.RAW;ENCODER=D/'c145_train_only_evaluator_20260923/hsi_encoder.pt'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

@torch.no_grad()
def sample_coarse(model,initial,seed):
    chunks=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed+200000)
        for first in range(0,len(initial),4):
            x=initial[first:first+4].clone()
            for t in range(999,-1,-1):
                x=model.p_sample(x,t)
                assert torch.isfinite(x).all()
            chunks.append(x.cpu())
    return torch.cat(chunks)

def main():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['target_sha256']==sha(TARGET) and p['raw_sha256']==sha(RAW)
    assert p['highres_checkpoint_sha256']==sha(CKPT) and p['c141_test_access'] is False
    assert not (OUT/'complete.json').exists()
    coarse_complete=json.loads((COARSE/'complete.json').read_text())
    assert coarse_complete['status']=='complete' and coarse_complete['steps']==8000
    assert coarse_complete['c141_test_access'] is False
    coarse_ckpt=COARSE/'checkpoint_step8000.pt'
    assert coarse_complete['checkpoint_sha256']['8000']==sha(coarse_ckpt)
    TR.setup();target=torch.load(TARGET,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(RAW,map_location='cpu',weights_only=True,mmap=True)
    ids=np.load(R.IDS,allow_pickle=False)[3,:p['sample_count']]
    real=raw['validation'][ids].float()
    support=raw['train'][12+25*torch.arange(46)].float()
    low=C181.build();low_state=torch.load(coarse_ckpt,map_location='cpu',weights_only=True,mmap=True)
    low.load_state_dict(low_state['ema_model']);low.eval();del low_state
    initial_low=torch.randn((p['sample_count'],4,8,8),device='cuda',
                            generator=torch.Generator(device='cuda').manual_seed(p['seed']))
    start=time.perf_counter();coarse=sample_coarse(low,initial_low,p['seed']);del low
    (OUT/'status.json').write_text(json.dumps({'stage':'coarse_sampled','elapsed':time.perf_counter()-start}),encoding='utf-8')
    high,_=TR.build(4);high_state=torch.load(CKPT,map_location='cpu',weights_only=True,mmap=True)
    high.load_state_dict(high_state['ema_model']);high.eval();del high_state
    initial_hi=torch.randn((p['sample_count'],4,64,64),device='cuda',
                           generator=torch.Generator(device='cuda').manual_seed(p['seed']+1))
    full_z=R.sample(high,initial_hi,p['seed'])
    alpha=high.alphas_cumprod[p['stage2']['start_t']]
    up=TF.interpolate(coarse.cuda(),size=(64,64),mode='bilinear',align_corners=False)
    xt=torch.sqrt(alpha)*up+torch.sqrt(1-alpha)*initial_hi
    two_z=C178.reverse(high,xt,p['seed'],p['stage2']['start_t'])
    coarse_cube,_=C174.decode(up.cpu(),target,'simplex24k')
    rows={'full_DDPM2000':C174.decode(full_z,target,'simplex24k')[0],
          'coarse input only':coarse_cube,
          'learned_layout_two_stage':C174.decode(two_z,target,'simplex24k')[0]}
    R.panel(real,rows,0,OUT/'first8.png');R.panel(real,rows,8,OUT/'second8.png')
    enc_state=torch.load(ENCODER,map_location='cpu',weights_only=False)
    enc=EV.HSIEncoder().cuda().eval();enc.load_state_dict(enc_state['model'])
    rfeat=EV.descriptors(enc,real,torch.device('cuda'))
    metrics={}
    for arm,z in (('full_DDPM2000',full_z),('learned_layout_two_stage',two_z)):
        cube,phys=C174.decode(z,target,'simplex24k')
        feat=EV.descriptors(enc,cube,torch.device('cuda'))
        kid,kidsd=EV.kid(rfeat,feat,p['seed'],repeats=20,subset=p['sample_count'])
        metrics[arm]={'image':R.image_stats(cube,real),'physical':phys,
                      'latent_structure':R.pooled_gap(z,target['development_z4'][ids].float()),
                      'distribution_n16':{'kid':kid,'kid_resample_sd':kidsd,**C174.prdc(rfeat,feat,3)},
                      'd4_train_center_proxy':C174.d4_proxy(cube,support)}
    train_coarse=TF.avg_pool2d(target['train_z4'][12+25*torch.arange(46)].float(),8)
    dev_coarse=TF.avg_pool2d(target['development_z4'][ids].float(),8)
    coarse_copy={'generated_to_train_centers':C179.nearest_coarse(coarse,train_coarse),
                 'real_dev_to_train_centers':C179.nearest_coarse(dev_coarse,train_coarse)}
    result={'status':'complete','n':p['sample_count'],'seconds':time.perf_counter()-start,
            'coarse_prior_parameters':coarse_complete['parameters'],'highres_parameters':93870916,
            'coarse_checkpoint_sha256':sha(coarse_ckpt),'coarse_copy':coarse_copy,
            'metrics':metrics,'coarse_input_image':R.image_stats(coarse_cube,real),
            'visual_gate':'manual_review_required','protocol_sha256':sha(PROTOCOL),
            'c141_test_access':False,
            'interpretation':'Fresh-seed train-only learned two-stage unconditional development screen; n16 cannot establish paper-scale gain.'}
    torch.save({'hsi':{k:rows[k] for k in metrics},'coarse':coarse},OUT/'samples.pt')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','metrics':{k:v['distribution_n16'] for k,v in metrics.items()}}),flush=True)
if __name__=='__main__':main()
