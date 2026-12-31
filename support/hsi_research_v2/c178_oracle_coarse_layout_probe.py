"""C178 oracle coarse-layout conditioning diagnostic; not unconditional generation."""
import hashlib,json,sys,time
from pathlib import Path
import torch,torch.nn.functional as TF
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hsi_research_v2'))
import c174_affine_direct5e_review as C174
from hsi_research_v2 import c164_latent4_budget_review as R
from hsi_research_v2 import c156_matched_representation_train as TR
D=ROOT/'diagnostics';OUT=D/'c178_oracle_coarse_layout_probe_20260924';PROTOCOL=OUT/'protocol.json'
CKPT=C174.CKPTS['simplex24k'];TARGET=C174.SIMPLEX;RAW=C174.RAW

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

@torch.no_grad()
def reverse(model,xt,seed,t0):
    chunks=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed+100000)
        for start in range(0,len(xt),4):
            x=xt[start:start+4].clone()
            for t in range(t0,-1,-1):
                x=model.p_sample(x,t)
                assert torch.isfinite(x).all()
            chunks.append(x.cpu())
    return torch.cat(chunks)

def main():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['checkpoint_sha256']==sha(CKPT) and p['target_sha256']==sha(TARGET)
    assert p['raw_sha256']==sha(RAW) and p['c141_test_access'] is False
    assert not (OUT/'complete.json').exists()
    TR.setup();torch.manual_seed(p['seed'])
    target=torch.load(TARGET,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(RAW,map_location='cpu',weights_only=True,mmap=True)
    ids=12+25*torch.arange(8)
    real=raw['validation'][ids].float();clean=target['development_z4'][ids].float().cuda()
    coarse=TF.interpolate(TF.avg_pool2d(clean,p['pool']),size=(64,64),mode='bilinear',align_corners=False)
    state=torch.load(CKPT,map_location='cpu',weights_only=True,mmap=True)
    model,_=TR.build(4);model.load_state_dict(state['ema_model']);model.eval();del state
    t0=p['start_t'];alpha=model.alphas_cumprod[t0]
    noise=torch.randn(clean.shape,device='cuda')
    starts={'zero_layout':torch.sqrt(1-alpha)*noise,
            'oracle_coarse_layout':torch.sqrt(alpha)*coarse+torch.sqrt(1-alpha)*noise}
    rows={};metrics={};started=time.perf_counter()
    oracle,_=C174.decode(clean.cpu(),target,'simplex24k')
    coarse_cube,_=C174.decode(coarse.cpu(),target,'simplex24k')
    rows['oracle 5E']=oracle;rows['coarse input only']=coarse_cube
    for arm,xt in starts.items():
        z=reverse(model,xt,p['seed'],t0)
        cube,phys=C174.decode(z,target,'simplex24k')
        rows[arm]=cube
        low=TF.avg_pool2d(z,p['pool']);truth_low=TF.avg_pool2d(clean.cpu(),p['pool'])
        metrics[arm]={'image':R.image_stats(cube,real),'physical':phys,
                      'latent_lowpass_mse_to_real':float((low-truth_low).square().mean()),
                      'hsi_mse_to_real':float((cube-real).square().mean())}
        (OUT/'status.json').write_text(json.dumps({'arm':arm,'seconds':time.perf_counter()-started}),encoding='utf-8')
    R.panel(real,rows,0,OUT/'first8.png')
    result={'status':'complete','n':8,'start_t':t0,'pool':p['pool'],'seconds':time.perf_counter()-started,
            'metrics':metrics,'oracle_image':R.image_stats(oracle,real),'coarse_input_image':R.image_stats(coarse_cube,real),
            'protocol_sha256':sha(PROTOCOL),'c141_test_access':False,
            'interpretation':'Oracle uses real development low-frequency latent and cannot be reported as unconditional generation; it tests whether a global-layout signal can be rendered by the frozen reverse model.'}
    (OUT/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','lowpass_mse':{k:v['latent_lowpass_mse_to_real'] for k,v in metrics.items()}}),flush=True)
if __name__=='__main__':main()
