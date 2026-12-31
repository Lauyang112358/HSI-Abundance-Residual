"""C181 train-only 8x8 latent coarse-layout diffusion prior, fixed 8000-step screen."""
import hashlib,json,math,sys,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as TF
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import v158_reference_recipe as F
D=ROOT/'diagnostics';OUT=D/'c181_train_only_coarse_diffusion_20260924';PROTOCOL=OUT/'protocol.json'
TARGET=D/'c155_split_safe_latent_targets_20260924/targets.pt'
CONFIG=dict(in_channel=4,out_channel=4,inner_channel=32,norm_groups=32,
            channel_mults=[1,2,2],attn_res=[8],res_blocks=2,dropout=.1,image_size=8)
SCHEDULE=dict(schedule='linear',n_timestep=1000,linear_start=1e-6,linear_end=1e-2)
SEED=18113;BATCH=32;STEPS=8000;EMA=.999

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def build():
    torch.manual_seed(SEED)
    author=F.module();net=author.UNet(**CONFIG);author.init_weights(net,init_type='orthogonal')
    model=author.GaussianDiffusion(net,image_size=8,channels=4,loss_type='l1',conditional=False).cuda()
    model.set_loss('cuda');model.set_new_noise_schedule(SCHEDULE,'cuda')
    return model

def ids_for(step,n):
    batches=math.ceil(n/BATCH);epoch,within=divmod(step-1,batches)
    order=torch.randperm(n,generator=torch.Generator().manual_seed(SEED+epoch))
    return order[within*BATCH:min((within+1)*BATCH,n)]

def d4(batch,ids,step):
    transformed=[]
    for x,index in zip(batch,ids.tolist()):
        code=(SEED+step+int(index))%8
        y=torch.rot90(x,code%4,dims=(-2,-1))
        if code>=4:y=torch.flip(y,dims=(-1,))
        transformed.append(y)
    return torch.stack(transformed)

def main():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['target_sha256']==sha(TARGET) and p['c141_test_access'] is False
    assert p['training_steps']==STEPS and p['batch']==BATCH and p['seed']==SEED
    assert not (OUT/'complete.json').exists()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(2)
    target=torch.load(TARGET,map_location='cpu',weights_only=True,mmap=True)
    bank=TF.avg_pool2d(target['train_z4'].float(),8)
    assert bank.shape==(1150,4,8,8)
    bank=bank.cuda();model=build();params=sum(q.numel() for q in model.parameters())
    assert params==1460356
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    visits=torch.zeros(len(bank),dtype=torch.int64);history=[];training_seconds=0.;started=time.perf_counter()
    for step in range(1,STEPS+1):
        tick=time.perf_counter();ids=ids_for(step,len(bank))
        x=d4(bank[ids.cuda()],ids,step)
        lr=1e-4 if step<=6000 else 1e-5
        for group in opt.param_groups:group['lr']=lr
        torch.manual_seed(SEED*100000+step);np.random.seed((SEED*100000+step)%(2**32-1))
        opt.zero_grad(set_to_none=True)
        loss=model({'Abu':x})/x.numel();assert torch.isfinite(loss)
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);assert torch.isfinite(grad)
        opt.step()
        with torch.no_grad():
            for key,value in model.state_dict().items():
                if torch.is_floating_point(value):ema[key].mul_(EMA).add_(value.detach(),alpha=1-EMA)
                else:ema[key].copy_(value)
        visits[ids]+=1;training_seconds+=time.perf_counter()-tick
        if step<=4 or step%200==0:
            row={'step':step,'loss':float(loss.detach()),'grad_norm':float(grad),'lr':lr,
                 'training_seconds':training_seconds}
            history.append(row);(OUT/'status.json').write_text(json.dumps(row),encoding='utf-8')
        if step in (2000,5000,8000):
            path=OUT/f'checkpoint_step{step}.pt';temp=path.with_suffix('.tmp')
            torch.save({'model':model.state_dict(),'ema_model':ema,'optimizer':opt.state_dict(),
                        'step':step,'protocol':p,'history':history,'visits':visits,
                        'training_seconds':training_seconds},temp)
            temp.replace(path)
    result={'status':'complete','steps':STEPS,'parameters':params,'train_images':len(bank),
            'independent_train_blocks':46,'training_seconds':training_seconds,
            'wall_seconds':time.perf_counter()-started,'visits_min':int(visits.min()),
            'visits_max':int(visits.max()),'final_loss':history[-1]['loss'],
            'checkpoint_sha256':{str(s):sha(OUT/f'checkpoint_step{s}.pt') for s in (2000,5000,8000)},
            'protocol_sha256':sha(PROTOCOL),'c141_test_access':False,
            'interpretation':'Learned low-resolution prior only; full HSI quality must be assessed with frozen high-resolution stage.'}
    (OUT/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','steps':STEPS,'parameters':params}),flush=True)
if __name__=='__main__':main()
