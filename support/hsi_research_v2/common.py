import random
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def capture_rng():
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (n[0], n[1].tolist(), n[2], n[3], n[4]),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']; np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


@torch.no_grad()
def update_ema(ema, model, decay):
    """Average trainable parameters; copy frozen parameters and fixed buffers."""
    parameters = dict(model.named_parameters())
    for key, value in model.state_dict().items():
        if key in parameters and parameters[key].requires_grad:
            ema[key].mul_(decay).add_(value.detach(), alpha=1-decay)
        else:
            ema[key].copy_(value.detach())


def record_visits(visits, indices):
    ids = indices.to(visits.device)
    visits.scatter_add_(0, ids, torch.ones_like(ids, dtype=visits.dtype))


def edge_per_channel(x):
    if x.ndim != 4 or min(x.shape[-2:]) < 2: raise ValueError('Expected NCHW with H,W >=2')
    return .5*(x.diff(dim=2).square().mean((0,2,3)) + x.diff(dim=3).square().mean((0,2,3)))


def channel_stats(x):
    return x.mean((0,2,3)), x.std((0,2,3)), edge_per_channel(x)


def highpass(x, kernel=5):
    if kernel % 2 != 1 or kernel < 3: raise ValueError('Expected odd kernel >=3')
    pad = kernel//2
    return x-F.avg_pool2d(F.pad(x, (pad,pad,pad,pad), mode='reflect'), kernel, 1)


def apply_calibration(a, state, bias_weight=.15, edge_weight=.025):
    base = torch.log(a.clamp_min(1e-5))
    bias = .20*torch.tanh(state['bias_raw'])[None,:,None,None]
    edge = 2*torch.tanh(state['edge_raw'])[None,:,None,None]*highpass(a)
    return torch.softmax(base+bias_weight*bias+edge_weight*edge, dim=1)


def frechet(a, b):
    """Stable empirical Frechet distance. Negative unbiased KID is unrelated."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a),len(b))<2:
        raise ValueError('Need >=2 observations per set with equal feature dimensions')
    if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Nonfinite feature')
    x, y = (a-a.mean(0))/np.sqrt(len(a)-1), (b-b.mean(0))/np.sqrt(len(b)-1)
    if max(len(a),len(b)) <= a.shape[1]:
        cross = np.linalg.svd(x@y.T, compute_uv=False).sum()
    else:
        ca, cb = x.T@x, y.T@y
        w, v = np.linalg.eigh((ca+ca.T)*.5)
        root = (v*np.sqrt(np.maximum(w,0)))@v.T
        middle = root@cb@root
        cross = np.sqrt(np.maximum(np.linalg.eigvalsh((middle+middle.T)*.5),0)).sum()
    value = float(((a.mean(0)-b.mean(0))**2).sum()+(x*x).sum()+(y*y).sum()-2*cross)
    tolerance = 1e-6*max(1.,float((x*x).sum()+(y*y).sum()))
    if value < -tolerance: raise ArithmeticError('Materially negative Frechet distance')
    return max(0.,value)


def spatial_block_split(coords, patch_size, block_size, seed=13, validation_fraction=.2, labels=None):
    """Top-left coordinates. Discard all windows crossing block boundaries."""
    xy = np.asarray(coords, dtype=np.int64)
    if xy.ndim != 2 or xy.shape[1] != 2 or patch_size<1 or block_size<patch_size:
        raise ValueError('Invalid spatial split geometry')
    if not 0 < validation_fraction < 1: raise ValueError('Invalid holdout fraction')
    blocks = xy//block_size
    eligible = (blocks == (xy+patch_size-1)//block_size).all(1)
    unique = np.unique(blocks[eligible],axis=0)
    if len(unique)<2: raise ValueError('Too few independent spatial blocks')
    n = max(1,min(len(unique)-1,round(validation_fraction*len(unique))))
    order = np.random.default_rng(seed).permutation(len(unique))
    chosen = list(order[:n])
    if labels is not None:
        labels = np.asarray(labels)
        if len(labels)!=len(xy): raise ValueError('Label-coordinate length mismatch')
        classes = np.unique(labels)
        counts = np.asarray([[int((eligible&(blocks==block).all(1)&(labels==c)).sum()) for c in classes] for block in unique])
        total = counts.sum(0); accumulated=np.zeros(len(classes),dtype=np.int64); chosen=[]
        # Select whole blocks by class presence only, never by model scores.
        while np.any(accumulated==0):
            feasible=[i for i in order if i not in chosen and np.all(total-accumulated-counts[i]>0)]
            if not feasible: raise ValueError('Cannot cover all classes without spatial leakage')
            best=max(feasible,key=lambda i:int(((accumulated==0)&(counts[i]>0)).sum()))
            if not np.any((accumulated==0)&(counts[best]>0)): raise ValueError('Class confined to indivisible block')
            chosen.append(best); accumulated+=counts[best]
        if len(chosen)>n: raise ValueError('Requested holdout too small for class coverage')
        for i in order:
            if len(chosen)==n: break
            if i not in chosen and np.all(total-accumulated-counts[i]>0):
                chosen.append(i);accumulated+=counts[i]
        if len(chosen)!=n: raise ValueError('Cannot meet holdout fraction with class coverage')
    held = {tuple(v) for v in unique[chosen]}
    hold_mask = np.asarray([tuple(v) in held for v in blocks])
    train, val = np.flatnonzero(eligible&~hold_mask), np.flatnonzero(eligible&hold_mask)
    if not len(train) or not len(val): raise ValueError('Empty spatial arm')
    distance = cKDTree(xy[train]).query(xy[val],p=np.inf)[0]
    assert np.all(distance >= patch_size), 'Spatial input overlap'
    return train, val, {'seed':seed,'patch_size':patch_size,'block_size':block_size,
        'selection_rule':'seeded blocks with class-presence coverage' if labels is not None else 'seeded blocks',
        'validation_blocks':sorted([[int(c) for c in v] for v in held]),'train_count':len(train),'validation_count':len(val),
        'discarded_cross_boundary':int((~eligible).sum()),'shared_pixel_fraction':float((distance<patch_size).mean())}


def require_classes(labels, train, validation, count):
    labels=np.asarray(labels)
    counts={name:np.bincount(labels[ids],minlength=count).tolist() for name,ids in [('train',train),('validation',validation)]}
    if min(min(v) for v in counts.values()) <= 0: raise ValueError(f'Missing classes after split: {counts}')
    return counts


@torch.no_grad()
def spatial_descriptor(encoder, x):
    """Supplementary layout diagnostic; not a validated replacement benchmark."""
    feature=encoder.encode_map(x)
    return torch.cat([F.adaptive_avg_pool2d(feature,(s,s)).flatten(1)/s for s in (1,2,4)],dim=1)
