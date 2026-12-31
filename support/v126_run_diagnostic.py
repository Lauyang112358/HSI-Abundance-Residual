"""Resumable baseline diagnostic: fixed 16 patches, or full frozen training pool.

Uses the unchanged V125 update/sampler; no auxiliary loss. Test split never used.
Sources/config/data hashes are frozen before training. Raw and EMA are reported.
"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import v125_capacity as base

ROOT = base.ROOT
DATA = ROOT / 'diagnostics/v125_capacity_teacherfix_20260910/data.pt'
PROBE = ROOT / 'diagnostics/v126_innovation_plan_20260911/probe_results.json'


def decode(z, data):
    return (z.float() * data['std'][None, :, None, None] + data['mean'][None, :, None, None]).softmax(1)


def paired_errors(pred, target, E):
    delta = pred - target
    G = E @ E.T / E.shape[1]
    def spectral(d):
        return torch.einsum('nkhw,kl,nlhw->n', d, G, d).mean() / (d.shape[-1] * d.shape[-2])
    return {'abundance_mae': float(delta.abs().mean()),
            'spectral_mse': float(spectral(delta)),
            'spectral_edge_mse': float((spectral(delta[:, :, 1:] - delta[:, :, :-1]) +
                                        spectral(delta[:, :, :, 1:] - delta[:, :, :, :-1])) / 2)}


@torch.no_grad()
def evaluate(model, target, data):
    clean = base.normalized(target, data)
    rng = torch.Generator(device='cuda').manual_seed(12690013)
    ab = base.schedule('cuda')[0]
    result = {}
    for t in [50, 250, 500, 750, 999]:
        noise = torch.randn(clean.shape, device='cuda', generator=rng)
        noisy = ab[t].sqrt() * clean + (1 - ab[t]).sqrt() * noise
        predictions = []
        for i in range(0, len(clean), 4):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                predictions.append(model(noisy[i:i+4], torch.full((len(noisy[i:i+4]),), t, device='cuda')).float())
        eps = torch.cat(predictions)
        estimated = decode((noisy - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt(), data)
        zero = decode(noisy / ab[t].sqrt(), data)
        metrics = paired_errors(estimated, target, data['E'])
        reference = paired_errors(zero, target, data['E'])
        result[str(t)] = dict(**metrics, epsilon_mse=float((eps-noise).square().mean()),
                              zero_epsilon=reference,
                              spectral_improvement=1-metrics['spectral_mse']/max(reference['spectral_mse'], 1e-12))
    return result


def panel(path, groups, E):
    canvas = Image.new('RGB', (8*132, len(groups)*170), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, (name, a) in enumerate(groups):
        draw.text((4, row*170+5), name, fill='black')
        rgb = np.einsum('nkhw,kb->nhwb', a[:8], E[:, [46, 27, 10]])
        for i, x in enumerate(rgb):
            im = Image.fromarray((np.clip(x, 0, 1)*255).astype(np.uint8)).resize((128,128), Image.Resampling.NEAREST)
            canvas.paste(im, (i*132, row*170+30))
    canvas.save(path)


@torch.no_grad()
def nearest(generated, bank):
    # D4 audit against every patch in the selected bank. No generated selection.
    best = torch.full((len(generated),), float('inf'), device=bank.device)
    ids = torch.zeros(len(generated), dtype=torch.long, device=bank.device)
    for flip in (False, True):
        for rotation in range(4):
            transformed = bank.rot90(rotation, (-2,-1))
            if flip:
                transformed = transformed.flip(-1)
            for i in range(len(generated)):
                values = (transformed - generated[i]).abs().mean((1,2,3))
                value, index = values.min(0)
                if value < best[i]:
                    best[i], ids[i] = value, index
    return {'d4_nearest_abundance_l1': best.cpu().tolist(), 'nearest_bank_index': ids.cpu().tolist(),
            'mean_distance': float(best.mean()), 'distinct_nearest_patches': len(ids.unique())}


def run(args):
    torch.set_num_threads(4)
    folder = args.output
    if not args.resume:
        folder.mkdir(parents=True, exist_ok=False)
    sources = {p.name: base.sha(p) for p in [Path(__file__), ROOT/'v125_capacity.py']}
    indices = json.loads(PROBE.read_text())['calibration_train_indices'][::4]
    assert len(indices) == 16 and len(set(indices)) == 16
    config = dict(subset=args.subset, seed=args.seed, size='medium', indices=indices if args.subset=='16' else None,
                  augmentation='none' if args.subset=='16' else 'batchwise D4',
                  data_sha256=base.sha(DATA), sources=sources, effective_batch=16, micro_batch=4,
                  primary_weights='raw', secondary_ema=.999, lr=1e-4, test_used=False,
                  diagnostic_noise_seed=12690013, sampling_seed=12680013)
    if args.resume:
        assert json.loads((folder/'config.json').read_text()) == config, 'Resume config/source mismatch'
    else:
        base.write_json(folder/'config.json', config)
        for name in sources:
            shutil.copy2(ROOT/name, folder/name)
    data = {k:v.cuda() for k,v in torch.load(DATA, weights_only=True).items()}
    bank = data['train'][indices] if args.subset=='16' else data['train']
    cleanbank = base.normalized(bank, data)
    trainprobe = data['train'][indices]
    model, ema, opt = base.setup('medium', args.seed)
    rng = torch.Generator(device='cuda').manual_seed(args.seed+200000)
    first = 0
    seconds = 0.0
    if args.resume:
        state = torch.load(folder/'last.pt', weights_only=True, map_location='cuda')
        model.load_state_dict(state['model']); ema.load_state_dict(state['ema']); opt.load_state_dict(state['optimizer'])
        rng.set_state(state['generator'].cpu()); first=state['step']; seconds=state['training_seconds']
    assert args.steps > first
    ab = base.schedule('cuda')[0]
    torch.cuda.reset_peak_memory_stats()
    def log(event, **values):
        row=dict(event=event, time=time.strftime('%Y-%m-%dT%H:%M:%S'), **values)
        base.write_json(folder/'status.json',row)
        print(json.dumps(row),flush=True)
    def save(step):
        tmp = folder/'last.tmp'
        torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                        generator=rng.get_state(),step=step,training_seconds=seconds,config=config),tmp)
        tmp.replace(folder/'last.pt')
    log('training_start',from_step=first,to_step=args.steps,subset=args.subset,parameters=sum(p.numel() for p in model.parameters()))
    with (folder/'learning_curves.csv').open('a', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['step','epsilon_mse','gradient_norm','training_seconds'])
        if first==0: writer.writeheader()
        for step in range(first+1,args.steps+1):
            torch.cuda.synchronize(); started=time.perf_counter()
            model.train()
            if args.subset=='16':
                clean=cleanbank
            else:
                idx=torch.randint(len(bank),(16,),device='cuda',generator=rng)
                clean=cleanbank[idx]
                clean=clean.rot90(int(torch.randint(4,(),device='cuda',generator=rng)),(-2,-1))
                if bool(torch.randint(2,(),device='cuda',generator=rng)): clean=clean.flip(-1)
            loss,norm=base.update(model,ema,opt,clean,rng,ab)
            torch.cuda.synchronize(); seconds+=time.perf_counter()-started
            if step==1 or step%100==0:
                row=dict(step=step,epsilon_mse=loss,gradient_norm=norm,training_seconds=seconds)
                writer.writerow(row); stream.flush(); log('training',**row)
            if step%500==0 or step==args.steps:
                save(step)
            if step in {500,1000,2000,2800,4000,8000,11200,args.steps}:
                model.eval()
                metrics={weight:{'train16':evaluate(net,trainprobe,data),'validation':evaluate(net,data['validation'],data)}
                         for weight,net in [('raw',model),('ema',ema)]}
                base.write_json(folder/f'denoising_step{step}.json',metrics)
                log('denoising_evaluated',step=step,raw_train_improvement_t50=metrics['raw']['train16']['50']['spectral_improvement'],
                    raw_train_improvement_t250=metrics['raw']['train16']['250']['spectral_improvement'])
            if torch.cuda.max_memory_reserved()>10*2**30:
                save(step); raise RuntimeError('Peak memory exceeds 10 GiB')
    model.eval()
    groups=[('Train reference (teacher reconstruction)',trainprobe.cpu().numpy()),
            ('Validation reference (teacher reconstruction)',data['validation'].cpu().numpy())]
    results={}
    for name,net in [('raw',model),('ema',ema)]:
        log('sampling',weights=name,step=args.steps,samples=args.samples)
        started=time.perf_counter()
        samples=base.sample(net,data,args.samples,12680013)
        sampling_seconds=time.perf_counter()-started
        np.savez_compressed(folder/f'{name}_samples_step{args.steps}.npz',abundance=samples)
        groups.append((f'{name} unconditional step {args.steps}, fixed first 8',samples))
        results[name]={'sampling_seconds':sampling_seconds,
                       'versus_train':base.metrics(samples,bank.cpu().numpy()),
                       'versus_validation':base.metrics(samples,data['validation'].cpu().numpy()),
                       'nearest_train':nearest(torch.from_numpy(samples).cuda(),bank)}
    panel(folder/f'samples_step{args.steps}.png',groups,data['E'].cpu().numpy())
    results.update(step=args.steps,training_seconds=seconds,parameters=sum(p.numel() for p in model.parameters()),
                   peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                   raw_train_denoising_gate=all(metrics['raw']['train16'][str(t)]['spectral_improvement']>=.5 for t in [50,250]),
                   visual_gate='requires_inspection',test_used=False,
                   limitation='Single seed; subset16 is a memorization/learning diagnostic, not generalization evidence.')
    base.write_json(folder/f'result_step{args.steps}.json',results)
    log('complete',step=args.steps,training_seconds=seconds,denoising_gate=results['raw_train_denoising_gate'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--subset',choices=['16','full'],default='16')
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=13)
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args())
