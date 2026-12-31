"""C156 paired 4D/9D native-64 diffusion development preflight.

Both arms use C155 split-safe training targets, the same U-Net recipe, visit
order, D4 transform, noise schedule, optimizer and 4000 updates. This is a
development screen, not a C100 reproduction or final paper comparison.
"""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import v158_reference_recipe as F


DATA = ROOT / "diagnostics/c155_split_safe_latent_targets_20260924"
OUT = ROOT / "diagnostics/c156_matched_representation_train_20260924"
SEED = 15613
STEPS = 4000
BATCH = 8
EMA = .9995
SCHEDULE = dict(schedule="linear", n_timestep=2000,
                linear_start=1e-6, linear_end=1e-2)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)


def build(channels):
    torch.manual_seed(SEED)
    author = F.module()
    config = dict(in_channel=channels, out_channel=channels,
                  inner_channel=64, norm_groups=32,
                  channel_mults=[1, 2, 4, 8, 8], attn_res=[16],
                  res_blocks=2, dropout=.2, image_size=64)
    net = author.UNet(**config)
    author.init_weights(net, init_type="orthogonal")
    diffusion = author.GaussianDiffusion(net, image_size=64,
                                         channels=channels, loss_type="l1",
                                         conditional=False).cuda()
    diffusion.set_loss("cuda")
    diffusion.set_new_noise_schedule(SCHEDULE, "cuda")
    return diffusion, config


def indices(step, count):
    batches = math.ceil(count / BATCH)
    epoch, within = divmod(step-1, batches)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(SEED+epoch))
    return order[within*BATCH:min((within+1)*BATCH, count)]


def d4(x, ids, step):
    transformed = []
    for sample, index in zip(x, ids.tolist()):
        code = (SEED + step + int(index)) % 8
        y = torch.rot90(sample, code % 4, dims=(-2, -1))
        if code >= 4:
            y = torch.flip(y, dims=(-1,))
        transformed.append(y)
    return torch.stack(transformed)


def update_ema(ema, state):
    with torch.no_grad():
        for key, value in state.items():
            if torch.is_floating_point(value):
                ema[key].mul_(EMA).add_(value.detach(), alpha=1-EMA)
            else:
                ema[key].copy_(value)


def save(path, d, ema, optimizer, step, protocol, history, visits, seconds):
    temp = path.with_suffix(".tmp")
    torch.save(dict(model=d.state_dict(), ema_model=ema,
                    optimizer=optimizer.state_dict(), step=step,
                    protocol=protocol, history=history,
                    visits=visits, training_seconds=seconds), temp)
    temp.replace(path)


def train_one(arm, channels, bank, master_protocol):
    target = OUT / arm
    target.mkdir(parents=True, exist_ok=False)
    d, config = build(channels)
    params = sum(p.numel() for p in d.parameters())
    bank = bank.cuda()
    opt = torch.optim.Adam(d.parameters(), lr=1e-4)
    ema = {k: v.detach().clone() for k, v in d.state_dict().items()}
    visits = torch.zeros(len(bank), dtype=torch.int64)
    protocol = dict(master_protocol, arm=arm, channels=channels,
                    network=config, parameters=params)
    (target / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    history = []
    training_seconds = 0.0
    started = time.perf_counter()
    for step in range(1, STEPS+1):
        tick = time.perf_counter()
        ids = indices(step, len(bank))
        x = d4(bank[ids.cuda()], ids, step)
        lr = 1e-4 if step <= 3200 else 1e-5
        for group in opt.param_groups:
            group["lr"] = lr
        # Both arms receive the same step-indexed RNG stream; channel count
        # differs, so tensor noise cannot be bit-identical by design.
        torch.manual_seed(SEED*100000 + step)
        np.random.seed(SEED*100000 + step)
        opt.zero_grad(set_to_none=True)
        loss = d({"Abu": x}) / x.numel()
        assert torch.isfinite(loss)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(d.parameters(), 1.0)
        assert torch.isfinite(grad)
        opt.step()
        update_ema(ema, d.state_dict())
        visits[ids] += 1
        training_seconds += time.perf_counter()-tick
        if step <= 4 or step % 100 == 0:
            row = dict(step=step, loss=float(loss.detach()),
                       grad_norm=float(grad), lr=lr,
                       training_seconds=training_seconds)
            history.append(row)
            (target / "status.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        if step in (1000, STEPS):
            save(target / f"checkpoint_step{step}.pt", d, ema, opt, step,
                 protocol, history, visits, training_seconds)
    complete = dict(status="complete", arm=arm, channels=channels,
                    parameters=params, steps=STEPS,
                    train_images=len(bank), d4=True,
                    training_seconds=training_seconds,
                    wall_seconds=time.perf_counter()-started,
                    final_loss=history[-1]["loss"],
                    visits_min=int(visits.min()), visits_max=int(visits.max()),
                    visits_sum=int(visits.sum()),
                    checkpoint_sha256={str(step):sha(target/f"checkpoint_step{step}.pt")
                                       for step in (1000, STEPS)})
    (target / "complete.json").write_text(json.dumps(complete, indent=2), encoding="utf-8")
    print(json.dumps(complete), flush=True)
    del d, opt, ema, bank
    torch.cuda.empty_cache()
    return complete


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    setup()
    data_complete = json.loads((DATA / "complete.json").read_text(encoding="utf-8"))
    assert data_complete["status"] == "complete" and data_complete["test_access"] is False
    source = DATA / "targets.pt"
    assert sha(source) == data_complete["target_sha256"]
    target = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    assert target["train_z4"].shape == (1150, 4, 64, 64)
    assert target["train_z9"].shape == (1150, 9, 64, 64)
    protocol = dict(status="frozen_before_training", seed=SEED,
                    arms=["latent4", "abundance9"], total_steps_per_arm=STEPS,
                    batch=BATCH, d4="same image visit and transform code per step",
                    objective="epsilon L1", optimizer="Adam",
                    lr="1e-4 steps1-3200, 1e-5 steps3201-4000",
                    ema=EMA, noise_schedule=SCHEDULE,
                    source_sha256=sha(source),
                    c141_test_access=False,
                    interpretation="development preflight; no final model claim")
    OUT.mkdir(parents=True)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    results = []
    for arm, channels in (("latent4", 4), ("abundance9", 9)):
        results.append(train_one(arm, channels, target["train_z"+str(channels)].float(), protocol))
    complete = dict(status="complete", arms=results,
                    protocol_sha256=sha(OUT / "protocol.json"),
                    c141_test_access=False)
    (OUT / "complete.json").write_text(json.dumps(complete, indent=2), encoding="utf-8")
    print(json.dumps(dict(status="complete", arms=[r["arm"] for r in results])), flush=True)


if __name__ == "__main__":
    main()
