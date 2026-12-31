"""Formal C64 32-base finite-support training."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import v158_reference_recipe as F


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "diagnostics/c64_32base_preflight_20260914"
IMPL = ROOT / "diagnostics/c64_32base_impl_preflight_20260914"
PROTO = ROOT / "C64_32BASE_EXPANSION_PROTOCOL.md"
OUT = ROOT / "diagnostics/c64_32base_training_20260914/seed13"
CONFIG4 = dict(in_channel=4, out_channel=4, inner_channel=64, norm_groups=32, channel_mults=[1, 2, 4, 8, 8], attn_res=[16], res_blocks=2, dropout=0.2, image_size=64)
SCHEDULE = dict(schedule="linear", n_timestep=2000, linear_start=1e-6, linear_end=1e-2)
SEED = 13
STEPS = [2000, 8000, 16000, 32000, 40000]
TOTAL_STEPS = 40000


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def d4(x, code):
    y = np.rot90(x, code % 4, axes=(-2, -1))
    return np.flip(y, -1) if code >= 4 else y


def ids_for(step, n=256):
    batches = math.ceil(n / 8)
    epoch, within = divmod(step - 1, batches)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(640000 + 10000 * SEED + epoch))
    return order[within * 8 : min(within * 8 + 8, n)]


def lr_for(step):
    return 1e-4 if step <= 32000 else 1e-5


def settings():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def build():
    author = F.module()
    net = author.UNet(**CONFIG4)
    author.init_weights(net, init_type="orthogonal")
    diffusion = author.GaussianDiffusion(net, image_size=64, channels=4, loss_type="l1", conditional=False).cuda()
    diffusion.set_loss("cuda")
    diffusion.set_new_noise_schedule(SCHEDULE, "cuda")
    return diffusion


def make_bank():
    with np.load(TARGET / "targets.npz", allow_pickle=False) as data:
        z_norm = data["tangent_z_norm"].astype(np.float32)
    orbit = np.stack([d4(x, code) for x in z_norm for code in range(8)]).astype(np.float32)
    return torch.from_numpy(orbit).cuda(), {
        "z_norm_overflow_fraction": float((np.abs(z_norm) > 1.0).mean()),
        "z_norm_abs_max": float(np.abs(z_norm).max()),
    }


def update(diffusion, opt, bank, step):
    diffusion.train()
    ids = ids_for(step, len(bank)).cuda()
    x = bank[ids]
    for group in opt.param_groups:
        group["lr"] = lr_for(step)
    opt.zero_grad(set_to_none=True)
    loss = diffusion({"Abu": x}) / x.numel()
    assert torch.isfinite(loss)
    loss.backward()
    norm = torch.stack([p.grad.detach().norm() for p in diffusion.parameters() if p.grad is not None]).norm()
    assert torch.isfinite(norm)
    opt.step()
    return float(loss.detach()), float(norm), ids.detach().cpu().tolist()


def save_checkpoint(path, diffusion, opt, step, visits, history, training_seconds, protocol):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": diffusion.state_dict(),
            "optimizer": opt.state_dict(),
            "rng": F.rng_state(),
            "step": step,
            "visits": visits,
            "history": history,
            "training_seconds": training_seconds,
            "protocol": protocol,
        },
        tmp,
    )
    tmp.replace(path)


def main():
    settings()
    OUT.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), PROTO, TARGET / "targets.npz", TARGET / "complete.json", IMPL / "complete.json", F.SOURCE]
    protocol = {
        "sources": {str(path.relative_to(ROOT)): sha(path) for path in sources},
        "network": CONFIG4,
        "schedule": SCHEDULE,
        "seed": SEED,
        "support_bases": 32,
        "support_templates": 256,
        "batch": 8,
        "total_steps": TOTAL_STEPS,
        "checkpoints": STEPS,
        "lr_schedule": [{"first": 1, "last": 32000, "lr": 1e-4}, {"first": 32001, "last": 40000, "lr": 1e-5}],
        "formal_finite_support_only": True,
        "full_pool_training": False,
        "test_used": False,
    }
    write_json(OUT / "protocol.json", protocol)
    bank, bank_stats = make_bank()
    diffusion = build()
    params = sum(p.numel() for p in diffusion.parameters())
    assert params == 93870916
    opt = torch.optim.Adam(diffusion.parameters(), lr=1e-4)
    visits = torch.zeros(len(bank), dtype=torch.int64)
    history = []
    training_seconds = 0.0
    started = time.perf_counter()
    for step in range(1, TOTAL_STEPS + 1):
        tick = time.perf_counter()
        loss, norm, ids = update(diffusion, opt, bank, step)
        training_seconds += time.perf_counter() - tick
        visits[ids] += 1
        if step <= 4 or step % 100 == 0:
            row = {"step": step, "loss": loss, "grad_norm": norm, "lr": lr_for(step), "ids": ids, "training_seconds": training_seconds}
            history.append(row)
            write_json(OUT / "status.json", {"event": "training", **row})
        if step in STEPS:
            save_checkpoint(OUT / f"checkpoint_step{step}.pt", diffusion, opt, step, visits, history, training_seconds, protocol)
        if step % 1000 == 0:
            save_checkpoint(OUT / "last.pt", diffusion, opt, step, visits, history, training_seconds, protocol)
    save_checkpoint(OUT / "last.pt", diffusion, opt, TOTAL_STEPS, visits, history, training_seconds, protocol)
    complete = {
        "execution_complete": True,
        "seconds_wall": time.perf_counter() - started,
        "training_seconds": training_seconds,
        "parameters": params,
        "bank_stats": bank_stats,
        "visits_min": int(visits.min()),
        "visits_max": int(visits.max()),
        "visits_sum": int(visits.sum()),
        "final_loss": history[-1]["loss"],
        "final_grad_norm": history[-1]["grad_norm"],
        "checkpoints": {str(step): sha(OUT / f"checkpoint_step{step}.pt") for step in STEPS},
        "last_sha256": sha(OUT / "last.pt"),
        "formal_finite_support_only": True,
        "full_pool_training": False,
        "generated_images": 0,
        "quality_goal_complete": False,
    }
    write_json(OUT / "complete.json", complete)
    print(json.dumps(complete, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
