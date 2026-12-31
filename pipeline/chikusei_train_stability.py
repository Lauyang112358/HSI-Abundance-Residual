"""Real Chikusei 128px 4D diffusion 200-update stability and throughput check."""

import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
P = HERE / "chikusei_train_stability_protocol_20260930.json"
OUT = HERE / "chikusei_train_stability_20260930"
sys.path.insert(0, r"assets/experiments\hsi_generation_experiments_20260603")
import c64_32base_train as old


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_for(step, count, batch, seed):
    batches = math.ceil(count / batch)
    epoch, within = divmod(step - 1, batches)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + epoch))
    return order[within * batch:(within + 1) * batch]


def d4(samples, indices, step, seed):
    result = []
    for sample, index in zip(samples, indices.tolist()):
        code = (seed + step + int(index)) % 8
        transformed = torch.rot90(sample, code % 4, dims=(-2, -1))
        if code >= 4:
            transformed = torch.flip(transformed, dims=(-1,))
        result.append(transformed)
    return torch.stack(result)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(P.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_training" and p["microbatch"] * p["gradient_accumulation"] == 16
    projection = json.loads((HERE / p["projection_result"]).read_text(encoding="utf-8"))
    assert projection["decision"] == "projected_4d_targets_ready" and not projection["sealed_test_pixels_accessed"]
    target_path = HERE / p["target_file"]
    assert projection["target_sha256"] == sha(target_path)
    targets = torch.load(target_path, map_location="cpu", weights_only=True, mmap=True)
    bank = targets["train_z4"].float()
    assert bank.shape == (805, 4, 128, 128) and torch.isfinite(bank).all()
    OUT.mkdir()
    (OUT / "source.json").write_text(json.dumps({"protocol_sha256": sha(P),
        "target_sha256": sha(target_path), "sealed_test_pixels_accessed": False}, indent=2), encoding="utf-8")
    seed = p["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    author = old.F.module()
    config = dict(old.CONFIG4, image_size=128)
    network = author.UNet(**config)
    author.init_weights(network, init_type="orthogonal")
    diffusion = author.GaussianDiffusion(network, image_size=128, channels=4,
                                         loss_type="l1", conditional=False).cuda()
    diffusion.set_loss("cuda")
    diffusion.set_new_noise_schedule(old.SCHEDULE, "cuda")
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=1e-4)
    ema = {k: v.detach().clone() for k, v in diffusion.state_dict().items()}
    count = sum(param.numel() for param in diffusion.parameters())
    visits = torch.zeros(len(bank), dtype=torch.int32)
    bank = bank.cuda()
    losses, gradients, durations = [], [], []
    torch.cuda.reset_peak_memory_stats()
    wall_start = time.perf_counter()
    for step in range(1, p["updates"] + 1):
        step_start = time.perf_counter()
        indices = ids_for(step, len(bank), p["effective_batch"], seed)
        selected = d4(bank[indices.cuda()], indices, step, seed)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(seed * 100000 + step)
        parts = torch.chunk(selected, p["gradient_accumulation"], dim=0)
        one_loss = 0.0
        for part in parts:
            loss = diffusion({"Abu": part}) / part.numel() / len(parts)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            one_loss += float(loss.detach())
        gradient = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"Nonfinite gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            for key, value in diffusion.state_dict().items():
                if torch.is_floating_point(value):
                    ema[key].mul_(p["ema"]).add_(value.detach(), alpha=1-p["ema"])
                else:
                    ema[key].copy_(value)
        visits[indices] += 1
        losses.append(one_loss)
        gradients.append(float(gradient))
        durations.append(time.perf_counter() - step_start)
        if step <= 4 or step % 20 == 0:
            status = {"step": step, "updates": p["updates"], "loss": one_loss,
                      "gradient_norm_before_clip": float(gradient),
                      "mean_step_seconds": float(np.mean(durations)),
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                      "elapsed_seconds": time.perf_counter() - wall_start}
            (OUT / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(json.dumps(status), flush=True)
    checkpoint = OUT / "checkpoint_step200.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"model": diffusion.state_dict(), "ema_model": ema,
                "optimizer": optimizer.state_dict(), "step": p["updates"],
                "visits": visits, "protocol_sha256": sha(P),
                "target_sha256": sha(target_path)}, temporary)
    temporary.replace(checkpoint)
    ratio = float(np.mean(losses[-20:]) / np.mean(losses[:20]))
    peak = torch.cuda.max_memory_reserved() / 2**30
    gate = p["stability_gate"]
    checks = {"finite_losses": bool(np.isfinite(losses).all()),
              "finite_gradients": bool(np.isfinite(gradients).all()),
              "memory": peak <= gate["peak_reserved_gib_max"],
              "loss_stability": ratio <= gate["last_20_loss_over_first_20_max"],
              "full_bank_eligible": len(bank) == 805}
    result = {"status": "complete", "decision": "continue_to_2k" if all(checks.values()) else "stop_training",
              "checks": checks, "parameters": count, "updates": p["updates"],
              "effective_batch": p["effective_batch"], "first20_loss": float(np.mean(losses[:20])),
              "last20_loss": float(np.mean(losses[-20:])), "loss_ratio": ratio,
              "peak_reserved_gib": peak, "mean_step_seconds": float(np.mean(durations)),
              "estimated_2000_updates_hours": float(np.mean(durations) * 2000 / 3600),
              "estimated_60000_updates_hours": float(np.mean(durations) * 60000 / 3600),
              "visits_sum": int(visits.sum()), "visited_train_patches": int((visits > 0).sum()),
              "checkpoint_sha256": sha(checkpoint), "protocol_sha256": sha(P),
              "target_sha256": sha(target_path), "sealed_test_pixels_accessed": False,
              "interpretation": "Stability and throughput only; no generated images inspected"}
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "checks", "parameters", "loss_ratio", "peak_reserved_gib", "mean_step_seconds", "estimated_60000_updates_hours")}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        (OUT / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2), encoding="utf-8")
        raise
