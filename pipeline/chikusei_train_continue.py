"""Resume the frozen Chikusei 4D run to a protocol-defined checkpoint."""

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from chikusei_train_stability import d4, ids_for


HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"assets/experiments\hsi_generation_experiments_20260603")
import c64_32base_train as old


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lr_for(step):
    return 1e-4 if step <= 3200 or 4001 <= step <= 12800 else 1e-5


def main(protocol_path, out):
    if out.exists():
        raise FileExistsError(out)
    p = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_continuation"
    assert p["effective_batch"] == p["microbatch"] * p["accumulation"] == 16
    parent = json.loads((HERE / p["parent_result"]).read_text(encoding="utf-8"))
    assert parent["status"] == "complete" and not parent["sealed_test_pixels_accessed"]
    parent_checkpoint_path = HERE / p["parent_checkpoint"]
    parent_sha = sha(parent_checkpoint_path)
    if "checkpoint_sha256" in parent and isinstance(parent["checkpoint_sha256"], dict):
        assert parent_sha == parent["checkpoint_sha256"][str(p["start_update_exclusive"])]
    target_path = HERE / p["target_file"]
    bank = torch.load(target_path, map_location="cpu", weights_only=True, mmap=True)["train_z4"].float().cuda()
    assert bank.shape == (805, 4, 128, 128) and torch.isfinite(bank).all()
    out.mkdir()
    (out / "source.json").write_text(json.dumps({"protocol_sha256": sha(protocol_path),
        "parent_checkpoint_sha256": parent_sha, "target_sha256": sha(target_path),
        "sealed_test_pixels_accessed": False}, indent=2), encoding="utf-8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    author = old.F.module()
    network = author.UNet(**dict(old.CONFIG4, image_size=128))
    diffusion = author.GaussianDiffusion(network, image_size=128, channels=4,
                                         loss_type="l1", conditional=False).cuda()
    diffusion.set_loss("cuda")
    diffusion.set_new_noise_schedule(old.SCHEDULE, "cuda")
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=1e-4)
    checkpoint = torch.load(parent_checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == p["start_update_exclusive"]
    diffusion.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    ema = {key: value.to("cuda") for key, value in checkpoint["ema_model"].items()}
    visits = checkpoint["visits"].clone()
    del checkpoint
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    history = []
    hashes = {}
    for step in range(p["start_update_exclusive"] + 1, p["stop_update_inclusive"] + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_for(step)
        indices = ids_for(step, len(bank), p["effective_batch"], p["seed"])
        selected = d4(bank[indices.cuda()], indices, step, p["seed"])
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(p["seed"] * 100000 + step)
        loss_value = 0.0
        for part in torch.chunk(selected, p["accumulation"], dim=0):
            loss = diffusion({"Abu": part}) / part.numel() / p["accumulation"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss nonfinite at update {step}")
            loss.backward()
            loss_value += float(loss.detach())
        gradient = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), p["clip_grad_norm"])
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"gradient nonfinite at update {step}")
        optimizer.step()
        with torch.no_grad():
            for key, value in diffusion.state_dict().items():
                if torch.is_floating_point(value):
                    ema[key].mul_(p["ema"]).add_(value.detach(), alpha=1-p["ema"])
                else:
                    ema[key].copy_(value)
        visits[indices] += 1
        if step % 20 == 0:
            history.append({"step": step, "loss": loss_value,
                            "gradient_norm": float(gradient), "lr": lr_for(step)})
        if step % 200 == 0:
            status = {"step": step, "target": p["stop_update_inclusive"],
                      "loss": loss_value, "gradient_norm": float(gradient),
                      "learning_rate": lr_for(step),
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                      "elapsed_seconds": time.perf_counter() - start}
            (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(json.dumps(status), flush=True)
        if step in p["checkpoints"]:
            path = out / f"checkpoint_step{step}.pt"
            temp = path.with_suffix(".tmp")
            torch.save({"model": diffusion.state_dict(), "ema_model": ema,
                        "optimizer": optimizer.state_dict(), "step": step,
                        "visits": visits, "protocol_sha256": sha(protocol_path),
                        "parent_checkpoint_sha256": parent_sha}, temp)
            temp.replace(path)
            hashes[str(step)] = sha(path)
    peak = torch.cuda.max_memory_reserved() / 2**30
    checks = {"finite": all(np.isfinite(h["loss"]) and np.isfinite(h["gradient_norm"]) for h in history),
              "memory": peak <= p["gate"]["peak_reserved_gib_max"],
              "visits": int((visits > 0).sum()) >= p["gate"]["visited_train_patches_min"],
              "steps": history[-1]["step"] == p["stop_update_inclusive"]}
    result = {"status": "complete", "decision": "ready_for_image_review" if all(checks.values()) else "stop_training",
              "checks": checks, "steps": p["stop_update_inclusive"],
              "history_every_20": history, "peak_reserved_gib": peak,
              "elapsed_seconds": time.perf_counter() - start,
              "visits_sum": int(visits.sum()), "visited_train_patches": int((visits > 0).sum()),
              "checkpoint_sha256": hashes, "parent_checkpoint_sha256": parent_sha,
              "protocol_sha256": sha(protocol_path), "target_sha256": sha(target_path),
              "sealed_test_pixels_accessed": False}
    (out / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "checks", "steps", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    arguments = argparse.ArgumentParser()
    arguments.add_argument("--protocol", required=True)
    arguments.add_argument("--out", required=True)
    args = arguments.parse_args()
    protocol_path = HERE / args.protocol
    out = HERE / args.out
    try:
        main(protocol_path, out)
    except Exception:
        out.mkdir(exist_ok=True)
        (out / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2), encoding="utf-8")
        raise
