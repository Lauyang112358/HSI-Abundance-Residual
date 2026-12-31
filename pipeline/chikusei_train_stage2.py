"""Resume fixed Chikusei real-data run at update 200; stop at 2000."""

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
P = HERE / "chikusei_train_stage2_protocol_20260930.json"
OUT = HERE / "chikusei_train_stage2_20260930"
sys.path.insert(0, r"assets/experiments\hsi_generation_experiments_20260603")
import c64_32base_train as old


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(step, diffusion, ema, optimizer, visits, parent_sha):
    path = OUT / f"checkpoint_step{step}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"model": diffusion.state_dict(), "ema_model": ema,
                "optimizer": optimizer.state_dict(), "step": step,
                "visits": visits, "protocol_sha256": sha(P),
                "parent_checkpoint_sha256": parent_sha}, temporary)
    temporary.replace(path)
    return sha(path)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(P.read_text(encoding="utf-8"))
    parent = json.loads((HERE / p["parent_result"]).read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_continuation"
    assert parent["decision"] == "continue_to_2k" and parent["updates"] == 200
    parent_checkpoint_path = HERE / p["parent_checkpoint"]
    parent_sha = sha(parent_checkpoint_path)
    assert parent_sha == parent["checkpoint_sha256"]
    first_protocol = json.loads((HERE / "chikusei_train_stability_protocol_20260930.json").read_text(encoding="utf-8"))
    bank_path = HERE / first_protocol["target_file"]
    assert parent["target_sha256"] == sha(bank_path)
    bank = torch.load(bank_path, map_location="cpu", weights_only=True, mmap=True)["train_z4"].float().cuda()
    assert bank.shape == (805, 4, 128, 128)
    OUT.mkdir()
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
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=p["learning_rate"])
    checkpoint = torch.load(parent_checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == p["start_update_exclusive"]
    diffusion.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    ema = {key: value.to("cuda") for key, value in checkpoint["ema_model"].items()}
    visits = checkpoint["visits"].clone()
    del checkpoint
    history = []
    hashes = {}
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(p["start_update_exclusive"] + 1, p["stop_update_inclusive"] + 1):
        indices = ids_for(step, len(bank), p["effective_batch"], p["seed"])
        selected = d4(bank[indices.cuda()], indices, step, p["seed"])
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(p["seed"] * 100000 + step)
        loss_value = 0.0
        for part in torch.chunk(selected, p["accumulation"], dim=0):
            loss = diffusion({"Abu": part}) / part.numel() / p["accumulation"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss nonfinite at {step}")
            loss.backward()
            loss_value += float(loss.detach())
        gradient = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), p["clip_grad_norm"])
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"gradient nonfinite at {step}")
        optimizer.step()
        with torch.no_grad():
            for key, value in diffusion.state_dict().items():
                if torch.is_floating_point(value):
                    ema[key].mul_(p["ema"]).add_(value.detach(), alpha=1-p["ema"])
                else:
                    ema[key].copy_(value)
        visits[indices] += 1
        if step % 20 == 0:
            history.append({"step": step, "loss": loss_value, "gradient_norm": float(gradient)})
        if step % 100 == 0:
            status = {"step": step, "stop_update": p["stop_update_inclusive"],
                      "loss": loss_value, "gradient_norm": float(gradient),
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                      "elapsed_seconds": time.perf_counter() - start}
            (OUT / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(json.dumps(status), flush=True)
        if step in p["checkpoints"]:
            hashes[str(step)] = save(step, diffusion, ema, optimizer, visits, parent_sha)
    peak = torch.cuda.max_memory_reserved() / 2**30
    checks = {"finite": all(np.isfinite(h["loss"]) and np.isfinite(h["gradient_norm"]) for h in history),
              "memory": peak <= p["gate"]["peak_reserved_gib_max"],
              "visits": int((visits > 0).sum()) >= p["gate"]["visited_train_patches_min"],
              "steps": history[-1]["step"] == p["stop_update_inclusive"]}
    result = {"status": "complete", "decision": "ready_for_first_pure_noise_review" if all(checks.values()) else "stop_training",
              "checks": checks, "steps": p["stop_update_inclusive"], "history_every_20": history,
              "peak_reserved_gib": peak, "elapsed_seconds": time.perf_counter() - start,
              "visits_sum": int(visits.sum()), "visited_train_patches": int((visits > 0).sum()),
              "checkpoint_sha256": hashes, "parent_checkpoint_sha256": parent_sha,
              "protocol_sha256": sha(P), "sealed_test_pixels_accessed": False}
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "checks", "elapsed_seconds", "visited_train_patches")}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        (OUT / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2), encoding="utf-8")
        raise
