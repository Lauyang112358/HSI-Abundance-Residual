"""Resolution-only coarse prior test against the completed same-recipe C181."""
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import c200_guidance32_confirmation as C200
import c203_conditional_refiner_finetune as C203

C181, TR = C200.C181, C200.TR
sha, write = C203.sha, C203.write
OUT = Path(__file__).resolve().parent / "c211_train_only_coarse16_20260926"
REVIEW = OUT.parent / "c212_learned_coarse16_review_20260926"
CONFIG = dict(C181.CONFIG, image_size=16, attn_res=[16])


def build():
    torch.manual_seed(C181.SEED)
    author = C181.F.module()
    net = author.UNet(**CONFIG)
    author.init_weights(net, init_type="orthogonal")
    model = author.GaussianDiffusion(net, image_size=16, channels=4, loss_type="l1", conditional=False).cuda()
    model.set_loss("cuda")
    model.set_new_noise_schedule(C181.SCHEDULE, "cuda")
    return model


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    REVIEW.mkdir(parents=True, exist_ok=True)
    p = {"status": "frozen_before_training", "training_steps": 8000, "batch": C181.BATCH,
         "seed": C181.SEED, "ema": C181.EMA, "configuration": CONFIG,
         "schedule": C181.SCHEDULE,
         "single_factor": "Native prior layout resolution8->16; attention stays in the same relative U-Net layer. Parameter tensors/initialization must exactly match fresh C181. High-res C163 unchanged.",
         "comparison": "Reuse completed C181 same8000steps, same train-only source, order/D4, seed, optimizer and LR schedule. Equal optimizer steps and parameter count, not equal FLOPs. Gaussian tensor dimensions differ, so training noise realizations cannot be called identical.",
         "training_data": "C141 train1150 overlapping patches from46 independent blocks, pool4 of train_z4. No development or test pixels in training.",
         "learning_rate": "1e-4 steps1..6000,1e-5 steps6001..8000",
         "checkpoint": "step8000 EMA only for selection; step2000/5000 retained for provenance, not post-hoc choice",
         "c141_test_pixels_accessed": False,
         "input_sha256": {str(x): sha(x) for x in (C181.TARGET, Path(C181.__file__), C200.LOW_CKPT)},
         "script_sha256": sha(Path(__file__))}
    dest = OUT / "protocol.json"
    if not dest.exists():
        write(dest, p)
    else:
        assert json.loads(dest.read_text(encoding="utf-8")) == p
    assert not (OUT / "complete.json").exists()
    q = {"status": "frozen_before_training_results", "seed": 21213, "n": 16, "start_t": 900,
         "primary": ["C181_8_guided", "C211_16_guided"],
         "fixed": "step8000 EMA priors, full1000-step low-res DDPM, frozen C163900->0 with C210 fixed smooth layout correction, same initial/tail high-res Gaussian noise,5E decoder,C145 evaluator,all375 development references/15blocks. No oracle inputs, no colour calibration.",
         "initial_noise": "shared16x16 Gaussian, coarse8 initial noise formed by2*avg_pool2 so each marginal remainsN(0,1). Both priors have1000steps; their reverse noise is likewise coupled at each timestep with2*avg_pool2.",
         "screen": {"kid_additive_max": .03, "frechet_additive_max": 2., "recall_ratio_min": .90,
                    "hf_distance_additive_max": .05, "spectral_ratio_max": 1.10,
                    "scene_js_ratio_max": 1.10, "projection_l1_max": .003,
                    "own_layout_mse_max": .001, "near_copy_proxy_max": 0.,
                    "visual": "majority of all16 random samples have more coherent recognizable roads/buildings; no texture/colour collapse or clear new artifacts"},
         "limitations": "n16 development screen, not paper ranking. Correlated references represent15 independent spatial blocks; classifier/copy scores are proxies. New seed is not new independent reference data.",
         "decision": "Only if numerical and full visual criteria pass freeze independentn64 development confirmation. Otherwise retain C163, stop expansion and diagnose whether failure is coarse prior or high-res transfer; no automatic large-model retraining.",
         "c141_test_pixels_accessed": False}
    dest = REVIEW / "protocol.json"
    if not dest.exists():
        write(dest, q)
    else:
        assert json.loads(dest.read_text(encoding="utf-8")) == q
    return p


def main():
    p = protocol()
    write(OUT / "runtime.json", {"pid": os.getpid(), "parent_pid": os.getppid(), "script": str(Path(__file__).resolve())})
    TR.setup()
    started = time.perf_counter()
    bank = F.avg_pool2d(torch.load(C181.TARGET, map_location="cpu", weights_only=True, mmap=True)["train_z4"].float(), 4).cuda()
    assert bank.shape == (1150, 4, 16, 16)
    model = build()
    control = C181.build()
    a, b = model.state_dict(), control.state_dict()
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key
    parameters = sum(v.numel() for v in model.parameters())
    assert parameters == 1460356
    del control, a, b
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    visits = torch.zeros(len(bank), dtype=torch.int64)
    history = []
    for step in range(1, 8001):
        ids = C181.ids_for(step, len(bank))
        x = C181.d4(bank[ids.cuda()], ids, step)
        lr = 1e-4 if step <= 6000 else 1e-5
        for group in opt.param_groups:
            group["lr"] = lr
        torch.manual_seed(C181.SEED * 100000 + step)
        np.random.seed((C181.SEED * 100000 + step) % (2**32 - 1))
        opt.zero_grad(set_to_none=True)
        loss = model({"Abu": x}) / x.numel()
        assert torch.isfinite(loss)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        assert torch.isfinite(grad)
        opt.step()
        with torch.no_grad():
            for key, value in model.state_dict().items():
                if torch.is_floating_point(value):
                    ema[key].mul_(C181.EMA).add_(value.detach(), alpha=1-C181.EMA)
                else:
                    ema[key].copy_(value)
        visits[ids] += 1
        if step <= 4 or step % 200 == 0:
            row = {"step": step, "loss": float(loss.detach()), "grad_norm": float(grad), "lr": lr,
                   "elapsed_seconds": time.perf_counter() - started}
            history.append(row)
            write(OUT / "status.json", row)
        if step in (2000, 5000, 8000):
            path = OUT / f"checkpoint_step{step}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "ema_model": ema, "optimizer": opt.state_dict(),
                        "step": step, "protocol": p, "history": history, "visits": visits}, temporary)
            temporary.replace(path)
    result = {"status": "complete", "steps": 8000, "parameters": parameters,
              "initial_state_identical_to_fresh_C181": True, "seconds": time.perf_counter() - started,
              "visits_min": int(visits.min()), "visits_max": int(visits.max()), "loss_final": history[-1]["loss"],
              "checkpoint_sha256": sha(OUT / "checkpoint_step8000.pt"),
              "protocol_sha256": sha(OUT / "protocol.json"), "c141_test_pixels_accessed": False}
    write(OUT / "complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        write(OUT / "failure.json", {"error": traceback.format_exc()})
        raise
