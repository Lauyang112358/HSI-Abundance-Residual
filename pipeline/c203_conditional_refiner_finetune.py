"""Train-only preflight: teach the frozen-size 64x64 U-Net to read 8x8 layout.

The existing 4D noise pathway is copied exactly. Four new condition input
channels are zero-initialized, so step-0 behaviour matches C163.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"assets/experiments\hsi_generation_experiments_20260603")
sys.path.insert(0, str(ROOT))
from hsi_research_v2 import c156_matched_representation_train as TR
import v158_reference_recipe as AUTHOR

OUT = Path(__file__).resolve().parent / "c203_conditional_refiner_finetune_20260926"
BASE = ROOT / "diagnostics/c163_latent4_budget_continue_20260924/latent4/checkpoint_step24000.pt"
TARGET = ROOT / "diagnostics/c155_split_safe_latent_targets_20260924/targets.pt"
SEED = 20313
STEPS = 2000
BATCH = 8
LR = 1e-5
EMA = .9995
FIRST = "denoise_fn.downs.0.weight"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    if not path.exists():
        write(path, {"status": "frozen_before_training", "seed": SEED,
                     "training_steps": STEPS, "batch": BATCH, "learning_rate": LR,
                     "architecture": "C163 64x64 4D U-Net, first convolution input expanded 4->8; condition 4 channels first, noisy x 4 channels last; output remains 4D",
                     "initialization": "All old C163 EMA weights copied. Old first-conv 4-channel weights copied to noisy-x half, condition half zero. Exact step-0 forward identity checked with zero condition.",
                     "condition": "bilinear upsample of avg_pool8 of the same 4D train latent after D4 augmentation",
                     "objective": "author epsilon L1, same 2000-step schedule; author conditional=True path; no extra lowpass loss",
                     "data": "C141 training region only, 1150 overlapping patches from 46 independent blocks",
                     "optimizer": "Adam learning rate 1e-5, grad clip 1, EMA .9995",
                     "milestone": "fixed step2000 only; no development-based checkpoint selection",
                     "purpose": "trainability and oracle-condition signal preflight, not paper comparison; a matched unconditional fine-tune control is required for causal publication claim",
                     "c141_test_pixels_accessed": False,
                     "input_sha256": {str(x): sha(x) for x in (BASE, TARGET)},
                     "script_sha256": sha(Path(__file__))})
    p = json.loads(path.read_text(encoding="utf-8"))
    assert p["script_sha256"] == sha(Path(__file__)) and p["training_steps"] == STEPS
    assert p["c141_test_pixels_accessed"] is False
    for path, digest in p["input_sha256"].items():
        assert sha(path) == digest, path
    assert not (OUT / "complete.json").exists()
    return p


def build_conditional():
    torch.manual_seed(TR.SEED)
    author = AUTHOR.module()
    cfg = dict(in_channel=8, out_channel=4, inner_channel=64, norm_groups=32,
               channel_mults=[1, 2, 4, 8, 8], attn_res=[16],
               res_blocks=2, dropout=.2, image_size=64)
    net = author.UNet(**cfg)
    diffusion = author.GaussianDiffusion(net, image_size=64, channels=4,
                                         loss_type="l1", conditional=True).cuda()
    diffusion.set_loss("cuda")
    diffusion.set_new_noise_schedule(TR.SCHEDULE, "cuda")
    return diffusion, cfg


def initialize_from_base(model, base):
    old = base["ema_model"]
    new = model.state_dict()
    assert set(old) == set(new)
    for name, value in new.items():
        if name == FIRST:
            assert value.shape == (64, 8, 3, 3) and old[name].shape == (64, 4, 3, 3)
            value[:, :4].zero_()
            value[:, 4:].copy_(old[name])
        else:
            assert value.shape == old[name].shape, name
            value.copy_(old[name])
    model.load_state_dict(new)


def identity_check(model, base):
    old, _ = TR.build(4)
    old.load_state_dict(base["ema_model"])
    old_params = sum(q.numel() for q in old.parameters())
    old.eval()
    model.eval()
    x = torch.randn((2, 4, 64, 64), device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(SEED))
    level = torch.full((2, 1), float(old.sqrt_alphas_cumprod_prev[500]), device="cuda")
    with torch.no_grad():
        expected = old.denoise_fn(x, level)
        actual = model.denoise_fn(torch.cat((torch.zeros_like(x), x), dim=1), level)
    delta = float((expected - actual).abs().max())
    assert delta < 1e-4, delta
    del old
    return delta, old_params


def main():
    p = protocol()
    TR.setup()
    start = time.perf_counter()
    bank = torch.load(TARGET, map_location="cpu", weights_only=True, mmap=True)["train_z4"].float()
    assert bank.shape == (1150, 4, 64, 64)
    bank = bank.cuda()
    old = torch.load(BASE, map_location="cpu", weights_only=True, mmap=True)
    model, config = build_conditional()
    initialize_from_base(model, old)
    delta, old_params = identity_check(model, old)
    new_params = sum(q.numel() for q in model.parameters())
    assert new_params - old_params == 2304
    del old
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    visits = torch.zeros(len(bank), dtype=torch.int64)
    history = []
    for step in range(1, STEPS + 1):
        ids = TR.indices(step, len(bank))
        x = TR.d4(bank[ids.cuda()], ids, step)
        condition = F.interpolate(F.avg_pool2d(x, 8), size=(64, 64),
                                  mode="bilinear", align_corners=False)
        torch.manual_seed(SEED * 100000 + step)
        np.random.seed((SEED * 100000 + step) % (2**32 - 1))
        opt.zero_grad(set_to_none=True)
        loss = model({"Abu": x, "SR": condition}) / x.numel()
        assert torch.isfinite(loss)
        loss.backward()
        condition_grad = float(model.denoise_fn.downs[0].weight.grad[:, :4].norm())
        assert condition_grad > 0 and np.isfinite(condition_grad)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(grad)
        opt.step()
        with torch.no_grad():
            for name, value in model.state_dict().items():
                if torch.is_floating_point(value):
                    ema[name].mul_(EMA).add_(value.detach(), alpha=1 - EMA)
                else:
                    ema[name].copy_(value)
        visits[ids] += 1
        if step <= 2 or step % 100 == 0:
            row = {"step": step, "loss": float(loss.detach()),
                   "condition_input_grad_norm": condition_grad,
                   "condition_input_weight_norm": float(model.denoise_fn.downs[0].weight[:, :4].norm()),
                   "total_grad_norm": float(grad),
                   "elapsed_seconds": time.perf_counter() - start}
            history.append(row)
            write(OUT / "status.json", row)
    checkpoint = OUT / "checkpoint_step2000.pt"
    temp = checkpoint.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "ema_model": ema,
                "step": STEPS, "config": config, "protocol": p,
                "history": history, "visits": visits}, temp)
    temp.replace(checkpoint)
    result = {"status": "complete", "steps": STEPS, "parameters": new_params,
              "base_parameters": old_params, "added_parameters": new_params - old_params,
              "step0_identity_max_abs_error": delta,
              "condition_weight_norm_final": float(model.denoise_fn.downs[0].weight[:, :4].norm()),
              "condition_grad_norm_final": history[-1]["condition_input_grad_norm"],
              "loss_first": history[0]["loss"], "loss_final": history[-1]["loss"],
              "visits_min": int(visits.min()), "visits_max": int(visits.max()),
              "seconds": time.perf_counter() - start,
              "checkpoint_sha256": sha(checkpoint),
              "protocol_sha256": sha(OUT / "protocol.json"),
              "c141_test_pixels_accessed": False,
              "limitation": "Trainability preflight. Need oracle-layout and generated-layout fresh-seed review; no causal model-quality claim without a matched unconditional control."}
    write(OUT / "complete.json", result)
    print(json.dumps({"status": "complete", "seconds": result["seconds"],
                      "params_added": result["added_parameters"],
                      "identity_error": delta, "loss_first": result["loss_first"],
                      "loss_final": result["loss_final"]}), flush=True)


if __name__ == "__main__":
    main()
