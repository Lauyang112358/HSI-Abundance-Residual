"""Block-level train/development epsilon probe for C156 checkpoints."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsi_research_v2 import c156_matched_representation_train as TR

DIAG = ROOT / "diagnostics"
TRAIN = DIAG / "c156_matched_representation_train_20260924"
TARGET = DIAG / "c155_split_safe_latent_targets_20260924/targets.pt"
OUT = DIAG / "c159_denoising_generalization_probe_20260924"
TIMES = (10, 100, 500, 900)
SEEDS = (15913, 15929)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.no_grad()
def probe(model, bank, seed):
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    clean = bank.cuda()
    noise = torch.randn(clean.shape, device="cuda", generator=rng)
    rows = {}
    for t in TIMES:
        alpha = model.alphas_cumprod[t]
        level = torch.sqrt(alpha)
        x = level*clean + torch.sqrt(1-alpha)*noise
        eps_losses = []
        x0_losses = []
        for xx, nn, truth in zip(x.split(8), noise.split(8), clean.split(8)):
            level_batch = torch.full((len(xx), 1), float(level), device="cuda", dtype=xx.dtype)
            estimate = model.denoise_fn(xx, level_batch)
            x0 = (xx - torch.sqrt(1-alpha)*estimate)/level
            eps_losses.extend(((estimate-nn)**2).mean(dim=(1,2,3)).cpu().tolist())
            x0_losses.extend(((x0-truth)**2).mean(dim=(1,2,3)).cpu().tolist())
        rows[str(t)] = dict(epsilon_mse=float(np.mean(eps_losses)),
                            x0_mse=float(np.mean(x0_losses)))
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    assert json.loads((TRAIN / "complete.json").read_text(encoding="utf-8"))["status"] == "complete"
    TR.setup()
    bank = torch.load(TARGET, map_location="cpu", weights_only=True, mmap=True)
    # C141 enumerates 25 overlapping patches per spatial block; index 12 is
    # the center 64px patch. Blocks, not neighboring patches, are the units.
    train_idx = 12 + 25*torch.arange(46)
    dev_idx = 12 + 25*torch.arange(15)
    paths = [TRAIN / arm / f"checkpoint_step{step}.pt"
             for arm in ("latent4", "abundance9") for step in (1000, 4000)]
    protocol = dict(status="frozen_before_probe", timesteps=TIMES,
                    noise_seeds=SEEDS, train_blocks=46, development_blocks=15,
                    center_index_within_block=12,
                    states=["step1000_ema", "step4000_raw", "step4000_ema"],
                    per_pixel_loss_normalized_by_channel=True,
                    target_sha256=sha(TARGET),
                    checkpoint_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
                    test_access=False,
                    interpretation="short-training diagnostic; does not establish architecture limits")
    OUT.mkdir(parents=True)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    summary = {}
    for arm, channels in (("latent4", 4), ("abundance9", 9)):
        model, _ = TR.build(channels)
        train = bank["train_z"+str(channels)][train_idx].float()
        dev = bank["development_z"+str(channels)][dev_idx].float()
        states = {}
        for step, key in ((1000, "ema_model"), (4000, "model"), (4000, "ema_model")):
            state = torch.load(TRAIN / arm / f"checkpoint_step{step}.pt",
                               map_location="cpu", weights_only=True, mmap=True)
            model.load_state_dict(state[key])
            label = f"step{step}_" + ("ema" if key == "ema_model" else "raw")
            trials = {part: [probe(model, data, seed) for seed in SEEDS]
                      for part, data in (("train", train), ("development", dev))}
            states[label] = {part: {str(t): {metric: float(np.mean([trial[str(t)][metric]
                                                                 for trial in by_seed]))
                                               for metric in ("epsilon_mse", "x0_mse")}
                                    for t in TIMES}
                             for part, by_seed in trials.items()}
            del state
            (OUT / "status.json").write_text(json.dumps(dict(arm=arm, state=label), indent=2), encoding="utf-8")
        summary[arm] = states
        del model
        torch.cuda.empty_cache()
    result = dict(status="complete", metrics=summary,
                  protocol_sha256=sha(OUT / "protocol.json"))
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    compact = {arm: {state: {part: {t:val["epsilon_mse"] for t,val in timing.items()}
                            for part,timing in parts.items()}
                    for state,parts in states.items()}
               for arm,states in summary.items()}
    print(json.dumps(compact), flush=True)


if __name__ == "__main__":
    main()
