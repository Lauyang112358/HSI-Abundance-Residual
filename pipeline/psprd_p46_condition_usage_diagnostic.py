"""Frozen read-only condition-swap diagnosis for three A64 checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import psprd_p40_a64_haar_diffusion_train as P40


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p46_condition_usage_protocol_20261003.json"
OUT = HERE / "psprd_p46_condition_usage_20261003"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_condition_usage_diagnostic"
    source_path = HERE / p["source_three_chain_protocol"]
    assert sha(source_path) == p["source_three_chain_protocol_sha256"]
    source = json.loads(source_path.read_text(encoding="utf-8"))
    assert [x["name"] for x in source["chains"]] == p["model_chains"]
    assert not OUT.exists()
    OUT.mkdir()
    torch.set_num_threads(2)
    target = torch.load(HERE / source["target_file"], map_location="cpu", weights_only=True, mmap=True)
    assert sha(HERE / source["target_file"]) == source["target_sha256"]
    ll, coeff, _ = P40.coeff_bank(target["development_z4"], target, "cuda")
    assert len(ll) == len(coeff) == p["development_samples"] == 36
    train_protocol = json.loads((HERE / source["p40_training_protocol"]).read_text(encoding="utf-8"))
    betas = torch.linspace(train_protocol["beta_start"], train_protocol["beta_end"], train_protocol["timesteps"])
    abar = torch.cumprod(1 - betas, 0)
    rows = {}
    with torch.no_grad():
        for chain in source["chains"]:
            assert sha(HERE / chain["detail_checkpoint"]) == chain["detail_checkpoint_sha256"]
            state = torch.load(HERE / chain["detail_checkpoint"], map_location="cpu", weights_only=True)
            model = P40.Net(train_protocol["base_channels"]).cuda().eval()
            model.load_state_dict(state["ema"])
            x0 = ((coeff - state["mean"]) / state["std"]).float()
            noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(p["noise_seed"]))
            chain_rows = {}
            for t in p["timesteps"]:
                a = abar[t]
                xt = (a.sqrt() * x0 + (1 - a).sqrt() * noise).cuda()
                eps = noise.cuda()
                tvec = torch.full((len(xt),), t, device="cuda", dtype=torch.long)
                correct = model(xt, tvec, ll.cuda())
                swapped = model(xt, tvec, torch.roll(ll, shifts=18, dims=0).cuda())
                correct_l1 = float((correct - eps).abs().mean())
                swapped_l1 = float((swapped - eps).abs().mean())
                chain_rows[str(t)] = {
                    "correct_epsilon_l1": correct_l1,
                    "swapped_epsilon_l1": swapped_l1,
                    "swap_minus_correct_l1": swapped_l1 - correct_l1,
                    "swap_relative_l1_change": swapped_l1 / max(correct_l1, 1e-12) - 1,
                    "prediction_rms": float(correct.square().mean().sqrt()),
                    "prediction_swap_difference_rms": float((swapped - correct).square().mean().sqrt()),
                }
            rows[chain["name"]] = chain_rows
            del model
            torch.cuda.empty_cache()
    report = {
        "status": "complete_posthoc_mechanism_diagnostic",
        "protocol_sha256": sha(PROTOCOL),
        "chains": rows,
        "all_swaps_increase_loss": bool(all(x["swap_minus_correct_l1"] > 0
                                           for chain in rows.values() for x in chain.values())),
        "test_pixels_accessed": False,
        "claim_boundary": p["claim_boundary"],
    }
    (OUT / "complete.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"all_swaps_increase_loss": report["all_swaps_increase_loss"],
                      "relative_loss_change": {name: {t: r["swap_relative_l1_change"]
                                                       for t, r in chain.items()}
                                               for name, chain in rows.items()}}, indent=2))


if __name__ == "__main__":
    main()
