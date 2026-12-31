"""P35: test the missing A32->A64 physical abundance pyramid representation."""
from __future__ import annotations

import hashlib
import json
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from chikusei_5e_affine_preflight import project_box_sum1
from psprd_p0_multiscale_audit import strict_abundance

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p35_32to64_node_exchange_protocol_20261002.json"
OUT = HERE / "psprd_p35_32to64_node_exchange_audit_20261002"


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def make_banks(source: torch.Tensor, target: dict, device: str):
    parents, fine, residuals = [], [], []
    with torch.no_grad():
        for first in range(0, len(source), 8):
            a128 = strict_abundance(source[first:first + 8].float(), target, device)
            a32 = F.adaptive_avg_pool2d(a128, (32, 32))
            a64 = F.adaptive_avg_pool2d(a128, (64, 64))
            up = F.interpolate(a32, (64, 64), mode="bilinear", align_corners=False)
            parents.append(up.cpu()); fine.append(a64.cpu()); residuals.append((a64 - up).cpu())
    return torch.cat(parents), torch.cat(fine), torch.cat(residuals)


def rank_exchange(residual: torch.Tensor, rank: int):
    flat = residual.permute(0, 2, 3, 1).reshape(-1, 5)
    remainder = flat.clone(); approximation = torch.zeros_like(flat)
    topology, strengths = [], []
    rows = torch.arange(len(flat))
    for _ in range(rank):
        source = remainder.argmin(1); destination = remainder.argmax(1)
        strength = ((remainder[rows, destination] - remainder[rows, source]) / 2).clamp_min(0)
        component = torch.zeros_like(flat)
        component[rows, destination] = strength
        component[rows, source] = -strength
        approximation += component; remainder -= component
        topology.append(source * 4 + destination - (destination > source).long())
        strengths.append(strength)
    approximation = approximation.reshape(len(residual), 64, 64, 5).permute(0, 3, 1, 2)
    # Remove everything already representable by the A32 parent.
    approximation -= F.interpolate(F.avg_pool2d(approximation, 2), (64, 64), mode="bilinear", align_corners=False)
    approximation -= approximation.mean(1, keepdim=True)
    return approximation, torch.stack(topology, 1), torch.stack(strengths, 1)


def correlation(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.flatten().double(); y = y.flatten().double(); x -= x.mean(); y -= y.mean()
    return float((x * y).sum() / (x.square().sum().sqrt() * y.square().sum().sqrt()).clamp_min(1e-12))


def evaluate(parent, fine, residual, approximation, target):
    error = (approximation - residual).square().mean(); zero = residual.square().mean()
    real_gradient = torch.cat(((residual[:, :, :, 1:] - residual[:, :, :, :-1]).flatten(2),
                               (residual[:, :, 1:, :] - residual[:, :, :-1, :]).flatten(2)), 2)
    pred_gradient = torch.cat(((approximation[:, :, :, 1:] - approximation[:, :, :, :-1]).flatten(2),
                               (approximation[:, :, 1:, :] - approximation[:, :, :-1, :]).flatten(2)), 2)
    projected = project_box_sum1((parent + approximation).permute(0, 2, 3, 1).reshape(-1, 5), 0.0)
    projected = projected.reshape(len(parent), 64, 64, 5).permute(0, 3, 1, 2)
    endmembers = target["endmembers5"].float()
    real_cube = torch.einsum("kb,nkhw->nbhw", endmembers, fine)
    pred_cube = torch.einsum("kb,nkhw->nbhw", endmembers, projected)
    low = F.interpolate(F.avg_pool2d(approximation, 2), (64, 64), mode="bilinear", align_corners=False)
    return {
        "residual_mse": float(error),
        "residual_mse_over_zero": float(error / zero),
        "residual_energy_capture": float(1 - error / zero),
        "gradient_correlation": correlation(real_gradient, pred_gradient),
        "gradient_energy_ratio": float(pred_gradient.square().mean() / real_gradient.square().mean()),
        "spectral_mean_l1": float((pred_cube.mean((0, 2, 3)) - real_cube.mean((0, 2, 3))).abs().mean()),
        "low_frequency_leakage": float(low.square().mean() / approximation.square().mean().clamp_min(1e-12)),
        "physical_sum_max_abs": float((projected.sum(1) - 1).abs().max()),
        "physical_min": float(projected.min())
    }


def rgb(abundance: torch.Tensor, target: dict) -> torch.Tensor:
    cube = torch.einsum("kb,khw->bhw", target["endmembers5"].float(), abundance)
    bands = torch.tensor([76, 44, 18])
    image = cube[bands].permute(1, 2, 0)
    # endmembers5 is already normalized to [0,1]; spectral_low/high retains
    # raw sensor units and must not be mixed with this decoded visualization.
    return image.clamp(0, 1).pow(0.75)


def render(parent, fine, approximation, target):
    projected = project_box_sum1((parent + approximation).permute(0, 2, 3, 1).reshape(-1, 5), 0.0)
    projected = projected.reshape(len(parent), 64, 64, 5).permute(0, 3, 1, 2)
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    labels = ["A32 upsample", "real A64", "rank-2 A64", "residual magnitude"]
    for col in range(8):
        items = [rgb(parent[col], target), rgb(fine[col], target), rgb(projected[col], target),
                 (fine[col] - parent[col]).square().sum(0).sqrt()]
        for row, item in enumerate(items):
            axes[row, col].imshow(item, cmap="magma" if row == 3 else None)
            axes[row, col].axis("off")
            if col == 0: axes[row, col].set_ylabel(labels[row])
    fig.tight_layout(); fig.savefig(OUT / "first8_representation.png", dpi=170); plt.close(fig)


def main():
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_audit" and not OUT.exists()
    target_path = HERE / p["target_file"]; assert sha(target_path) == p["target_sha256"]
    OUT.mkdir(); target = torch.load(target_path, map_location="cpu", weights_only=True, mmap=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    banks = {"train": make_banks(target["train_z4"], target, device),
             "development": make_banks(target["development_z4"], target, device)}
    rows, representation = {}, {}
    dev_rank2 = None
    for rank in p["ranks"]:
        rows[f"rank{rank}"] = {}
        for split, (parent, fine, residual) in banks.items():
            approximation, topology, strength = rank_exchange(residual, rank)
            rows[f"rank{rank}"][split] = evaluate(parent, fine, residual, approximation, target)
            if split == "development":
                representation[f"rank{rank}_active_pair_classes"] = int(torch.unique(topology).numel())
                representation[f"rank{rank}_strength_mean"] = float(strength.mean())
                representation[f"rank{rank}_strength_q90"] = float(torch.quantile(strength, .9))
                if rank == 2: dev_rank2 = (parent, fine, approximation)
    dev = rows["rank2"]["development"]; train = rows["rank2"]["train"]
    transfer = dev["residual_mse"] / train["residual_mse"]; g = p["gates_for_rank2"]
    checks = {
        "residual_reconstruction": dev["residual_mse_over_zero"] <= g["development_residual_mse_over_zero_max"],
        "gradient_correlation": dev["gradient_correlation"] >= g["development_gradient_correlation_min"],
        "gradient_energy": g["development_gradient_energy_ratio_min"] <= dev["gradient_energy_ratio"] <= g["development_gradient_energy_ratio_max"],
        "spectral_mean": dev["spectral_mean_l1"] <= g["development_spectral_mean_l1_max"],
        "coarse_orthogonality": dev["low_frequency_leakage"] <= g["development_low_frequency_leakage_max"],
        "train_development_transfer": g["development_over_train_mse_ratio_min"] <= transfer <= g["development_over_train_mse_ratio_max"],
        "physical_sum": dev["physical_sum_max_abs"] <= g["physical_sum_max_abs_max"],
        "physical_nonnegative": dev["physical_min"] >= g["physical_min_min"]
    }
    render(*dev_rank2, target)
    result = {"status": "complete", "decision": "authorize_a64_strength_determinism_audit" if all(checks.values()) else "stop_a64_branch",
              "checks": checks, "rows": rows, "representation": representation,
              "development_over_train_rank2_mse": transfer, "device": device,
              "protocol_sha256": sha(PROTOCOL), "target_sha256": sha(target_path),
              "sealed_test_pixels_accessed": False, "claim_boundary": p["claim_boundary"]}
    write(OUT / "complete.json", result); print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try: main()
    except Exception:
        OUT.mkdir(exist_ok=True); write(OUT / "failure.json", {"traceback": traceback.format_exc()}); raise
