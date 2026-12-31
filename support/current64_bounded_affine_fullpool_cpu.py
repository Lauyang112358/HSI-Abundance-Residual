"""CPU-only bounded-affine target diagnostic on V195 native64 train/validation pools.

No training, sampling, E refit, or output clipping in reconstruction metrics.
This streams existing tensors and records per-image metrics for the old simplex
target and two bounded signed-affine candidate targets.
"""
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from native_metrics import metrics


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "diagnostics/v195_native64_preparation_20260913/validated_data"
SRC = ROOT / "diagnostics/current64_bounded_affine_cpu_20260914"
OUT = ROOT / "diagnostics/current64_bounded_affine_fullpool_cpu_20260914"
SLACKS = [0.10, 0.20]
BATCH_IMAGES = 8


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def solve_box_sum1(flat_hsi, E, slack):
    lower = -float(slack)
    upper = 1.0 + float(slack)
    n = flat_hsi.shape[0]
    gram = E.T @ E
    cross = flat_hsi @ E
    hnorm = np.square(flat_hsi).sum(1)
    best = np.full(n, np.inf)
    best_w = np.zeros((n, E.shape[1]), dtype=np.float64)

    for pattern in itertools.product((0, 1, 2), repeat=E.shape[1]):
        fixed = np.zeros(E.shape[1], dtype=np.float64)
        free = []
        for j, status in enumerate(pattern):
            if status == 0:
                fixed[j] = lower
            elif status == 2:
                fixed[j] = upper
            else:
                free.append(j)
        remaining = 1.0 - fixed.sum()
        if not free:
            if abs(remaining) > 1e-10:
                continue
            w = np.broadcast_to(fixed, (n, E.shape[1])).copy()
            feasible = np.ones(n, dtype=bool)
        elif len(free) == 1:
            if remaining < lower - 1e-10 or remaining > upper + 1e-10:
                continue
            w = np.broadcast_to(fixed, (n, E.shape[1])).copy()
            w[:, free[0]] = remaining
            feasible = np.ones(n, dtype=bool)
        else:
            anchor = free[0]
            rest = free[1:]
            D = E[:, rest] - E[:, [anchor]]
            target = flat_hsi - E[:, anchor] * remaining - E @ fixed
            coeff = target @ np.linalg.pinv(D).T
            w = np.broadcast_to(fixed, (n, E.shape[1])).copy()
            w[:, rest] = coeff
            w[:, anchor] = remaining - coeff.sum(1)
            free_values = w[:, free]
            feasible = (free_values >= lower - 1e-9).all(1) & (free_values <= upper + 1e-9).all(1)
            if not feasible.any():
                continue
        cost = hnorm - 2.0 * (w * cross).sum(1) + ((w @ gram) * w).sum(1)
        update = feasible & (cost < best)
        best[update] = cost[update]
        best_w[update] = w[update]

    if not np.isfinite(best).all():
        raise RuntimeError(f"box solver failed for slack={slack}")
    return best_w


def affine_sum1(flat_hsi, E):
    D = E[:, 1:] - E[:, [0]]
    coeff = (flat_hsi - E[:, 0]) @ np.linalg.pinv(D).T
    return np.concatenate([1.0 - coeff.sum(1, keepdims=True), coeff], axis=1)


def decode(flat_w, E, n_images):
    return (flat_w @ E.T).reshape(n_images, 64, 64, E.shape[0]).transpose(0, 3, 1, 2)


def spectral_metrics(h, truth):
    pred = h.transpose(0, 2, 3, 1).reshape(h.shape[0], -1, h.shape[1]).astype(np.float64)
    ref = truth.transpose(0, 2, 3, 1).reshape(truth.shape[0], -1, truth.shape[1]).astype(np.float64)
    dot = (pred * ref).sum(2)
    denom = np.linalg.norm(pred, axis=2) * np.linalg.norm(ref, axis=2)
    sam = np.arccos(np.clip(dot / np.maximum(denom, 1e-12), -1.0, 1.0)).mean(1)
    pp = np.maximum(pred, 1e-12)
    qq = np.maximum(ref, 1e-12)
    pp = pp / pp.sum(2, keepdims=True)
    qq = qq / qq.sum(2, keepdims=True)
    sid = ((pp - qq) * (np.log(pp) - np.log(qq))).sum(2).mean(1)
    return {"sam": sam, "sid": sid}


def stat_from_values(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "q90": float(np.quantile(arr, 0.90)),
        "q95": float(np.quantile(arr, 0.95)),
        "q99": float(np.quantile(arr, 0.99)),
        "max": float(arr.max()),
    }


def coeff_accumulator():
    return {"count": 0, "negative": 0, "above_one": 0, "min": float("inf"), "max": float("-inf"), "sum_abs": 0.0}


def update_coeff(acc, w):
    sums = w.sum(1)
    acc["count"] += int(w.size)
    acc["negative"] += int((w < 0).sum())
    acc["above_one"] += int((w > 1).sum())
    acc["min"] = min(acc["min"], float(w.min()))
    acc["max"] = max(acc["max"], float(w.max()))
    acc["sum_abs"] += float(np.abs(sums - 1.0).sum())


def finalize_coeff(acc):
    pixels = acc["count"] // 5
    return {
        "min": acc["min"],
        "max": acc["max"],
        "negative_fraction": acc["negative"] / acc["count"],
        "above_one_fraction": acc["above_one"] / acc["count"],
        "sum_mae_to_one": acc["sum_abs"] / pixels,
    }


def process_split(name, abundance_tensor, raw_tensor, E):
    count = int(abundance_tensor.shape[0])
    per = {method: {} for method in ["simplex", "box_slack_0.10", "box_slack_0.20"]}
    coeffs = {method: coeff_accumulator() for method in ["simplex", "box_slack_0.10", "box_slack_0.20"]}
    active_projection_fraction = {0.10: [], 0.20: []}
    for start in range(0, count, BATCH_IMAGES):
        stop = min(start + BATCH_IMAGES, count)
        n = stop - start
        raw = raw_tensor[start:stop].double().numpy()
        simplex_w = abundance_tensor[start:stop].double().numpy()
        flat = raw.transpose(0, 2, 3, 1).reshape(-1, raw.shape[1])
        flat_simplex = simplex_w.transpose(0, 2, 3, 1).reshape(-1, E.shape[1])
        banks = {"simplex": np.einsum("bk,nkhw->nbhw", E, simplex_w)}
        weights = {"simplex": flat_simplex}

        affine = affine_sum1(flat, E)
        for slack in SLACKS:
            lower = -slack
            upper = 1.0 + slack
            violates = ((affine < lower) | (affine > upper)).any(1)
            w = affine.copy()
            if violates.any():
                w[violates] = solve_box_sum1(flat[violates], E, slack)
            method = f"box_slack_{slack:.2f}"
            banks[method] = decode(w, E, n)
            weights[method] = w
            active_projection_fraction[slack].append(float(violates.mean()))

        for method, h in banks.items():
            mm = metrics(h, raw)
            sm = spectral_metrics(h, raw)
            for key, arr in {**mm, **sm}.items():
                per[method].setdefault(key, []).extend(arr.tolist())
            update_coeff(coeffs[method], weights[method])

        write_json(OUT / "status.json", {"split": name, "images_done": stop, "images_total": count, "seconds": time.perf_counter() - STARTED})

    return {
        "count": count,
        "metrics": {method: {key: stat_from_values(values) for key, values in vals.items()} for method, vals in per.items()},
        "coefficient_stats": {method: finalize_coeff(acc) for method, acc in coeffs.items()},
        "active_projection_fraction": {f"slack_{slack:.2f}": stat_from_values(values) for slack, values in active_projection_fraction.items()},
        "per_image": per,
    }


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    sources = [
        Path(__file__),
        DATA / "data.pt",
        DATA / "raw_data.pt",
        SRC / "review_complete.json",
        SRC / "results.md",
    ]
    write_json(
        OUT / "protocol.json",
        {
            "sources": {str(path.relative_to(ROOT)): sha(path) for path in sources},
            "splits": ["train", "validation"],
            "slacks": SLACKS,
            "batch_images": BATCH_IMAGES,
            "new_training_updates": 0,
            "gpu_calls": 0,
            "generated_images": 0,
            "sid_sam_note": "SID uses epsilon-floored spectra normalized per pixel; SAM uses unclipped spectra with denominator epsilon.",
            "no_e_refit": True,
            "no_output_clipping_in_metrics": True,
            "test_used": False,
        },
    )
    data = torch.load(DATA / "data.pt", map_location="cpu", weights_only=True, mmap=True)
    raw = torch.load(DATA / "raw_data.pt", map_location="cpu", weights_only=True, mmap=True)
    E = data["E"].double().numpy()
    result = {
        "execution_complete": True,
        "train": process_split("train", data["train"], raw["train"], E),
        "validation": process_split("validation", data["validation"], raw["validation"], E),
        "seconds": time.perf_counter() - STARTED,
        "new_training_updates": 0,
        "gpu_calls": 0,
        "generated_images": 0,
        "quality_goal_complete": False,
    }
    write_json(OUT / "complete.json", result)

    lines = [
        "# Full-pool bounded-affine CPU diagnostic",
        "",
        "CPU-only; no training, no sampling, no E refit, no clipping in reconstruction metrics.",
        "",
    ]
    for split in ["train", "validation"]:
        lines += [
            f"## {split}",
            "",
            "|method|mean HSI MSE|mean RGB MSE|mean edge MSE|outside [0,1]|mean SID|mean SAM|negative coeff fraction|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method in ["simplex", "box_slack_0.10", "box_slack_0.20"]:
            m = result[split]["metrics"][method]
            c = result[split]["coefficient_stats"][method]
            lines.append(
                f"|{method}|{m['hsi_mse']['mean']:.12g}|{m['rgb_mse']['mean']:.12g}|"
                f"{m['edge_mse']['mean']:.12g}|{m['outside_unit_fraction']['mean']:.12g}|"
                f"{m['sid']['mean']:.12g}|{m['sam']['mean']:.12g}|{c['negative_fraction']:.12g}|"
            )
        lines.append("")
    lines += [
        "## Decision boundary",
        "",
        "Use this table to choose whether slack 0.10 gives enough reconstruction recovery with lower representational freedom, or whether slack 0.20 is needed for fidelity. This remains target repair evidence only; it is not generated-image quality.",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"seconds": result["seconds"], "train": result["train"]["metrics"], "validation": result["validation"]["metrics"]}, ensure_ascii=False), flush=True)


STARTED = time.perf_counter()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
