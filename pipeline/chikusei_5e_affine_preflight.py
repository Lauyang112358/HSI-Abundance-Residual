"""Bounded-affine 5E oracle on frozen Chikusei development blocks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from chikusei_5e_representation_preflight import infer_simplex, metrics


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "chikusei_5e_affine_protocol_20260930.json"
PARENT = HERE / "chikusei_5e_representation_20260930"
OUT = HERE / "chikusei_5e_affine_20260930"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def project_box_sum1(v, slack):
    lo = (v - (1 + slack)).min(dim=1).values - 1e-5
    hi = (v + slack).max(dim=1).values + 1e-5
    for _ in range(30):
        mid = (lo + hi) * .5
        total = (v - mid[:, None]).clamp(-slack, 1 + slack).sum(dim=1)
        lo = torch.where(total > 1, mid, lo)
        hi = torch.where(total > 1, hi, mid)
    return (v - ((lo + hi) * .5)[:, None]).clamp(-slack, 1 + slack)


@torch.no_grad()
def infer_affine(x, e, steps, slack):
    gram = e @ e.T
    target = x @ e.T
    lip = torch.linalg.eigvalsh(gram)[-1].clamp(min=1e-6)
    a = torch.full((len(x), len(e)), 1 / len(e), device=x.device)
    y = a.clone()
    t = 1.0
    for _ in range(steps):
        next_a = project_box_sum1(y - (y @ gram - target) / lip, slack)
        next_t = (1 + (1 + 4 * t * t) ** .5) / 2
        y = next_a + ((t - 1) / next_t) * (next_a - a)
        a, t = next_a, next_t
    return a


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["status"] == "frozen_before_fit"
    parent = json.loads((PARENT / "complete.json").read_text(encoding="utf-8"))
    assert parent["status"] == "complete" and not parent["sealed_test_pixels_accessed"]
    earlier = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    source = json.loads(Path(earlier["source_split"]).read_text(encoding="utf-8"))
    assert not source["test_accessed"] and len(source["development"]) == 9
    scene = np.load(earlier["source_scene"], mmap_mode="r")
    norm = np.load(PARENT / "train_normalization.npz")
    low, high = norm["low"], norm["high"]
    span = np.maximum(high - low, 1e-6)
    e = torch.from_numpy(np.load(PARENT / "endmembers_5.npy")).cuda()
    e9 = torch.from_numpy(np.load(PARENT / "endmembers_9.npy")).cuda()
    slack = -protocol["coefficient_bounds"][0]
    assert slack == 0.1
    OUT.mkdir()
    blocks = []
    pictures = []
    for i, (r, c) in enumerate(source["development"]):
        raw = np.asarray(scene[r + 64:r + 192, c + 64:c + 192, :], dtype=np.float32)
        real = np.clip((raw - low) / span, 0, 1)
        x = torch.from_numpy(real).cuda()
        flat = x.reshape(-1, 128)
        with torch.no_grad():
            a = infer_affine(flat, e, protocol["solver_steps"], slack)
            a5 = infer_simplex(flat, e, earlier["simplex_fista_steps"])
            a9 = infer_simplex(flat, e9, earlier["simplex_fista_steps"])
            affine = (a @ e).reshape(128, 128, 128)
            simplex = (a5 @ e).reshape(128, 128, 128)
            nine = (a9 @ e9).reshape(128, 128, 128)
            violation = (-affine).clamp(min=0) + (affine - 1).clamp(min=0)
            record = {"parent_block": i, "affine": metrics(x, affine),
                      "simplex5": metrics(x, simplex), "simplex9": metrics(x, nine),
                      "outside_unit_band_fraction": float(((affine < 0) | (affine > 1)).float().mean()),
                      "mean_outside_unit_violation": float(violation.mean()),
                      "coefficient_negative_fraction": float((a < 0).float().mean()),
                      "coefficient_sum_max_error": float((a.sum(1) - 1).abs().max())}
        blocks.append(record)
        pictures.append((real, affine.clamp(0, 1).cpu().numpy(), simplex.cpu().numpy(), nine.cpu().numpy()))
        (OUT / "status.json").write_text(json.dumps({"done_blocks": len(blocks), "total_blocks": 9}), encoding="utf-8")
    for start in range(0, len(pictures), 3):
        subset = pictures[start:start + 3]
        canvas = Image.new("RGB", (128 * len(subset), 600), "white")
        draw = ImageDraw.Draw(canvas)
        for col, group in enumerate(subset):
            for row, (label, cube) in enumerate(zip(("real", "5E affine", "5E simplex", "9E simplex"), group)):
                rgb = (cube[:, :, [85, 50, 18]] * 255).clip(0, 255).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb), (col * 128, row * 150 + 20))
                draw.text((col * 128 + 2, row * 150 + 3), label, fill="black")
        canvas.save(OUT / f"oracle_dev_{start:02d}_{start + len(subset) - 1:02d}.png")
    aggregate = {}
    for name in ("affine", "simplex5", "simplex9"):
        aggregate[name] = {metric: float(np.mean([b[name][metric] for b in blocks]))
                           for metric in ("rmse", "sam_deg", "hf_ratio")}
    outside = float(np.mean([b["outside_unit_band_fraction"] for b in blocks]))
    violation = float(np.mean([b["mean_outside_unit_violation"] for b in blocks]))
    ratio9 = aggregate["affine"]["rmse"] / aggregate["simplex9"]["rmse"]
    ratio5 = aggregate["affine"]["rmse"] / aggregate["simplex5"]["rmse"]
    gate = protocol["gate"]
    checks = {"relative_to_9e": ratio9 <= gate["mean_dev_rmse_affine_over_9e_max"],
              "improves_5e": ratio5 <= gate["mean_dev_rmse_affine_over_5e_max"],
              "sam": aggregate["affine"]["sam_deg"] <= gate["mean_dev_sam_deg_max"],
              "physical_range_fraction": outside <= gate["outside_unit_band_fraction_max"],
              "physical_violation": violation <= gate["mean_outside_unit_violation_max"],
              "hf": gate["hf_ratio_min"] <= aggregate["affine"]["hf_ratio"] <= gate["hf_ratio_max"],
              "finite": all(b["affine"]["finite"] for b in blocks)}
    result = {"status": "complete", "decision": "affine_5e_representation_pass" if all(checks.values()) else "stop_affine_5e_branch",
              "checks": checks, "aggregate": aggregate, "affine_over_9e_rmse": ratio9,
              "affine_over_simplex5_rmse": ratio5, "outside_unit_band_fraction": outside,
              "mean_outside_unit_violation": violation, "blocks": blocks,
              "protocol_sha256": sha(PROTOCOL), "parent_result_sha256": sha(PARENT / "complete.json"),
              "sealed_test_pixels_accessed": False,
              "interpretation": "Oracle decoder diagnostic, not unconditional generation"}
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "checks", "aggregate", "affine_over_9e_rmse", "outside_unit_band_fraction", "mean_outside_unit_violation")}))


if __name__ == "__main__":
    main()
