"""Frozen-coordinate, train-only-fitted Chikusei 4D target encoding."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from chikusei_5e_affine_preflight import infer_affine


HERE = Path(__file__).resolve().parent
P = HERE / "chikusei_4d_target_protocol_20260930.json"
OUT = HERE / "chikusei_4d_targets_batched_20260930"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(P.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_encoding"
    coordinates_path = HERE / p["coordinate_manifest"]
    coords = json.loads(coordinates_path.read_text(encoding="utf-8"))
    representation = json.loads((HERE / p["representation_result"]).read_text(encoding="utf-8"))
    assert representation["decision"] == "affine_5e_representation_pass"
    assert not representation["sealed_test_pixels_accessed"] and not coords["sealed_test_pixels_accessed"]
    assert len(coords["train_coordinates"]) == p["train_count"]
    assert len(coords["development_coordinates"]) == p["development_count"]
    source_protocol = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    scene = np.load(source_protocol["source_scene"], mmap_mode="r")
    norm = np.load(HERE / p["normalization"])
    low, high = norm["low"], norm["high"]
    span = np.maximum(high - low, 1e-6)
    e = torch.from_numpy(np.load(HERE / p["endmembers"])).cuda()
    # Differences to the fifth vertex span the four-dimensional sum-to-one plane.
    difference = torch.eye(5, dtype=torch.float32, device="cuda")[:, :4] - torch.eye(5, dtype=torch.float32, device="cuda")[:, 4:5]
    tangent = torch.linalg.qr(difference).Q[:, :4]
    assert float(tangent.sum(0).abs().max()) < 1e-5
    OUT.mkdir()
    start = time.perf_counter()
    values = {}
    statistics = {}
    for partition, name, expected in (("train", "train_coordinates", 805),
                                      ("development", "development_coordinates", 36)):
        bank = np.empty((expected, 4, 128, 128), dtype=np.float32)
        mse_sum = 0.0
        outside_sum = 0.0
        violation_sum = 0.0
        max_sum_error = 0.0
        for first in range(0, expected, 8):
            batch_coordinates = coords[name][first:first + 8]
            images = []
            for r, c in batch_coordinates:
                assert r >= 0 and c >= 0 and r + 128 <= scene.shape[0] and c + 128 <= scene.shape[1]
                if partition == "train":
                    assert c + 128 <= 1536
                else:
                    assert 1664 <= c and c + 128 <= 1920
                raw = np.asarray(scene[r:r + 128, c:c + 128, :], dtype=np.float32)
                x_np = np.clip((raw - low) / span, 0, 1)
                assert np.isfinite(x_np).all()
                images.append(x_np)
            count = len(images)
            x = torch.from_numpy(np.stack(images)).cuda().reshape(-1, 128)
            with torch.no_grad():
                a = infer_affine(x, e, p["solver_steps"], 0.1)
                reconstructed = a @ e
                z = (a - 0.2) @ tangent
                bank[first:first + count] = z.reshape(count, 128, 128, 4).permute(0, 3, 1, 2).cpu().numpy()
                mse_sum += float(((x - reconstructed) ** 2).mean()) * count
                outside_sum += float(((reconstructed < 0) | (reconstructed > 1)).float().mean()) * count
                violation_sum += float(((-reconstructed).clamp(min=0) + (reconstructed - 1).clamp(min=0)).mean()) * count
                max_sum_error = max(max_sum_error, float((a.sum(1) - 1).abs().max()))
            (OUT / "status.json").write_text(json.dumps({"partition": partition,
                "done": first + count, "total": expected, "elapsed_seconds": round(time.perf_counter() - start, 1)}),
                encoding="utf-8")
        values[partition] = bank
        statistics[partition] = {"count": expected, "rmse": (mse_sum / expected) ** 0.5,
                                 "outside_unit_fraction": outside_sum / expected,
                                 "mean_violation": violation_sum / expected,
                                 "coefficient_sum_max_error": max_sum_error,
                                 "finite": bool(np.isfinite(bank).all())}
    scale = np.quantile(np.abs(values["train"]), 0.995, axis=(0, 2, 3)).astype(np.float32)
    scale = np.maximum(scale, 0.05)
    for key in values:
        values[key] /= scale[None, :, None, None]
    torch.save({"train_z4": torch.from_numpy(values["train"]),
                "development_z4": torch.from_numpy(values["development"]),
                "endmembers5": e.cpu(), "tangent_basis": tangent.cpu(),
                "latent_scale": torch.from_numpy(scale),
                "spectral_low": torch.from_numpy(low), "spectral_high": torch.from_numpy(high)},
               OUT / "targets.pt")
    g = p["quality_gate"]
    checks = {"finite": all(s["finite"] for s in statistics.values()),
              "sum_constraint": max(s["coefficient_sum_max_error"] for s in statistics.values()) <= g["coefficient_sum_max_error"],
              "physical_fraction": statistics["development"]["outside_unit_fraction"] <= g["development_outside_unit_fraction_max"],
              "physical_violation": statistics["development"]["mean_violation"] <= g["development_mean_violation_max"]}
    result = {"status": "complete", "decision": "targets_ready" if all(checks.values()) else "stop_before_training",
              "checks": checks, "statistics": statistics, "latent_scale": scale.tolist(),
              "latent_abs_gt_one_train_fraction": float((np.abs(values["train"]) > 1).mean()),
              "latent_abs_gt_one_dev_fraction": float((np.abs(values["development"]) > 1).mean()),
              "elapsed_seconds": round(time.perf_counter() - start, 1),
              "protocol_sha256": sha(P), "coordinate_manifest_sha256": sha(coordinates_path),
              "representation_result_sha256": sha(HERE / p["representation_result"]),
              "target_sha256": sha(OUT / "targets.pt"), "sealed_test_pixels_accessed": False}
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "checks", "statistics", "latent_scale", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
