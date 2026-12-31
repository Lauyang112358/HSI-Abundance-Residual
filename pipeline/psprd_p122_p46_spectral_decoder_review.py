from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import chikusei_strict_n64_confirm as C


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p122_p46_spectral_decoder_protocol_20261003.json"
OUT = HERE / "psprd_p122_p46_spectral_decoder_review_20261003"
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def project_simplex(v: torch.Tensor) -> torch.Tensor:
    ordered = torch.sort(v, dim=1, descending=True).values
    cumulative = torch.cumsum(ordered, dim=1) - 1
    rank = torch.arange(1, v.shape[1] + 1, dtype=v.dtype)
    rho = (ordered - cumulative / rank > 0).sum(1).clamp(min=1) - 1
    theta = cumulative.gather(1, rho[:, None]) / (rho + 1).to(v.dtype)[:, None]
    return (v - theta).clamp(min=0)


def abundance(z: torch.Tensor, target: dict) -> torch.Tensor:
    flat = z.permute(0, 2, 3, 1).reshape(-1, 4) * target["latent_scale"].float()
    a = project_simplex(0.2 + flat @ target["tangent_basis"].float().T)
    return a.reshape(len(z), z.shape[-2], z.shape[-1], 5).permute(0, 3, 1, 2)


def sid(first: np.ndarray, second: np.ndarray) -> float:
    p = np.maximum(first.astype(np.float64), 1e-8); p /= p.sum()
    q = np.maximum(second.astype(np.float64), 1e-8); q /= q.sum()
    return float(np.sum(p * np.log(p / q) + q * np.log(q / p)))


def sam(first: np.ndarray, second: np.ndarray) -> float:
    cosine = float(np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-12))
    return float(np.degrees(np.arccos(np.clip(cosine, -1 + 1e-9, 1 - 1e-9))))


def spectral_diversity(sample_means: np.ndarray) -> float:
    tensor = torch.from_numpy(sample_means.astype(np.float32))
    return float(torch.pdist(tensor).mean() / math.sqrt(tensor.shape[1]))


def render(page: int, refs: np.ndarray, fixed: np.ndarray, candidate: np.ndarray) -> None:
    canvas = Image.new("RGB", (8 * 128, 3 * 150), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (label, images) in enumerate((("development examples (unpaired)", refs),
                                           ("P46 fixed linear 5E", fixed),
                                           ("P46 composition-conditioned 5E", candidate))):
        draw.text((2, row * 150 + 3), label, fill="black")
        for column in range(8):
            image = (images[column] * 255).clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(image), (column * 128, row * 150 + 20))
    canvas.save(OUT / f"all_samples_{page + 1}.png")


def reference_statistics(target: dict, coords: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text())
    scene = np.load(source["source_scene"], mmap_mode="r")
    low = target["spectral_low"].numpy()
    span = np.maximum((target["spectral_high"] - target["spectral_low"]).numpy(), 1e-6)
    means, first8 = [], []
    sum1 = np.zeros(128, np.float64); sum2 = np.zeros(128, np.float64); pixels = 0
    for index, (row, column) in enumerate(coords["development_coordinates"]):
        raw = np.asarray(scene[row:row + 128, column:column + 128], dtype=np.float32)
        cube = np.clip((raw - low) / span, 0, 1)
        means.append(cube.mean((0, 1)))
        flat = cube.reshape(-1, 128).astype(np.float64)
        sum1 += flat.sum(0); sum2 += (flat * flat).sum(0); pixels += len(flat)
        if index < 8:
            first8.append(cube[..., [85, 50, 18]])
    mean = sum1 / pixels
    std = np.sqrt(np.maximum(sum2 / pixels - mean * mean, 0))
    return np.asarray(means), std, np.asarray(first8)


def main() -> None:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_review" and not OUT.exists()
    for key, hash_key in (("target_file", "target_sha256"),
                          ("coordinate_manifest", "coordinate_manifest_sha256"),
                          ("sample_artifact", "sample_artifact_sha256"),
                          ("decoder", "decoder_sha256")):
        assert sha(HERE / p[key]) == p[hash_key], key
    OUT.mkdir()
    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text())
    samples = torch.load(HERE / p["sample_artifact"], map_location="cpu", weights_only=True)
    module = np.load(HERE / p["decoder"])
    assert not coords["sealed_test_pixels_accessed"] and len(samples["graft_z"]) == 64
    a = abundance(samples["graft_z"].float(), target).float()
    abundance_hash = hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest()
    e0 = torch.from_numpy(module["base_endmembers"].astype(np.float32))
    basis = torch.from_numpy(module["basis"].astype(np.float32))
    gamma = float(module["gamma"])
    train_features, dev_features, dev_mean, dev_edge, refs = C.reference_features(target, coords)
    dev_sample_means, dev_std, refs_again = reference_statistics(target, coords)
    assert np.max(np.abs(refs - refs_again)) == 0
    features = {"fixed": [], "candidate": []}
    edges = {"fixed": [], "candidate": []}
    means = {"fixed": [], "candidate": []}
    sum1 = {"fixed": np.zeros(128, np.float64), "candidate": np.zeros(128, np.float64)}
    sum2 = {"fixed": np.zeros(128, np.float64), "candidate": np.zeros(128, np.float64)}
    total_pixels = 0
    raw_outside = 0; raw_count = 0; raw_min = float("inf"); raw_max = float("-inf")
    for page in range(8):
        abundance_batch = a[page * 8:(page + 1) * 8]
        flat = abundance_batch.permute(0, 2, 3, 1).reshape(-1, 5)
        fixed_flat = flat @ e0
        phi = torch.stack([flat[:, i] * flat[:, j] for i, j in PAIRS], 1)
        residual = gamma * (phi @ basis)
        candidate_raw = fixed_flat + residual
        raw_outside += int(((candidate_raw < 0) | (candidate_raw > 1)).sum())
        raw_count += candidate_raw.numel()
        raw_min = min(raw_min, float(candidate_raw.min())); raw_max = max(raw_max, float(candidate_raw.max()))
        cubes = {
            "fixed": fixed_flat.reshape(8, 128, 128, 128).clamp(0, 1).numpy(),
            "candidate": candidate_raw.reshape(8, 128, 128, 128).clamp(0, 1).numpy(),
        }
        for name, cube in cubes.items():
            descriptor, edge = C.descriptors(cube)
            features[name].append(descriptor); edges[name].extend(edge.tolist())
            sample_mean = cube.mean((1, 2)); means[name].append(sample_mean)
            flat_cube = cube.reshape(-1, 128).astype(np.float64)
            sum1[name] += flat_cube.sum(0); sum2[name] += (flat_cube * flat_cube).sum(0)
        total_pixels += 8 * 128 * 128
        render(page, refs, cubes["fixed"][..., [85, 50, 18]], cubes["candidate"][..., [85, 50, 18]])
        (OUT / "status.json").write_text(json.dumps({"pages_done": page + 1, "total": 8}, indent=2))
    features = {key: np.concatenate(value) for key, value in features.items()}
    means = {key: np.concatenate(value) for key, value in means.items()}
    scores = C.score_features(train_features, dev_features, features)
    spectral = {}
    for name in ("fixed", "candidate"):
        global_mean = sum1[name] / total_pixels
        std = np.sqrt(np.maximum(sum2[name] / total_pixels - global_mean * global_mean, 0))
        nearest_sam = [] ; nearest_sid = []
        for generated_mean in means[name]:
            sams = [sam(generated_mean, real_mean) for real_mean in dev_sample_means]
            sids = [sid(generated_mean, real_mean) for real_mean in dev_sample_means]
            nearest_sam.append(min(sams)); nearest_sid.append(min(sids))
        spectral[name] = {
            "mean_l1": float(np.abs(global_mean - dev_mean).mean()),
            "mean_sam_deg": sam(global_mean, dev_mean),
            "mean_sid": sid(global_mean, dev_mean),
            "std_l1": float(np.abs(std - dev_std).mean()),
            "nearest_dev_sample_mean_sam_deg": float(np.mean(nearest_sam)),
            "nearest_dev_sample_mean_sid": float(np.mean(nearest_sid)),
            "sample_mean_diversity": spectral_diversity(means[name]),
            "edge_strength": float(np.mean(edges[name])),
        }
    base, candidate = scores["fixed"], scores["candidate"]
    g = p["gates"]
    checks = {
        "abundance_bit_identical": True,
        "KID": candidate["KID"] <= base["KID"] + g["kid_allowed_increase"],
        "Frechet": candidate["Frechet"] <= base["Frechet"] * (1 + g["frechet_relative_increase_max"]),
        "precision": candidate["PRDC"]["precision"] >= base["PRDC"]["precision"] - g["prdc_allowed_drop"],
        "recall": candidate["PRDC"]["recall"] >= base["PRDC"]["recall"] - g["prdc_allowed_drop"],
        "coverage": candidate["PRDC"]["coverage"] >= base["PRDC"]["coverage"] - g["prdc_allowed_drop"],
        "spectral_mean_l1": spectral["candidate"]["mean_l1"] <= spectral["fixed"]["mean_l1"] * g["spectral_mean_l1_ratio_max"],
        "spectral_mean_sam": spectral["candidate"]["mean_sam_deg"] <= spectral["fixed"]["mean_sam_deg"],
        "spectral_mean_sid": spectral["candidate"]["mean_sid"] <= spectral["fixed"]["mean_sid"],
        "spectral_std": spectral["candidate"]["std_l1"] <= spectral["fixed"]["std_l1"] * g["spectral_std_l1_ratio_max"],
        "spectral_diversity": spectral["candidate"]["sample_mean_diversity"] >= spectral["fixed"]["sample_mean_diversity"] * g["diversity_retention_min"],
        "physical": raw_outside / raw_count <= g["raw_outside_fraction_max"],
    }
    result = {
        "status": "complete",
        "decision": "visual_review_required" if all(checks.values()) else "retain_fixed5_decoder",
        "checks": checks,
        "scores": scores,
        "spectral": spectral,
        "physical": {"raw_outside_fraction": raw_outside / raw_count,
                     "raw_min": raw_min, "raw_max": raw_max},
        "abundance_sha256": abundance_hash,
        "abundance_morphology_max_abs_difference": 0.0,
        "decoder_sha256": p["decoder_sha256"],
        "protocol_sha256": sha(PROTOCOL),
        "sealed_test_pixels_accessed": False,
        "claim_boundary": "Cached independent P46 abundances are bit-identical. Only the train-only spectral decoder changes. Development data is used exclusively for frozen evaluation."
    }
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "checks": checks,
                      "scores": scores, "spectral": spectral, "physical": result["physical"]}), flush=True)


if __name__ == "__main__":
    main()
