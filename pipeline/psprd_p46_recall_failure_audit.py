"""Read-only diagnosis of the frozen three-chain P46 recall gate.

This does not change the decision threshold or create a new selection set.
It reconstructs the exact train-only PCA/PRDC calculation and reports which
old development patches are lost or gained by the frozen A64 graft.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

import chikusei_strict_n64_confirm as C
import psprd_p1_16to32_train_review as R


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p46_three_chain_dev64_protocol_20261003.json"
OUT = HERE / "psprd_p46_three_chain_dev64_review_20261003"
NAME = "replica_10112"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cube_features(latents: torch.Tensor, target: dict) -> np.ndarray:
    endmembers = target["endmembers5"].float()
    features = []
    with torch.no_grad():
        for first in range(0, len(latents), 8):
            abundance = R.abundance(latents[first:first + 8].float().cuda(), target).cpu()
            cubes = torch.einsum("kb,nkhw->nbhw", endmembers, abundance)
            cubes = cubes.permute(0, 2, 3, 1).clamp(0, 1).numpy()
            descriptors, _ = C.descriptors(cubes)
            features.append(descriptors)
    return np.concatenate(features)


def recall_details(real: np.ndarray, fake: np.ndarray) -> dict:
    ff = cdist(fake, fake)
    rf = cdist(real, fake)
    radius = np.partition(ff, 5, axis=1)[:, 5]
    inside = rf <= radius[None, :]
    normalized_margin = np.min(rf / np.maximum(radius[None, :], 1e-12), axis=1)
    return {
        "covered": np.any(inside, axis=1),
        "nearest_fake_index": np.argmin(rf, axis=1),
        "normalized_margin": normalized_margin,
        "radius_median": float(np.median(radius)),
    }


def main() -> None:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    chain = next(x for x in p["chains"] if x["name"] == NAME)
    result = json.loads((OUT / NAME / "complete.json").read_text(encoding="utf-8"))
    assert result["protocol_sha256"] == sha(PROTOCOL)
    assert sha(HERE / chain["base_samples"]) == chain["base_samples_sha256"]
    assert sha(OUT / NAME / "graft_latents.pt") == result["graft_latents_sha256"]
    reference_record = json.loads((OUT / "reference_prepared.json").read_text(encoding="utf-8"))
    assert sha(OUT / "train_development_reference.npz") == reference_record["reference_sha256"]
    reference = np.load(OUT / "train_development_reference.npz")
    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    base_bank = torch.load(HERE / chain["base_samples"], map_location="cpu", weights_only=True)
    graft_bank = torch.load(OUT / NAME / "graft_latents.pt", map_location="cpu", weights_only=True)
    base = cube_features(base_bank["two_stage"], target)
    graft = cube_features(graft_bank["graft_z"], target)
    pca = PCA(n_components=16, svd_solver="randomized", random_state=0).fit(reference["train"])
    scale = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))
    real_x = pca.transform(reference["development"]) / scale
    base_x = pca.transform(base) / scale
    graft_x = pca.transform(graft) / scale
    b = recall_details(real_x, base_x)
    g = recall_details(real_x, graft_x)
    base_recall = float(np.mean(b["covered"]))
    graft_recall = float(np.mean(g["covered"]))
    assert abs(base_recall - result["scores"]["base"]["PRDC"]["recall"]) < 1e-8
    assert abs(graft_recall - result["scores"]["graft"]["PRDC"]["recall"]) < 1e-8
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert len(coords["development_coordinates"]) == len(real_x) == 36
    rows = []
    for index, coordinate in enumerate(coords["development_coordinates"]):
        if b["covered"][index] == g["covered"][index]:
            continue
        rows.append({
            "development_index": index,
            "coordinate": coordinate,
            "change": "lost" if b["covered"][index] else "gained",
            "base_normalized_margin": float(b["normalized_margin"][index]),
            "graft_normalized_margin": float(g["normalized_margin"][index]),
            "base_nearest_generated_index": int(b["nearest_fake_index"][index]),
            "graft_nearest_generated_index": int(g["nearest_fake_index"][index]),
        })
    report = {
        "status": "complete_posthoc_readonly_diagnostic",
        "scope": "Old development split only; threshold and P46 gate unchanged",
        "training_chain": NAME,
        "base_recall_reproduced": base_recall,
        "graft_recall_reproduced": graft_recall,
        "base_covered_count": int(b["covered"].sum()),
        "graft_covered_count": int(g["covered"].sum()),
        "changed_development_patches": rows,
        "base_fake_radius_median": b["radius_median"],
        "graft_fake_radius_median": g["radius_median"],
        "protocol_sha256": sha(PROTOCOL),
        "test_pixels_accessed": False,
        "decision_effect": "None: frozen all-seed recall gate remains failed",
    }
    path = OUT / "replica_10112_recall_failure_audit.json"
    assert not path.exists(), path
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("base_recall_reproduced", "graft_recall_reproduced", "base_covered_count", "graft_covered_count", "changed_development_patches")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
