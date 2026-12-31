"""Disclosed fixed spatial-test re-evaluation of byte-frozen paired P46 samples.

The Chikusei test pixels were opened on 2026-10-02. This run is a second,
explicitly labelled access and must never be described as first unseen testing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import chikusei_formal_test_review as formal
from chikusei_5e_affine_preflight import infer_affine


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p46_fixed_spatial_test_protocol_20261003.json"
OUT = HERE / "psprd_p46_fixed_spatial_test_review_20261003"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(name: str, data: dict) -> None:
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def encode_reference(protocol: dict, target: dict):
    manifest = json.loads((HERE / protocol["inputs"]["coordinate_manifest"]).read_text(encoding="utf-8"))
    coords = formal.test_coordinates(manifest)
    assert len(manifest["sealed_test_parent_blocks"]) == 9 and len(coords) == 36
    assert np.array_equal(np.bincount([parent for _, _, parent in coords]), np.full(9, 4))
    original = json.loads((HERE / protocol["inputs"]["original_formal_protocol"]).read_text(encoding="utf-8"))
    assert original["paired_reconstruction"]["solver_steps"] == 300
    scene = np.load(protocol["inputs"]["source_scene"], mmap_mode="r")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    e = target["endmembers5"].float().to(device)
    tangent = target["tangent_basis"].float().to(device)
    scale = target["latent_scale"].float().to(device)
    zbank, cubes = [], []
    for first in range(0, len(coords), 4):
        subset = coords[first:first + 4]
        cube = np.stack([formal.normalized_cube(scene, r, c, target) for r, c, _ in subset])
        x = torch.from_numpy(cube).to(device).reshape(-1, 128)
        with torch.no_grad():
            a = infer_affine(x, e, 300, 0.1)
            z = ((a - 0.2) @ tangent) / scale
        zbank.append(z.reshape(len(subset), 128, 128, 4).permute(0, 3, 1, 2).cpu())
        cubes.append(torch.from_numpy(cube))
        write("status.json", {"stage": "encode_fixed_reference", "done": first + len(subset), "total": 36})
    return torch.cat(zbank), torch.cat(cubes)


def decide(methods: dict, protocol: dict):
    base, graft = methods["frozen_global_base"], methods["p46_graft"]
    gates = protocol["gates"]
    checks = {
        "KID": graft["KID_train_only_PCA16"] <= base["KID_train_only_PCA16"] + gates["kid_allowed_increase"],
        "HSI_Frechet": graft["HSI_Frechet_train_only_PCA16"] <= base["HSI_Frechet_train_only_PCA16"] * (1 + gates["frechet_relative_increase_max"]),
        "spectral_mean_L1": graft["spectral_mean_L1"] <= base["spectral_mean_L1"] + gates["spectral_l1_allowed_increase"],
    }
    for name in ("precision", "recall", "density", "coverage"):
        checks[name] = graft["PRDC"][name] >= base["PRDC"][name] - gates["prdc_allowed_drop"]
    for name in ("frozen_global_base", "p46_graft"):
        physical = methods[name]["physical"]
        checks[f"{name}_negative"] = physical["negative_fraction"] <= gates["physical_negative_fraction_max"]
        checks[f"{name}_above_one"] = physical["above_one_fraction"] <= gates["physical_above_one_fraction_max"]
        checks[f"{name}_sum_one"] = physical["mean_sum1_abs_error"] <= gates["physical_mean_sum1_abs_error_max"]
    deltas = {
        "KID_graft_minus_base": graft["KID_train_only_PCA16"] - base["KID_train_only_PCA16"],
        "HSI_Frechet_graft_minus_base": graft["HSI_Frechet_train_only_PCA16"] - base["HSI_Frechet_train_only_PCA16"],
        "spectral_mean_L1_graft_minus_base": graft["spectral_mean_L1"] - base["spectral_mean_L1"],
        "PRDC_graft_minus_base": {name: graft["PRDC"][name] - base["PRDC"][name]
                                  for name in ("precision", "recall", "density", "coverage")},
    }
    return checks, deltas


def main() -> None:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_fixed_spatial_test_reevaluation"
    assert p["n_generated"] == 64 and p["n_reference_patches"] == 36
    assert not OUT.exists(), "One re-evaluation only; do not overwrite or repeat"
    for key, expected in p["input_sha256"].items():
        path = Path(p["inputs"][key]) if key == "source_scene" else HERE / p["inputs"][key]
        assert sha(path) == expected, f"input drift: {key}"
    prior_access = json.loads((HERE / p["inputs"]["original_test_access"]).read_text(encoding="utf-8"))
    assert prior_access["status"] == "sealed_test_opened_once"
    frozen_visual = json.loads((HERE / p["inputs"]["visual_review"]).read_text(encoding="utf-8"))
    assert frozen_visual["reviewed_pairs"] == 64 and frozen_visual["decision"] == "pass_independent_visual_gate"
    samples = torch.load(HERE / p["inputs"]["paired_samples"], map_location="cpu", weights_only=True)
    base_z, graft_z = samples["base_z"].float(), samples["graft_z"].float()
    assert base_z.shape == graft_z.shape == (64, 4, 128, 128)
    assert torch.isfinite(base_z).all() and torch.isfinite(graft_z).all()
    target = torch.load(HERE / p["inputs"]["target"], map_location="cpu", weights_only=True, mmap=True)
    torch.set_num_threads(2)
    OUT.mkdir()
    write("fixed_test_reaccess.json", {
        "status": "previously_opened_fixed_spatial_test_reaccessed",
        "original_access_marker_sha256": p["input_sha256"]["original_test_access"],
        "purpose": "P46 paired frozen-sample fixed-test re-evaluation, not first unseen testing",
        "protocol_sha256": sha(PROTOCOL),
        "script_sha256": sha(Path(__file__)),
        "opened_unix": time.time(),
        "training_or_threshold_tuning_permitted": False,
    })
    reference_z, reference_cube = encode_reference(p, target)
    banks = {"frozen_global_base": (base_z, None), "p46_graft": (graft_z, None)}
    methods, paired = formal.evaluate(reference_z, reference_cube, banks, target)
    original = json.loads((HERE / p["inputs"]["original_formal_result"]).read_text(encoding="utf-8"))
    recheck = {name: abs(paired[name] - original["paired_reconstruction"][name])
               for name in ("MPSNR_dB_mean_band", "global_PSNR_dB", "rRMSE_global_relative_L2",
                            "rSAD_radian_RMS", "SAM_degree_mean")}
    assert max(recheck.values()) <= p["paired_reconstruction_recheck_tolerance_abs"], recheck
    checks, deltas = decide(methods, p)
    result = {
        "status": "complete",
        "decision": "supports_disclosed_fixed_test_extension" if all(checks.values()) else "fails_fixed_test_extension_gate",
        "test_history": p["test_history"],
        "reference": "36 nonoverlapping 128x128 patches from 9 previously opened spatial parent blocks",
        "generated": "64 byte-frozen paired unconditional samples from P119, with no resampling",
        "methods": methods,
        "graft_minus_base": deltas,
        "checks": checks,
        "paired_reconstruction_reference_recheck": recheck,
        "inherited_visual_review_sha256": p["input_sha256"]["visual_review"],
        "protocol_sha256": sha(PROTOCOL),
        "script_sha256": sha(Path(__file__)),
        "claim_boundary": "Disclosed repeat access to a previously opened spatial test. This is not a first unseen P46 test, cross-paper SOTA evidence, or grounds to tune or automatically replace the original formal main model.",
    }
    write("complete.json", result)
    print(json.dumps({"decision": result["decision"], "checks": checks, "methods": methods}, ensure_ascii=False))


if __name__ == "__main__":
    main()
