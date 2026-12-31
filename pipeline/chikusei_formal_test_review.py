"""One-shot Chikusei sealed spatial-test evaluation for frozen generators.

Preflight uses development data only. Formal mode is the single authorized test
opening and writes an access marker before reading any held-out pixels.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from chikusei_5e_affine_preflight import infer_affine


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "chikusei_formal_test_protocol_20261002.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def kid(a, b):
    d = a.shape[1]
    aa, bb, ab = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
    return float((aa.sum() - np.trace(aa)) / (len(a) * (len(a) - 1))
                 + (bb.sum() - np.trace(bb)) / (len(b) * (len(b) - 1)) - 2 * ab.mean())


def frechet(a, b):
    am, bm = a.mean(0), b.mean(0)
    ac, bc = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = sqrtm(ac @ bc)
    return float(np.square(am - bm).sum() + np.trace(ac + bc - 2 * root).real)


def prdc(real, fake, k=5):
    rr, ff, rf = cdist(real, real), cdist(fake, fake), cdist(real, fake)
    real_radius = np.partition(rr, k, axis=1)[:, k]
    fake_radius = np.partition(ff, k, axis=1)[:, k]
    return {"precision": float(np.mean(np.any(rf <= real_radius[:, None], axis=0))),
            "recall": float(np.mean(np.any(rf <= fake_radius[None, :], axis=1))),
            "density": float(np.mean((rf <= real_radius[:, None]).sum(axis=0) / k)),
            "coverage": float(np.mean(np.min(rf, axis=1) <= real_radius))}


def abundance_from_z(z, target):
    raw = 0.2 + torch.einsum("kq,nqhw->nkhw", target["tangent_basis"].float(),
                              z.float() * target["latent_scale"].float()[None, :, None, None])
    strict = raw.clamp(min=0)
    return strict / strict.sum(1, keepdim=True).clamp(min=1e-8)


def z_from_abundance(a, target):
    centered = a.float().permute(0, 2, 3, 1) - 0.2
    z = centered @ target["tangent_basis"].float()
    z = z / target["latent_scale"].float()
    return z.permute(0, 3, 1, 2).contiguous()


def decode_abundance(a, target):
    return torch.einsum("nkhw,kb->nhwb", a.float(), target["endmembers5"].float()).clamp(0, 1)


def method_banks(protocol, target):
    out = {}
    main = torch.load(HERE / protocol["inputs"]["main_samples"], map_location="cpu", weights_only=True)
    out["proposed_seed_main"] = (main["two_stage"].float(), None)
    out["direct4_full_ddpm_control"] = (main["original_full_ddpm"].float(), None)
    for seed in ("10111", "10112"):
        item = torch.load(HERE / protocol["inputs"][f"replica_{seed}_samples"], map_location="cpu", weights_only=True)
        out[f"proposed_seed_{seed}"] = (item["two_stage"].float(), None)
    book = torch.load(HERE / protocol["inputs"]["codebook"], map_location="cpu", weights_only=True)
    tokens = torch.load(HERE / protocol["inputs"]["main_tokens"], map_location="cpu", weights_only=True)["tokens"]
    coarse = book["centers"].float()[tokens.long()].permute(0, 3, 1, 2)
    out["coarse_only_control"] = (F.interpolate(coarse, (128, 128), mode="bilinear", align_corners=False), None)
    direct = torch.load(HERE / protocol["inputs"]["direct5_samples"], map_location="cpu", weights_only=True)["strict_abundance5"].float()
    out["matched_direct5_ddpm"] = (z_from_abundance(direct, target), direct)
    return out


def normalized_cube(scene, r, c, target):
    low, high = target["spectral_low"].numpy(), target["spectral_high"].numpy()
    span = np.maximum(high - low, 1e-6)
    raw = np.asarray(scene[r:r + 128, c:c + 128, :], dtype=np.float32)
    return np.clip((raw - low) / span, 0, 1)


def test_coordinates(manifest):
    offsets = ((0, 0), (0, 128), (128, 0), (128, 128))
    return [(r + dr, c + dc, parent) for parent, (r, c) in enumerate(manifest["sealed_test_parent_blocks"])
            for dr, dc in offsets]


def encode_formal_test(protocol, target, output):
    manifest = json.loads((HERE / protocol["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert manifest["sealed_test_pixels_accessed"] is False and len(manifest["sealed_test_parent_blocks"]) == 9
    coords = test_coordinates(manifest)
    marker = {"status": "sealed_test_opened_once", "purpose": "frozen paper evaluation only",
              "protocol_sha256": sha(PROTOCOL), "script_sha256": sha(Path(__file__)),
              "parent_blocks": 9, "nonoverlapping_128_patches": 36,
              "opened_unix": time.time(), "no_model_or_threshold_tuning_permitted": True}
    (output / "sealed_test_access.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
    scene = np.load(protocol["source_scene"], mmap_mode="r")
    e = target["endmembers5"].float().cuda()
    tangent = target["tangent_basis"].float().cuda()
    scale = target["latent_scale"].float().cuda()
    zbank, cubes, parents = [], [], []
    for first in range(0, len(coords), 4):
        subset = coords[first:first + 4]
        cube = np.stack([normalized_cube(scene, r, c, target) for r, c, _ in subset])
        x = torch.from_numpy(cube).cuda().reshape(-1, 128)
        with torch.no_grad():
            a = infer_affine(x, e, protocol["paired_reconstruction"]["solver_steps"], 0.1)
            z = ((a - 0.2) @ tangent) / scale
        zbank.append(z.reshape(len(subset), 128, 128, 4).permute(0, 3, 1, 2).cpu())
        cubes.append(torch.from_numpy(cube))
        parents.extend([parent for _, _, parent in subset])
        (output / "status.json").write_text(json.dumps({"stage": "encode_test", "done": first + len(subset), "total": 36}), encoding="utf-8")
    return torch.cat(zbank), torch.cat(cubes), np.asarray(parents)


def paired_metrics(real, reconstructed):
    real, reconstructed = real.double(), reconstructed.double()
    err = real - reconstructed
    mse_band = err.square().mean((0, 1, 2)).clamp(min=1e-15)
    mpsnr = float((-10 * torch.log10(mse_band)).mean())
    global_psnr = float(-10 * torch.log10(err.square().mean().clamp(min=1e-15)))
    rrmse = float(torch.sqrt(err.square().sum() / real.square().sum().clamp(min=1e-15)))
    dot = (real * reconstructed).sum(-1)
    denom = torch.linalg.vector_norm(real, dim=-1) * torch.linalg.vector_norm(reconstructed, dim=-1)
    angle = torch.acos((dot / denom.clamp(min=1e-15)).clamp(-1, 1))
    return {"MPSNR_dB_mean_band": mpsnr, "global_PSNR_dB": global_psnr,
            "rRMSE_global_relative_L2": rrmse,
            "rSAD_radian_RMS": float(torch.sqrt(angle.square().mean())),
            "SAM_degree_mean": float(torch.rad2deg(angle).mean()),
            "formula_note": "MPSNR is mean per-band PSNR at range1; rRMSE is global relative L2; rSAD is RMS per-pixel spectral angle in radians."}


def evaluate(reference_z, reference_cube, banks, target):
    train = F.adaptive_avg_pool2d(target["train_z4"].float(), (16, 16)).flatten(1).numpy()
    ref = F.adaptive_avg_pool2d(reference_z.float(), (16, 16)).flatten(1).numpy()
    pca = PCA(n_components=16, svd_solver="randomized", random_state=0).fit(train)
    scale = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))
    ref_feature = pca.transform(ref) / scale
    ref_spectrum = reference_cube.numpy().mean((0, 1, 2))
    methods = {}
    for name, (z, supplied_abundance) in banks.items():
        feature = pca.transform(F.adaptive_avg_pool2d(z.float(), (16, 16)).flatten(1).numpy()) / scale
        abundance = supplied_abundance.float() if supplied_abundance is not None else abundance_from_z(z, target)
        cube = decode_abundance(abundance, target)
        methods[name] = {"HSI_Frechet_train_only_PCA16": frechet(ref_feature, feature),
                         "KID_train_only_PCA16": kid(ref_feature, feature),
                         "PRDC": prdc(ref_feature, feature),
                         "spectral_mean_L1": float(np.abs(cube.numpy().mean((0, 1, 2)) - ref_spectrum).mean()),
                         "physical": {"negative_fraction": float((abundance < -1e-6).float().mean()),
                                      "above_one_fraction": float((abundance > 1 + 1e-6).float().mean()),
                                      "mean_sum1_abs_error": float((abundance.sum(1) - 1).abs().mean())}}
    reconstructed = decode_abundance(abundance_from_z(reference_z, target), target)
    return methods, paired_metrics(reference_cube, reconstructed)


def main(mode):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["status"] == "frozen_before_sealed_test" and protocol["sealed_test_pixels_accessed"] is False
    for name, expected in protocol["input_sha256"].items():
        assert sha(HERE / protocol["inputs"][name]) == expected, name
    target = torch.load(HERE / protocol["inputs"]["target"], map_location="cpu", weights_only=True, mmap=True)
    banks = method_banks(protocol, target)
    if mode == "preflight":
        output = HERE / "chikusei_formal_test_preflight_20261002"
        assert not output.exists()
        output.mkdir()
        reference_z = target["development_z4"].float()
        source = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text())
        scene = np.load(source["source_scene"], mmap_mode="r")
        manifest = json.loads((HERE / protocol["coordinate_manifest"]).read_text())
        reference_cube = torch.from_numpy(np.stack([normalized_cube(scene, r, c, target) for r, c in manifest["development_coordinates"]]))
        methods, paired = evaluate(reference_z, reference_cube, banks, target)
        result = {"status": "preflight_complete", "reference": "development_only", "methods": methods,
                  "paired_reconstruction": paired, "sealed_test_pixels_accessed": False}
    else:
        output = HERE / "chikusei_formal_test_20261002"
        assert not output.exists(), "formal test output already exists; sealed test must not be reopened"
        output.mkdir()
        reference_z, reference_cube, parents = encode_formal_test(protocol, target, output)
        methods, paired = evaluate(reference_z, reference_cube, banks, target)
        result = {"status": "formal_test_complete", "reference": "9 sealed parent blocks split into 36 nonoverlapping 128 patches",
                  "parent_block_ids": parents.tolist(), "methods": methods, "paired_reconstruction": paired,
                  "sealed_test_pixels_accessed": True,
                  "claim_limit": "Local frozen spatial-test protocol. HSI-Frechet/KID are not numerically comparable to UnmixDiff published FID."}
    result["protocol_sha256"] = sha(PROTOCOL)
    result["script_sha256"] = sha(Path(__file__))
    (output / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "methods": result["methods"], "paired_reconstruction": result["paired_reconstruction"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "formal"), required=True)
    main(parser.parse_args().mode)
