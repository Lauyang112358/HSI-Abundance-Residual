"""Frozen three-training-chain P46/base paired development review.

The evaluator uses the old train/development split only. Its three chains are
independent model-training replicates; the 64 images per chain are nested samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import chikusei_strict_n64_confirm as C
import psprd_p1_16to32_train_review as R
import psprd_p39_a64_haar_tangent_audit as P39
import psprd_p40_a64_haar_diffusion_train as P40
import psprd_p41_a64_ddpm_sampler_review as P41
import psprd_p119_p46_independent_n64 as P119
from chikusei_5e_affine_preflight import project_box_sum1


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p46_three_chain_dev64_protocol_20261003.json"
OUT = HERE / "psprd_p46_three_chain_dev64_review_20261003"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def protocol() -> dict:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_three_chain_development_review"
    assert (p["n_per_chain"], p["batch_size"], p["independent_model_replicates"]) == (64, 16, 3)
    for path_key, hash_key in (("target_file", "target_sha256"),
                               ("coordinate_manifest", "coordinate_manifest_sha256"),
                               ("source_p119_protocol", "source_p119_protocol_sha256"),
                               ("p40_training_protocol", "p40_training_protocol_sha256")):
        assert sha(HERE / p[path_key]) == p[hash_key], path_key
    for chain in p["chains"]:
        assert sha(HERE / chain["base_samples"]) == chain["base_samples_sha256"], chain["name"]
        assert sha(HERE / chain["detail_checkpoint"]) == chain["detail_checkpoint_sha256"], chain["name"]
    original = json.loads((HERE / p["source_p119_protocol"]).read_text(encoding="utf-8"))
    assert p["numerical_gates"] == original["gates"]
    assert p["visual_gates_per_chain"]["review_all"] == 64
    return p


def prepare(p: dict) -> None:
    assert not OUT.exists(), "No repeat preparation or overwriting"
    OUT.mkdir()
    torch.set_num_threads(2)
    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert not coords["sealed_test_pixels_accessed"]
    train, development, spectrum, edge, refs = C.reference_features(target, coords)
    assert (len(train), len(development), spectrum.shape, refs.shape) == (805, 36, (128,), (8, 128, 128, 3))
    np.savez_compressed(OUT / "train_development_reference.npz", train=train, development=development,
                        spectrum=spectrum, edge=np.asarray(edge), refs=refs)
    write(OUT / "reference_prepared.json", {
        "status": "complete", "train_count": len(train), "development_count": len(development),
        "reference_sha256": sha(OUT / "train_development_reference.npz"),
        "protocol_sha256": sha(PROTOCOL), "test_pixels_accessed": False,
    })
    print(json.dumps({"stage": "reference_prepared", "train": len(train), "development": len(development)}))


def render_page(path: Path, refs: np.ndarray, base: np.ndarray, graft: np.ndarray, first: int) -> None:
    canvas = Image.new("RGB", (8 * 128, 3 * 150), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (label, images) in enumerate((("development examples (unpaired)", refs),
                                            ("frozen global base", base),
                                            ("P46 half-strength A64 detail", graft))):
        draw.text((2, row * 150 + 3), label, fill="black")
        for column in range(8):
            rgb = (images[column % len(images)] * 255).clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb), (column * 128, row * 150 + 20))
    canvas.save(path.parent / f"all_samples_{first // 8 + 1}.png")


def one_chain(p: dict, name: str) -> None:
    selected = next((item for item in p["chains"] if item["name"] == name), None)
    assert selected is not None, name
    assert (OUT / "reference_prepared.json").exists(), "Prepare train/development reference first"
    reference_record = json.loads((OUT / "reference_prepared.json").read_text(encoding="utf-8"))
    assert reference_record["protocol_sha256"] == sha(PROTOCOL)
    assert sha(OUT / "train_development_reference.npz") == reference_record["reference_sha256"]
    chain_out = OUT / name
    assert not chain_out.exists(), "Never overwrite or resample a chain"
    chain_out.mkdir()
    started = time.perf_counter()
    torch.set_num_threads(2)
    ref = np.load(OUT / "train_development_reference.npz")
    train_features, dev_features = ref["train"], ref["development"]
    dev_spectrum, dev_edge, refs = ref["spectrum"], float(ref["edge"]), ref["refs"]
    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    bank = torch.load(HERE / selected["base_samples"], map_location="cpu", weights_only=True)
    base_z = bank["two_stage"].float()
    assert base_z.shape == (64, 4, 128, 128) and torch.isfinite(base_z).all()
    state = torch.load(HERE / selected["detail_checkpoint"], map_location="cpu", weights_only=True)
    training = json.loads((HERE / p["p40_training_protocol"]).read_text(encoding="utf-8"))
    model = P40.Net(training["base_channels"]).cuda().eval()
    model.load_state_dict(state["ema"])
    betas = torch.linspace(training["beta_start"], training["beta_end"], training["timesteps"])
    abar = torch.cumprod(1 - betas, 0)
    assert len(betas) == p["detail_ddpm_steps"] == 1000
    endmembers = target["endmembers5"].float()
    features, edges = {"base": [], "graft": []}, {"base": [], "graft": []}
    spectrum_sums = {"base": np.zeros(128, np.float64), "graft": np.zeros(128, np.float64)}
    base16_bank, graft16_bank, base16_rgb, graft16_rgb, graft_latents = [], [], [], [], []
    projection_total, physical_sum_max, physical_min = 0.0, 0.0, float("inf")

    for batch_index in range(4):
        first = batch_index * 16
        z = base_z[first:first + 16]
        with torch.no_grad():
            base_a = R.abundance(z.cuda(), target).cpu()
            parent32 = F.adaptive_avg_pool2d(base_a, (32, 32))
            normalized = P41.sample(model, parent32, betas, abar, None,
                                    p["detail_seed_first_batch"] + batch_index)
            coefficients = normalized.cpu() * state["std"] + state["mean"]
            raw64, _ = P39.synthesis(parent32, coefficients, target["tangent_basis"].float())
            detail64 = raw64 - F.interpolate(parent32, (64, 64), mode="bilinear", align_corners=False)
            detail128 = F.interpolate(detail64, (128, 128), mode="bilinear", align_corners=False)
            raw_graft = base_a + p["detail_gain"] * detail128
            graft_a = project_box_sum1(raw_graft.permute(0, 2, 3, 1).reshape(-1, 5), 0.0)
            graft_a = graft_a.reshape(16, 128, 128, 5).permute(0, 3, 1, 2)
            graft_z = R.z_from_abundance(graft_a.cuda(), target).cpu()
        if not torch.isfinite(graft_a).all():
            raise FloatingPointError((name, batch_index, "graft"))
        for arm, abundance in (("base", base_a), ("graft", graft_a)):
            cubes = torch.einsum("kb,nkhw->nbhw", endmembers, abundance).permute(0, 2, 3, 1).clamp(0, 1).numpy()
            f, e = C.descriptors(cubes)
            features[arm].append(f)
            edges[arm].extend(e.tolist())
            spectrum_sums[arm] += cubes.mean((1, 2)).sum(0)
            if arm == "base":
                base_rgb = cubes[..., [85, 50, 18]]
            else:
                graft_rgb = cubes[..., [85, 50, 18]]
        b16 = F.adaptive_avg_pool2d(base_a, (16, 16))
        g16 = F.adaptive_avg_pool2d(graft_a, (16, 16))
        base16_bank.append(b16)
        graft16_bank.append(g16)
        base16_rgb.append(torch.einsum("kb,nkhw->nbhw", endmembers, b16).permute(0, 2, 3, 1).numpy())
        graft16_rgb.append(torch.einsum("kb,nkhw->nbhw", endmembers, g16).permute(0, 2, 3, 1).numpy())
        graft_latents.append(graft_z.half())
        projection_total += float((graft_a - raw_graft).abs().sum())
        physical_sum_max = max(physical_sum_max, float((graft_a.sum(1) - 1).abs().max()))
        physical_min = min(physical_min, float(graft_a.min()))
        render_page(chain_out / "placeholder", refs, base_rgb[:8], graft_rgb[:8], first)
        render_page(chain_out / "placeholder", refs, base_rgb[8:], graft_rgb[8:], first + 8)
        write(chain_out / "status.json", {"stage": "batch_complete", "batches_done": batch_index + 1,
                                          "elapsed_seconds": time.perf_counter() - started})

    base16, graft16 = torch.cat(base16_bank), torch.cat(graft16_bank)
    graft_z = torch.cat(graft_latents).float()
    scores = C.score_features(train_features, dev_features,
                              {key: np.concatenate(value) for key, value in features.items()})
    spectral_l1 = {key: float(np.abs(value / 64 - dev_spectrum).mean())
                   for key, value in spectrum_sums.items()}
    edge_strength = {"development": dev_edge,
                     **{key: float(np.mean(value)) for key, value in edges.items()}}
    layout = {"a16_abundance_mse": float((base16 - graft16).square().mean()),
              "a16_rgb_gradient_correlation": P119.correlation(
                  P119.rgb_gradient(np.concatenate(base16_rgb)),
                  P119.rgb_gradient(np.concatenate(graft16_rgb)))}
    pair_diversity = {"base": P119.diversity(base16), "graft": P119.diversity(graft16)}
    pair_diversity["retention"] = pair_diversity["graft"] / max(pair_diversity["base"], 1e-12)
    distances, indices, transforms = C.nearest(target["train_z4"].float(), graft_z)
    copy_min = float(min(distances))
    physical = {"sum_max_abs": physical_sum_max, "minimum": physical_min,
                "projection_l1": projection_total / (64 * 5 * 128 * 128)}
    g = p["numerical_gates"]
    base, graft = scores["base"], scores["graft"]
    checks = {
        "all_finite": bool(np.isfinite(np.concatenate(features["graft"])).all()),
        "a16_layout_mse": layout["a16_abundance_mse"] <= g["a16_abundance_mse_max"],
        "a16_gradient_retention": layout["a16_rgb_gradient_correlation"] >= g["a16_rgb_gradient_correlation_min"],
        "KID": graft["KID"] <= base["KID"] + g["kid_allowed_increase"],
        "Frechet": graft["Frechet"] <= base["Frechet"] * (1 + g["frechet_relative_increase_max"]),
        "spectral": spectral_l1["graft"] <= spectral_l1["base"] + g["spectral_l1_allowed_increase"],
        "edge": abs(edge_strength["graft"] - dev_edge) <= abs(edge_strength["base"] - dev_edge) + g["edge_distance_to_development_allowed_increase"],
        "pair_diversity": pair_diversity["retention"] >= g["pair_diversity_retention_min"],
        "not_copy": copy_min >= g["copy_proxy_min_mse"],
        "physical_sum": physical["sum_max_abs"] <= g["physical_sum_max_abs"],
        "physical_nonnegative": physical["minimum"] >= g["physical_min"],
    }
    for metric in ("precision", "recall", "density", "coverage"):
        checks[metric] = graft["PRDC"][metric] >= base["PRDC"][metric] - g["prdc_allowed_drop"]
    best = int(np.argmin(distances))
    torch.save({"graft_z": graft_z.half(), "base_sample_sha256": selected["base_samples_sha256"],
                "detail_checkpoint_sha256": selected["detail_checkpoint_sha256"]},
               chain_out / "graft_latents.pt")
    result = {
        "status": "complete", "chain": name,
        "decision": "visual_review_required" if all(checks.values()) else "fails_frozen_numerical_gate",
        "checks": checks, "scores": scores, "spectral_mean_l1": spectral_l1,
        "edge_strength": edge_strength, "layout_retention": layout,
        "pair_diversity": pair_diversity,
        "copy_proxy": {"min_mse": copy_min, "nearest_index_at_min": int(indices[best]),
                       "D4_at_min": transforms[best]},
        "physical": physical, "elapsed_seconds": time.perf_counter() - started,
        "base_sample_sha256": selected["base_samples_sha256"],
        "detail_checkpoint_sha256": selected["detail_checkpoint_sha256"],
        "graft_latents_sha256": sha(chain_out / "graft_latents.pt"),
        "reference_sha256": reference_record["reference_sha256"],
        "protocol_sha256": sha(PROTOCOL), "test_pixels_accessed": False,
        "claim_boundary": p["claim_boundary"],
    }
    write(chain_out / "complete.json", result)
    del model
    torch.cuda.empty_cache()
    print(json.dumps({"chain": name, "decision": result["decision"], "checks": checks,
                      "base": base, "graft": graft}, ensure_ascii=False), flush=True)


def aggregate(p: dict) -> None:
    rows = []
    for chain in p["chains"]:
        path = OUT / chain["name"] / "complete.json"
        assert path.exists(), f"missing chain {chain['name']}"
        row = json.loads(path.read_text(encoding="utf-8"))
        assert row["status"] == "complete" and row["protocol_sha256"] == sha(PROTOCOL)
        assert row["base_sample_sha256"] == chain["base_samples_sha256"]
        assert row["detail_checkpoint_sha256"] == chain["detail_checkpoint_sha256"]
        rows.append(row)
    measures = {
        "KID": lambda r, arm: r["scores"][arm]["KID"],
        "Frechet": lambda r, arm: r["scores"][arm]["Frechet"],
        "precision": lambda r, arm: r["scores"][arm]["PRDC"]["precision"],
        "recall": lambda r, arm: r["scores"][arm]["PRDC"]["recall"],
        "density": lambda r, arm: r["scores"][arm]["PRDC"]["density"],
        "coverage": lambda r, arm: r["scores"][arm]["PRDC"]["coverage"],
        "spectral_mean_L1": lambda r, arm: r["spectral_mean_l1"][arm],
    }
    summary = {}
    for metric, getter in measures.items():
        base = np.asarray([getter(row, "base") for row in rows])
        graft = np.asarray([getter(row, "graft") for row in rows])
        delta = graft - base
        summary[metric] = {"base_by_chain": base.tolist(), "graft_by_chain": graft.tolist(),
                           "graft_minus_base_by_chain": delta.tolist(),
                           "mean_delta": float(delta.mean()), "sample_sd_delta": float(delta.std(ddof=1))}
    numerical = all(all(row["checks"].values()) for row in rows)
    result = {"status": "complete", "decision": "visual_review_required" if numerical else "fails_training_seed_numerical_reproducibility",
              "all_three_numerical_pass": numerical, "chains": [row["chain"] for row in rows],
              "metrics": summary, "per_chain_checks": {row["chain"]: row["checks"] for row in rows},
              "independent_training_replicates": 3, "generated_per_replicate": 64,
              "protocol_sha256": sha(PROTOCOL), "test_pixels_accessed": False,
              "claim_boundary": p["claim_boundary"]}
    write(OUT / "complete.json", result)
    print(json.dumps({"decision": result["decision"], "mean_deltas": {k: v["mean_delta"] for k, v in summary.items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--chain", choices=("main", "replica_10111", "replica_10112"))
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    assert sum((args.prepare, bool(args.chain), args.aggregate)) == 1
    frozen = protocol()
    if args.prepare:
        prepare(frozen)
    elif args.chain:
        one_chain(frozen, args.chain)
    else:
        aggregate(frozen)
