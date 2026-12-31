"""Frozen descriptive P46 versus equal-energy Gaussian A64-detail control."""
from __future__ import annotations

import argparse
import hashlib
import json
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
PROTOCOL = HERE / "psprd_p46_gaussian_detail_control_protocol_20261003.json"
OUT = HERE / "psprd_p46_gaussian_detail_control_20261003"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_protocol() -> tuple[dict, dict]:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_gaussian_control_sampling"
    source_path = HERE / p["source_three_chain_protocol"]
    assert sha(source_path) == p["source_three_chain_protocol_sha256"]
    source = json.loads(source_path.read_text(encoding="utf-8"))
    assert [c["name"] for c in source["chains"]] == p["chains"]
    assert p["n_per_chain"] == 64 and p["batch_size"] == 16
    assert p["learned_detail_seed_first_batch"] == source["detail_seed_first_batch"]
    assert source["detail_gain"] == 0.5 and not p["test_pixels_accessed"]
    return p, source


def render_page(path: Path, refs: np.ndarray, rgb: dict[str, np.ndarray], first: int) -> None:
    arms = (("development, unpaired", refs), ("frozen global base", rgb["base"]),
            ("learned P46 A64 detail", rgb["learned"]), ("matched Gaussian A64 detail", rgb["gaussian"]))
    canvas = Image.new("RGB", (8 * 128, 4 * 150), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (label, images) in enumerate(arms):
        draw.text((3, row * 150 + 3), label, fill="black")
        for col in range(8):
            pixels = (images[col % len(images)] * 255).clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(pixels), (col * 128, row * 150 + 20))
    canvas.save(path.parent / f"all_samples_{first // 8 + 1}.png")


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.square().mean(dim=(1, 2, 3)).sqrt()


def one_chain(name: str) -> None:
    p, source = read_protocol()
    selected = next(c for c in source["chains"] if c["name"] == name)
    source_result = json.loads((HERE / p["source_three_chain_evaluation"]).read_text(encoding="utf-8"))
    assert source_result["protocol_sha256"] == p["source_three_chain_protocol_sha256"]
    reference_dir = HERE / "psprd_p46_three_chain_dev64_review_20261003"
    ref_record = json.loads((reference_dir / "reference_prepared.json").read_text(encoding="utf-8"))
    reference_file = reference_dir / "train_development_reference.npz"
    assert sha(reference_file) == ref_record["reference_sha256"]
    assert sha(HERE / selected["base_samples"]) == selected["base_samples_sha256"]
    assert sha(HERE / selected["detail_checkpoint"]) == selected["detail_checkpoint_sha256"]
    chain_out = OUT / name
    assert not chain_out.exists(), "Never overwrite an ablation chain"
    chain_out.mkdir(parents=True)
    torch.set_num_threads(2)
    ref = np.load(reference_file)
    target = torch.load(HERE / source["target_file"], map_location="cpu", weights_only=True, mmap=True)
    bank = torch.load(HERE / selected["base_samples"], map_location="cpu", weights_only=True)
    base_z = bank["two_stage"].float()
    assert base_z.shape == (64, 4, 128, 128)
    state = torch.load(HERE / selected["detail_checkpoint"], map_location="cpu", weights_only=True)
    training = json.loads((HERE / source["p40_training_protocol"]).read_text(encoding="utf-8"))
    model = P40.Net(training["base_channels"]).cuda().eval()
    model.load_state_dict(state["ema"])
    betas = torch.linspace(training["beta_start"], training["beta_end"], training["timesteps"])
    abar = torch.cumprod(1 - betas, 0)
    assert len(betas) == 1000
    endmembers = target["endmembers5"].float()
    features: dict[str, list[np.ndarray]] = {key: [] for key in ("base", "learned", "gaussian")}
    spectra = {key: np.zeros(128, np.float64) for key in features}
    edges: dict[str, list[float]] = {key: [] for key in features}
    a16: dict[str, list[torch.Tensor]] = {key: [] for key in features}
    a16_rgb: dict[str, list[np.ndarray]] = {key: [] for key in features}
    amplitude = {key: [] for key in ("learned_preprojection", "gaussian_preprojection",
                                      "learned_postprojection", "gaussian_postprojection",
                                      "gaussian_scale")}
    projection = {key: 0.0 for key in ("learned", "gaussian")}
    minimum = {key: float("inf") for key in ("learned", "gaussian")}
    sum_max = {key: 0.0 for key in ("learned", "gaussian")}
    generated_latent = {key: [] for key in ("learned", "gaussian")}
    for batch_index in range(4):
        first = batch_index * 16
        z = base_z[first:first + 16]
        with torch.no_grad():
            base_a = R.abundance(z.cuda(), target).cpu()
            parent32 = F.adaptive_avg_pool2d(base_a, (32, 32))
            normalized = P41.sample(model, parent32, betas, abar, None,
                                    p["learned_detail_seed_first_batch"] + batch_index)
            learned_coeff = normalized.cpu() * state["std"] + state["mean"]
            learned64, _ = P39.synthesis(parent32, learned_coeff, target["tangent_basis"].float())
            parent64 = F.interpolate(parent32, (64, 64), mode="bilinear", align_corners=False)
            learned_detail = F.interpolate(learned64 - parent64, (128, 128),
                                           mode="bilinear", align_corners=False)
            generator = torch.Generator(device="cpu").manual_seed(
                p["gaussian_control_seed_first_batch"] + batch_index)
            gaussian_coeff = torch.randn(learned_coeff.shape, generator=generator)
            gaussian_coeff = gaussian_coeff * state["std"] + state["mean"]
            gaussian64, _ = P39.synthesis(parent32, gaussian_coeff,
                                          target["tangent_basis"].float())
            gaussian_detail = F.interpolate(gaussian64 - parent64, (128, 128),
                                            mode="bilinear", align_corners=False)
            scale = rms(learned_detail) / rms(gaussian_detail).clamp_min(1e-12)
            gaussian_detail = gaussian_detail * scale[:, None, None, None]
            details = {"learned": learned_detail, "gaussian": gaussian_detail}
            abundance = {"base": base_a}
            for arm, detail in details.items():
                raw = base_a + p.get("detail_gain", source["detail_gain"]) * detail
                a = project_box_sum1(raw.permute(0, 2, 3, 1).reshape(-1, 5), 0.0)
                a = a.reshape(16, 128, 128, 5).permute(0, 3, 1, 2)
                assert torch.isfinite(a).all()
                abundance[arm] = a
                projection[arm] += float((a - raw).abs().sum())
                minimum[arm] = min(minimum[arm], float(a.min()))
                sum_max[arm] = max(sum_max[arm], float((a.sum(1) - 1).abs().max()))
                generated_latent[arm].append(R.z_from_abundance(a.cuda(), target).cpu().half())
                amplitude[f"{arm}_preprojection"].extend(rms(detail).tolist())
                amplitude[f"{arm}_postprojection"].extend(rms(a - base_a).tolist())
            amplitude["gaussian_scale"].extend(scale.tolist())
        rgb = {}
        for arm, a in abundance.items():
            cubes = torch.einsum("kb,nkhw->nbhw", endmembers, a)
            cubes = cubes.permute(0, 2, 3, 1).clamp(0, 1).numpy()
            f, e = C.descriptors(cubes)
            features[arm].append(f)
            spectra[arm] += cubes.mean((1, 2)).sum(0)
            edges[arm].extend(e.tolist())
            a16_batch = F.adaptive_avg_pool2d(a, (16, 16))
            a16[arm].append(a16_batch)
            a16_rgb[arm].append(torch.einsum("kb,nkhw->nbhw", endmembers, a16_batch)
                                .permute(0, 2, 3, 1).numpy())
            rgb[arm] = cubes[..., [85, 50, 18]]
        for offset in (0, 8):
            render_page(chain_out / "placeholder", ref["refs"],
                        {arm: value[offset:offset + 8] for arm, value in rgb.items()},
                        first + offset)
        write(chain_out / "status.json", {"stage": "batch_complete", "batches_done": batch_index + 1})
    all_features = {arm: np.concatenate(parts) for arm, parts in features.items()}
    scores = C.score_features(ref["train"], ref["development"], all_features)
    prior = json.loads((reference_dir / name / "complete.json").read_text(encoding="utf-8"))
    for arm, old in (("base", "base"), ("learned", "graft")):
        assert abs(scores[arm]["KID"] - prior["scores"][old]["KID"]) < 1e-5
        assert abs(scores[arm]["PRDC"]["recall"] - prior["scores"][old]["PRDC"]["recall"]) < 1e-8
    low = {arm: torch.cat(rows) for arm, rows in a16.items()}
    layout = {}
    diversity = {}
    for arm in ("learned", "gaussian"):
        layout[arm] = {
            "a16_abundance_mse": float((low[arm] - low["base"]).square().mean()),
            "a16_rgb_gradient_correlation": P119.correlation(
                P119.rgb_gradient(np.concatenate(a16_rgb["base"])),
                P119.rgb_gradient(np.concatenate(a16_rgb[arm]))),
        }
        diversity[arm] = P119.diversity(low[arm]) / max(P119.diversity(low["base"]), 1e-12)
    copy = {}
    for arm in ("learned", "gaussian"):
        latents = torch.cat(generated_latent[arm]).float()
        distances, _, _ = C.nearest(target["train_z4"].float(), latents)
        copy[arm] = float(min(distances))
    physical = {arm: {"sum_max_abs": sum_max[arm], "minimum": minimum[arm],
                      "projection_l1": projection[arm] / (64 * 5 * 128 * 128)}
                for arm in ("learned", "gaussian")}
    result = {
        "status": "complete", "chain": name,
        "scores": scores,
        "spectral_mean_l1": {arm: float(np.abs(spectra[arm] / 64 - ref["spectrum"]).mean())
                             for arm in features},
        "edge_strength": {"development": float(ref["edge"]),
                          **{arm: float(np.mean(value)) for arm, value in edges.items()}},
        "layout_retention": layout,
        "pair_diversity_retention": diversity,
        "nearest_training_D4_mse": copy,
        "physical": physical,
        "amplitude": {key: {"mean": float(np.mean(value)), "min": float(np.min(value)),
                            "max": float(np.max(value))} for key, value in amplitude.items()},
        "protocol_sha256": sha(PROTOCOL),
        "source_chain_result_sha256": sha(reference_dir / name / "complete.json"),
        "test_pixels_accessed": False,
        "claim_boundary": p["decision_rule"],
    }
    write(chain_out / "complete.json", result)
    print(json.dumps({"chain": name, "base": scores["base"], "learned": scores["learned"],
                      "gaussian": scores["gaussian"]}), flush=True)


def aggregate() -> None:
    p, _ = read_protocol()
    rows = [json.loads((OUT / name / "complete.json").read_text(encoding="utf-8"))
            for name in p["chains"]]
    metric = {
        "KID": lambda row, arm: row["scores"][arm]["KID"],
        "Frechet": lambda row, arm: row["scores"][arm]["Frechet"],
        "precision": lambda row, arm: row["scores"][arm]["PRDC"]["precision"],
        "recall": lambda row, arm: row["scores"][arm]["PRDC"]["recall"],
        "density": lambda row, arm: row["scores"][arm]["PRDC"]["density"],
        "coverage": lambda row, arm: row["scores"][arm]["PRDC"]["coverage"],
        "spectral_mean_L1": lambda row, arm: row["spectral_mean_l1"][arm],
    }
    summary = {}
    for name, getter in metric.items():
        values = {arm: [getter(row, arm) for row in rows]
                  for arm in ("base", "learned", "gaussian")}
        values["learned_minus_gaussian"] = [a - b for a, b in
                                             zip(values["learned"], values["gaussian"])]
        values["mean_learned_minus_gaussian"] = float(np.mean(values["learned_minus_gaussian"]))
        summary[name] = values
    result = {
        "status": "complete_descriptive_mechanism_ablation",
        "chains": p["chains"], "n_per_chain": p["n_per_chain"],
        "metrics": summary,
        "protocol_sha256": sha(PROTOCOL),
        "prior_all_seed_recall_gate_passed": False,
        "decision": "mechanism_evidence_only_no_p46_promotion",
        "test_pixels_accessed": False,
    }
    assert not (OUT / "complete.json").exists()
    write(OUT / "complete.json", result)
    print(json.dumps({"decision": result["decision"], "metrics": summary}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain", choices=("main", "replica_10111", "replica_10112"))
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        aggregate()
    else:
        assert args.chain
        one_chain(args.chain)
