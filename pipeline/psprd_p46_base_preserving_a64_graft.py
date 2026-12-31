from __future__ import annotations

import hashlib
import json
import traceback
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
from chikusei_5e_affine_preflight import project_box_sum1


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p46_base_preserving_a64_graft_protocol_20261002.json"
OUT = HERE / "psprd_p46_base_preserving_a64_graft_20261002"


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def rgb_gradient(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.mean(-1)
    dy = gray[:, 1:, :-1] - gray[:, :-1, :-1]
    dx = gray[:, :-1, 1:] - gray[:, :-1, :-1]
    return np.stack((dx, dy), -1)


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = first.reshape(-1).astype(np.float64)
    b = second.reshape(-1).astype(np.float64)
    a -= a.mean(); b -= b.mean()
    return float((a @ b) / max(np.sqrt((a @ a) * (b @ b)), 1e-12))


def render(refs: np.ndarray, base: np.ndarray, graft: np.ndarray) -> None:
    for page in range(4):
        canvas = Image.new("RGB", (8 * 128, 3 * 150), "white")
        draw = ImageDraw.Draw(canvas)
        rows = (("development", refs),
                ("frozen full-DDPM base", base[page * 8:(page + 1) * 8]),
                ("base + A64 physical detail", graft[page * 8:(page + 1) * 8]))
        for row, (label, images) in enumerate(rows):
            draw.text((2, row * 150 + 3), label, fill="black")
            for column in range(8):
                image = images[column % len(images)]
                canvas.paste(Image.fromarray((image * 255).clip(0, 255).astype(np.uint8)),
                             (column * 128, row * 150 + 20))
        canvas.save(OUT / f"all_samples_{page + 1}.png")


def main() -> None:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_evaluation" and not OUT.exists()
    inputs = (("base_latents", "base_latents_sha256"),
              ("a64_checkpoint", "a64_checkpoint_sha256"),
              ("target_file", "target_sha256"),
              ("coordinate_manifest", "coordinate_manifest_sha256"))
    for path_key, hash_key in inputs:
        assert sha(HERE / p[path_key]) == p[hash_key], path_key
    OUT.mkdir()

    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    cached = torch.load(HERE / p["base_latents"], map_location="cpu", weights_only=True)
    base_z = cached["two_stage"][:p["n"]].float()
    with torch.no_grad():
        base_a = R.abundance(base_z.cuda(), target).cpu()
    parent32 = F.adaptive_avg_pool2d(base_a, (32, 32))

    train_protocol = json.loads((HERE / "psprd_p40_a64_haar_diffusion_protocol_20261002.json").read_text())
    state = torch.load(HERE / p["a64_checkpoint"], map_location="cpu", weights_only=True)
    model = P40.Net(train_protocol["base_channels"]).cuda().eval()
    model.load_state_dict(state["ema"])
    betas = torch.linspace(train_protocol["beta_start"], train_protocol["beta_end"], train_protocol["timesteps"])
    abar = torch.cumprod(1 - betas, 0)
    with torch.no_grad():
        normalized = P41.sample(model, parent32, betas, abar, None, p["a64_seed"])
        coefficients = normalized.cpu() * state["std"] + state["mean"]
        raw64, _ = P39.synthesis(parent32, coefficients, target["tangent_basis"].float())
        detail64 = raw64 - F.interpolate(parent32, (64, 64), mode="bilinear", align_corners=False)
        detail128 = F.interpolate(detail64, (128, 128), mode="bilinear", align_corners=False)
        raw_candidate = base_a + p["detail_gain"] * detail128
        candidate_a = project_box_sum1(raw_candidate.permute(0, 2, 3, 1).reshape(-1, 5), 0.0)
        candidate_a = candidate_a.reshape(p["n"], 128, 128, 5).permute(0, 3, 1, 2)
        candidate_z = R.z_from_abundance(candidate_a.cuda(), target).cpu()

    endmembers = target["endmembers5"].float()
    base_cube = torch.einsum("kb,nkhw->nbhw", endmembers, base_a).permute(0, 2, 3, 1).clamp(0, 1).numpy()
    candidate_cube = torch.einsum("kb,nkhw->nbhw", endmembers, candidate_a).permute(0, 2, 3, 1).clamp(0, 1).numpy()
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text())
    train_features, dev_features, dev_spectrum, dev_edge, refs = C.reference_features(target, coords)
    generated_features = {}
    edge_strength = {}
    spectral_l1 = {}
    for name, cubes in (("base", base_cube), ("graft", candidate_cube)):
        generated_features[name], edges = C.descriptors(cubes)
        edge_strength[name] = float(edges.mean())
        spectral_l1[name] = float(np.abs(cubes.mean((0, 1, 2)) - dev_spectrum).mean())
    scores = C.score_features(train_features, dev_features, generated_features)

    base16 = F.adaptive_avg_pool2d(base_a, (16, 16))
    graft16 = F.adaptive_avg_pool2d(candidate_a, (16, 16))
    a16_mse = float((base16 - graft16).square().mean())
    base16_rgb = torch.einsum("kb,nkhw->nbhw", endmembers, base16).permute(0, 2, 3, 1).numpy()
    graft16_rgb = torch.einsum("kb,nkhw->nbhw", endmembers, graft16).permute(0, 2, 3, 1).numpy()
    a16_gradient_correlation = correlation(rgb_gradient(base16_rgb), rgb_gradient(graft16_rgb))

    distances, _, _ = C.nearest(target["train_z4"].float(), candidate_z)
    copy_min = float(min(distances))
    physical = {
        "sum_max_abs": float((candidate_a.sum(1) - 1).abs().max()),
        "minimum": float(candidate_a.min()),
        "projection_l1": float((candidate_a - raw_candidate).abs().mean())
    }
    g = p["gates"]
    base_score, graft_score = scores["base"], scores["graft"]
    checks = {
        "all_finite": bool(np.isfinite(candidate_cube).all()),
        "a16_layout_mse": a16_mse <= g["a16_abundance_mse_max"],
        "a16_gradient_retention": a16_gradient_correlation >= g["a16_rgb_gradient_correlation_min"],
        "KID": graft_score["KID"] <= base_score["KID"] + g["kid_allowed_increase"],
        "Frechet": graft_score["Frechet"] <= base_score["Frechet"] * (1 + g["frechet_relative_increase_max"]),
        "precision": graft_score["PRDC"]["precision"] >= base_score["PRDC"]["precision"] - g["prdc_allowed_drop"],
        "recall": graft_score["PRDC"]["recall"] >= base_score["PRDC"]["recall"] - g["prdc_allowed_drop"],
        "coverage": graft_score["PRDC"]["coverage"] >= base_score["PRDC"]["coverage"] - g["prdc_allowed_drop"],
        "spectral": spectral_l1["graft"] <= spectral_l1["base"] + g["spectral_l1_allowed_increase"],
        "edge": abs(edge_strength["graft"] - dev_edge) <= abs(edge_strength["base"] - dev_edge) + g["edge_distance_to_development_allowed_increase"],
        "not_copy": copy_min >= g["copy_proxy_min_mse"],
        "physical_sum": physical["sum_max_abs"] <= g["physical_sum_max_abs"],
        "physical_nonnegative": physical["minimum"] >= g["physical_min"]
    }
    render(refs, base_cube[..., [85, 50, 18]], candidate_cube[..., [85, 50, 18]])
    torch.save({"base_z": base_z.half(), "candidate_z": candidate_z.half(),
                "parent32": parent32.half(), "detail64": detail64.half()}, OUT / "samples_and_latents.pt")
    result = {
        "status": "complete",
        "decision": "visual_review_required" if all(checks.values()) else "retain_frozen_base",
        "checks": checks,
        "layout_retention": {"a16_abundance_mse": a16_mse,
                             "a16_rgb_gradient_correlation": a16_gradient_correlation},
        "scores": scores,
        "spectral_mean_l1": spectral_l1,
        "edge_strength": {"development": dev_edge, **edge_strength},
        "copy_proxy_min_mse": copy_min,
        "physical": physical,
        "protocol_sha256": sha(PROTOCOL),
        "sealed_test_pixels_accessed": False,
        "claim_boundary": p["claim_boundary"]
    }
    write(OUT / "complete.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        write(OUT / "failure.json", {"traceback": traceback.format_exc()})
        raise
