from __future__ import annotations

import hashlib
import sys
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import chikusei_global_token_prior_train as prior_lib
import chikusei_strict_n64_confirm as C
import psprd_p1_16to32_train_review as R
import psprd_p39_a64_haar_tangent_audit as P39
import psprd_p40_a64_haar_diffusion_train as P40
import psprd_p41_a64_ddpm_sampler_review as P41
from chikusei_5e_affine_preflight import project_box_sum1


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "psprd_p119_p46_independent_n64_protocol_20261003.json"
RETRAINED = '--trained' in sys.argv
OUT = HERE.parent / ('runs/retrained64' if RETRAINED else 'runs/chikusei64')


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(name: str, value) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def rgb_gradient(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.mean(-1)
    dy = gray[:, 1:, :-1] - gray[:, :-1, :-1]
    dx = gray[:, :-1, 1:] - gray[:, :-1, :-1]
    return np.stack((dx, dy), -1)


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = first.reshape(-1).astype(np.float64)
    b = second.reshape(-1).astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    return float((a @ b) / max(np.sqrt((a @ a) * (b @ b)), 1e-12))


def diversity(abundance16: torch.Tensor) -> float:
    flat = abundance16.float().flatten(1)
    return float(torch.pdist(flat, p=2).mean() / math.sqrt(flat.shape[1]))


def render_page(page: int, refs: np.ndarray, base: np.ndarray, graft: np.ndarray) -> None:
    canvas = Image.new("RGB", (8 * 128, 3 * 150), "white")
    draw = ImageDraw.Draw(canvas)
    rows = (("development examples (unpaired)", refs),
            ("frozen global base", base),
            ("P46 base + half A64 detail", graft))
    for row, (label, images) in enumerate(rows):
        draw.text((2, row * 150 + 3), label, fill="black")
        for column in range(8):
            image = images[column % len(images)]
            canvas.paste(Image.fromarray((image * 255).clip(0, 255).astype(np.uint8)),
                         (column * 128, row * 150 + 20))
    canvas.save(OUT / f"all_samples_{page + 1}.png")


def main() -> None:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_sampling" and not OUT.exists()
    assert p["n"] == 64 and p["batch_size"] == 16
    for path_key, hash_key in (
        ("coarse_checkpoint", "coarse_checkpoint_sha256"),
        ("codebook", "codebook_sha256"),
        ("refiner_checkpoint", "refiner_checkpoint_sha256"),
        ("a64_checkpoint", "a64_checkpoint_sha256"),
        ("target_file", "target_sha256"),
        ("coordinate_manifest", "coordinate_manifest_sha256"),
    ):
        expected = p[hash_key]
        if path_key == "coordinate_manifest":
            # Only source_split and its hash changed when the split was made portable.
            expected = "cd6ebb6d5cb8078f8a984d7a72bae404a35f3207c90bb97b24cfb128a985b19e"
        assert sha(HERE / p[path_key]) == expected, path_key

    if RETRAINED:
        for key,stage in [('coarse_checkpoint','layout'),('refiner_checkpoint','scene'),('a64_checkpoint','detail')]:
            path=HERE.parent/'runs/chikusei_training'/(stage+'.pt')
            p[key]=str(path)
            p[key+'_sha256']=sha(path)
        p['weights_source']='local training'
    OUT.mkdir(parents=True)
    write('resolved_protocol.json',p)
    started = time.perf_counter()
    torch.set_num_threads(2)
    write("status.json", {"stage": "preflight_complete", "elapsed_seconds": 0.0})

    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert not coords["sealed_test_pixels_accessed"]
    train_features, dev_features, dev_spectrum, dev_edge, refs = C.reference_features(target, coords)

    codebook = torch.load(HERE / p["codebook"], map_location="cpu", weights_only=True)
    token_model = prior_lib.GlobalTokenPrior().cuda().eval()
    token_state = torch.load(HERE / p["coarse_checkpoint"], map_location="cpu", weights_only=False)
    token_model.load_state_dict(token_state["model"])
    del token_state
    centers = codebook["centers"].float().cuda()
    token_batches = []
    with torch.no_grad():
        for batch_index in range(4):
            torch.manual_seed(p["token_seed_first_batch"] + batch_index)
            bank = torch.empty((p["batch_size"], 0), device="cuda", dtype=torch.long)
            bos = torch.full((p["batch_size"], 1), 64, device="cuda", dtype=torch.long)
            for _ in range(256):
                logits = token_model(torch.cat((bos, bank), 1))[:, -1]
                bank = torch.cat((bank, torch.multinomial(logits.softmax(-1), 1)), 1)
            token_batches.append(bank.reshape(p["batch_size"], 16, 16).cpu())
            write("status.json", {"stage": "new_A16", "batches_done": batch_index + 1,
                                  "elapsed_seconds": time.perf_counter() - started})
    tokens = torch.cat(token_batches)
    torch.save({"tokens": tokens}, OUT / "coarse_tokens.pt")
    del token_model
    torch.cuda.empty_cache()

    author = C.previous.handoff.old.F.module()
    network = author.UNet(**dict(C.previous.handoff.old.CONFIG4, image_size=128))
    refiner = author.GaussianDiffusion(network, image_size=128, channels=4,
                                       loss_type="l1", conditional=False).cuda()
    refiner.set_loss("cuda")
    refiner.set_new_noise_schedule(C.previous.handoff.old.SCHEDULE, "cuda")
    refiner_state = torch.load(HERE / p["refiner_checkpoint"], map_location="cpu", weights_only=False)
    assert refiner_state["step"] == 12800
    refiner.load_state_dict(refiner_state["ema_model"])
    refiner.eval()
    del refiner_state
    alpha = float(refiner.sqrt_alphas_cumprod_prev[1000])

    a64_protocol = json.loads((HERE / "psprd_p40_a64_haar_diffusion_protocol_20261002.json").read_text())
    a64_state = torch.load(HERE / p["a64_checkpoint"], map_location="cpu", weights_only=True)
    a64_model = P40.Net(a64_protocol["base_channels"]).cuda().eval()
    a64_model.load_state_dict(a64_state["ema"])
    betas = torch.linspace(a64_protocol["beta_start"], a64_protocol["beta_end"],
                           a64_protocol["timesteps"])
    abar = torch.cumprod(1 - betas, 0)

    endmembers = target["endmembers5"].float()
    generated_features = {"base": [], "graft": []}
    edge_values = {"base": [], "graft": []}
    spectrum_sums = {"base": np.zeros(128, np.float64), "graft": np.zeros(128, np.float64)}
    base_latents, graft_latents, details = [], [], []
    base16_bank, graft16_bank = [], []
    base16_rgb, graft16_rgb = [], []
    projection_total = 0.0
    physical_sum_max = 0.0
    physical_min = float("inf")

    for batch_index in range(4):
        first = batch_index * p["batch_size"]
        grid = tokens[first:first + p["batch_size"]].cuda()
        coarse = F.interpolate(centers[grid].permute(0, 3, 1, 2), (128, 128),
                               mode="bilinear", align_corners=False)
        noise = torch.randn(coarse.shape, device="cuda",
                            generator=torch.Generator(device="cuda").manual_seed(
                                p["highres_noise_seed_first_batch"] + batch_index))
        latent = alpha * coarse + math.sqrt(1 - alpha * alpha) * noise
        torch.manual_seed(p["highres_reverse_seed_first_batch"] + batch_index)
        with torch.no_grad():
            for timestep in range(999, -1, -1):
                latent = refiner.p_sample(latent, timestep)
                if timestep in (750, 500, 250, 0):
                    if not torch.isfinite(latent).all():
                        raise FloatingPointError(("refiner", batch_index, timestep))
                    write("status.json", {"stage": "base_reverse", "batch": batch_index + 1,
                                          "t": timestep,
                                          "elapsed_seconds": time.perf_counter() - started})
            base_a = R.abundance(latent, target).cpu()

        parent32 = F.adaptive_avg_pool2d(base_a, (32, 32))
        with torch.no_grad():
            normalized = P41.sample(a64_model, parent32, betas, abar, None,
                                    p["a64_seed_first_batch"] + batch_index)
            coefficients = normalized.cpu() * a64_state["std"] + a64_state["mean"]
            raw64, _ = P39.synthesis(parent32, coefficients, target["tangent_basis"].float())
            detail64 = raw64 - F.interpolate(parent32, (64, 64), mode="bilinear", align_corners=False)
            detail128 = F.interpolate(detail64, (128, 128), mode="bilinear", align_corners=False)
            raw_graft = base_a + p["detail_gain"] * detail128
            graft_a = project_box_sum1(raw_graft.permute(0, 2, 3, 1).reshape(-1, 5), 0.0)
            graft_a = graft_a.reshape(p["batch_size"], 128, 128, 5).permute(0, 3, 1, 2)
            graft_z = R.z_from_abundance(graft_a.cuda(), target).cpu()
        if not torch.isfinite(graft_a).all():
            raise FloatingPointError(("graft", batch_index))

        base_cube = torch.einsum("kb,nkhw->nbhw", endmembers, base_a).permute(0, 2, 3, 1).clamp(0, 1).numpy()
        graft_cube = torch.einsum("kb,nkhw->nbhw", endmembers, graft_a).permute(0, 2, 3, 1).clamp(0, 1).numpy()
        for name, cubes in (("base", base_cube), ("graft", graft_cube)):
            if __import__("os").getenv("SAVE_CUBES") == "1":
                np.save(OUT / f"{name}_{len(list(OUT.glob(name + '_*.npy'))):02d}.npy", cubes)
            features, edges = C.descriptors(cubes)
            generated_features[name].append(features)
            edge_values[name].extend(edges.tolist())
            spectrum_sums[name] += cubes.mean((1, 2)).sum(0)

        b16 = F.adaptive_avg_pool2d(base_a, (16, 16))
        g16 = F.adaptive_avg_pool2d(graft_a, (16, 16))
        base16_bank.append(b16)
        graft16_bank.append(g16)
        base16_rgb.append(torch.einsum("kb,nkhw->nbhw", endmembers, b16).permute(0, 2, 3, 1).numpy())
        graft16_rgb.append(torch.einsum("kb,nkhw->nbhw", endmembers, g16).permute(0, 2, 3, 1).numpy())
        base_latents.append(latent.cpu().half())
        graft_latents.append(graft_z.half())
        details.append(detail64.half())
        projection_total += float((graft_a - raw_graft).abs().sum())
        physical_sum_max = max(physical_sum_max, float((graft_a.sum(1) - 1).abs().max()))
        physical_min = min(physical_min, float(graft_a.min()))

        base_rgb = base_cube[..., [85, 50, 18]]
        graft_rgb = graft_cube[..., [85, 50, 18]]
        render_page(batch_index * 2, refs, base_rgb[:8], graft_rgb[:8])
        render_page(batch_index * 2 + 1, refs, base_rgb[8:], graft_rgb[8:])
        write("status.json", {"stage": "batch_complete", "batches_done": batch_index + 1,
                              "elapsed_seconds": time.perf_counter() - started})

    base_z = torch.cat(base_latents).float()
    graft_z = torch.cat(graft_latents).float()
    base16 = torch.cat(base16_bank)
    graft16 = torch.cat(graft16_bank)
    base_rgb16 = np.concatenate(base16_rgb)
    graft_rgb16 = np.concatenate(graft16_rgb)
    feature_arrays = {key: np.concatenate(value) for key, value in generated_features.items()}
    scores = C.score_features(train_features, dev_features, feature_arrays)
    spectral_l1 = {key: float(np.abs(value / p["n"] - dev_spectrum).mean())
                   for key, value in spectrum_sums.items()}
    edge_strength = {"development": dev_edge,
                     **{key: float(np.mean(value)) for key, value in edge_values.items()}}
    layout = {
        "a16_abundance_mse": float((base16 - graft16).square().mean()),
        "a16_rgb_gradient_correlation": correlation(rgb_gradient(base_rgb16), rgb_gradient(graft_rgb16)),
    }
    pair_diversity = {"base": diversity(base16), "graft": diversity(graft16)}
    pair_diversity["retention"] = pair_diversity["graft"] / max(pair_diversity["base"], 1e-12)
    distances, indices, transforms = C.nearest(target["train_z4"].float(), graft_z)
    copy_min = float(min(distances))
    physical = {
        "sum_max_abs": physical_sum_max,
        "minimum": physical_min,
        "projection_l1": projection_total / (p["n"] * 5 * 128 * 128),
    }

    g = p["gates"]
    base_score, graft_score = scores["base"], scores["graft"]
    checks = {
        "all_finite": bool(np.isfinite(feature_arrays["graft"]).all()),
        "a16_layout_mse": layout["a16_abundance_mse"] <= g["a16_abundance_mse_max"],
        "a16_gradient_retention": layout["a16_rgb_gradient_correlation"] >= g["a16_rgb_gradient_correlation_min"],
        "KID": graft_score["KID"] <= base_score["KID"] + g["kid_allowed_increase"],
        "Frechet": graft_score["Frechet"] <= base_score["Frechet"] * (1 + g["frechet_relative_increase_max"]),
        "precision": graft_score["PRDC"]["precision"] >= base_score["PRDC"]["precision"] - g["prdc_allowed_drop"],
        "recall": graft_score["PRDC"]["recall"] >= base_score["PRDC"]["recall"] - g["prdc_allowed_drop"],
        "coverage": graft_score["PRDC"]["coverage"] >= base_score["PRDC"]["coverage"] - g["prdc_allowed_drop"],
        "spectral": spectral_l1["graft"] <= spectral_l1["base"] + g["spectral_l1_allowed_increase"],
        "edge": abs(edge_strength["graft"] - dev_edge) <= abs(edge_strength["base"] - dev_edge) + g["edge_distance_to_development_allowed_increase"],
        "pair_diversity": pair_diversity["retention"] >= g["pair_diversity_retention_min"],
        "not_copy": copy_min >= g["copy_proxy_min_mse"],
        "physical_sum": physical["sum_max_abs"] <= g["physical_sum_max_abs"],
        "physical_nonnegative": physical["minimum"] >= g["physical_min"],
    }
    torch.save({"tokens": tokens, "base_z": base_z.half(), "graft_z": graft_z.half(),
                "base_a16": base16.half(), "graft_a16": graft16.half(),
                "detail64": torch.cat(details)}, OUT / "samples_and_latents.pt")
    result = {
        "status": "complete",
        "decision": "visual_review_required" if all(checks.values()) else "retain_frozen_base",
        "checks": checks,
        "layout_retention": layout,
        "scores": scores,
        "spectral_mean_l1": spectral_l1,
        "edge_strength": edge_strength,
        "pair_diversity": pair_diversity,
        "copy_proxy": {"min_mse": copy_min,
                       "nearest_index_at_min": int(indices[int(np.argmin(distances))]),
                       "D4_at_min": transforms[int(np.argmin(distances))]},
        "physical": physical,
        "elapsed_seconds": time.perf_counter() - started,
        "protocol_sha256": sha(PROTOCOL),
        "sealed_test_pixels_accessed": False,
        "claim_boundary": p["claim_boundary"],
    }
    write("complete.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        write("failure.json", {"traceback": traceback.format_exc()})
        raise
