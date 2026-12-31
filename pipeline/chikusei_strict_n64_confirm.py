"""New-seed, paired bounded-versus-strict decoder confirmation for Chikusei."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA

import chikusei_two_stage_n64_review as previous
import chikusei_global_token_prior_train as prior_lib
from chikusei_5e_affine_preflight import project_box_sum1
from chikusei_handoff_copy_audit import nearest

HERE = Path(__file__).resolve().parent
P = HERE / "chikusei_strict_n64_confirm_protocol_20260930.json"
OUT = HERE / "chikusei_strict_n64_confirm_20260930"


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def gradient(rgb):
    gray = rgb.mean(axis=-1)
    dy = gray[:, 1:, :-1] - gray[:, :-1, :-1]
    dx = gray[:, :-1, 1:] - gray[:, :-1, :-1]
    return np.sqrt(dx * dx + dy * dy)


def descriptors(cubes):
    features = []
    edge_means = []
    for cube in cubes:
        rgb = cube[..., [85, 50, 18]]
        pooled = rgb.reshape(16, 8, 16, 8, 3).mean(axis=(1, 3)).reshape(-1)
        spectrum = cube.mean(axis=(0, 1))
        edge = float(gradient(rgb[None]).mean())
        features.append(np.concatenate((pooled, spectrum, [edge])))
        edge_means.append(edge)
    return np.asarray(features, dtype=np.float32), np.asarray(edge_means)


def reference_features(target, coords):
    source = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    scene = np.load(__import__("os").environ.get("CHIKUSEI_SCENE", source["source_scene"]), mmap_mode="r")
    low = target["spectral_low"].numpy()
    span = np.maximum((target["spectral_high"] - target["spectral_low"]).numpy(), 1e-6)
    train_features = []
    dev_features = []
    dev_spectrum = np.zeros(128, dtype=np.float64)
    dev_edges = []
    reference_first8 = []
    for name, points, container in (("train", coords["train_coordinates"], train_features),
                                     ("development", coords["development_coordinates"], dev_features)):
        for index, (r, c) in enumerate(points):
            if name == "development":
                assert 1664 <= c and c + 128 <= 1920
            else:
                assert c + 128 <= 1664
            raw = np.asarray(scene[r:r + 128, c:c + 128], dtype=np.float32)
            cube = np.clip((raw - low) / span, 0, 1)
            feature, edges = descriptors(cube[None])
            container.append(feature[0])
            if name == "development":
                dev_spectrum += cube.mean((0, 1))
                dev_edges.append(float(edges[0]))
                if index < 8:
                    reference_first8.append(cube[..., [85, 50, 18]])
    return (np.stack(train_features), np.stack(dev_features),
            dev_spectrum / len(dev_features), float(np.mean(dev_edges)), np.stack(reference_first8))


def decode_pair(latent, target):
    scale = target["latent_scale"].cuda()
    basis = target["tangent_basis"].cuda()
    endmembers = target["endmembers5"].cuda()
    flat = latent.permute(0, 2, 3, 1).reshape(-1, 4) * scale
    raw = 0.2 + flat @ basis.T
    coeff_b = project_box_sum1(raw, 0.1)
    coeff_s = project_box_sum1(raw, 0.0)
    spectrum_b = (coeff_b @ endmembers).reshape(len(latent), 128, 128, 128)
    spectrum_s = (coeff_s @ endmembers).reshape(len(latent), 128, 128, 128)
    physical = {
        "pixels": len(raw),
        "strict_coeff_below_minus_1e6": int((coeff_s < -1e-6).sum()),
        "strict_coeff_above_one_plus_1e6": int((coeff_s > 1 + 1e-6).sum()),
        "strict_sum1_abs_error": float((coeff_s.sum(1) - 1).abs().sum()),
        "strict_preclamp_spectrum_outside_tolerance": int(((spectrum_s < -1e-6) | (spectrum_s > 1 + 1e-6)).sum()),
        "strict_preclamp_spectrum_outside_exact": int(((spectrum_s < 0) | (spectrum_s > 1)).sum()),
        "strict_preclamp_spectrum_min": float(spectrum_s.min()),
        "strict_preclamp_spectrum_max": float(spectrum_s.max()),
        "spectrum_bands": spectrum_s.numel(),
    }
    return spectrum_b.clamp(0, 1).cpu().numpy(), spectrum_s.clamp(0, 1).cpu().numpy(), physical


def panel(index, bounded, strict, refs):
    canvas = Image.new("RGB", (8 * 128, 3 * 150), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (label, images) in enumerate((("dev examples", refs), ("bounded", bounded), ("strict", strict))):
        for col in range(8):
            rgb = (images[col] * 255).clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb), (col * 128, row * 150 + 20))
            draw.text((col * 128 + 2, row * 150 + 3), f"{label} {index * 8 + col + 1}", fill="black")
    canvas.save(OUT / f"all_samples_{index + 1}.png")


def score_features(train, dev, generated):
    pca = PCA(n_components=16, svd_solver="randomized", random_state=0).fit(train)
    scale = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))
    real = pca.transform(dev) / scale
    scores = {"train_count": len(train), "development_count": len(dev), "dimensions": 16}
    for name, feats in generated.items():
        x = pca.transform(feats) / scale
        scores[name] = {"KID": previous.kid(real, x), "Frechet": previous.frechet(real, x),
                        "PRDC": previous.prdc(real, x)}
    return scores


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(P.read_text(encoding="utf-8"))
    parent = json.loads((HERE / p["parent"]).read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_sampling" and not p["sealed_test_pixels_accessed"]
    assert p["n"] == 64 and p["batch_size"] == 16
    for key, hash_key in (("coarse_checkpoint", "coarse_checkpoint_sha256"),
                          ("codebook", "codebook_sha256"),
                          ("refiner_checkpoint", "refiner_checkpoint_sha256")):
        assert previous.sha(HERE / parent[key]) == p[hash_key], key
    target = torch.load(HERE / parent["target_file"], map_location="cpu", weights_only=True, mmap=True)
    coords = json.loads((HERE / parent["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert not coords["sealed_test_pixels_accessed"]
    OUT.mkdir()
    started = time.perf_counter()
    torch.set_num_threads(2)
    result = {"status": "running", "protocol_sha256": previous.sha(P), "sealed_test_pixels_accessed": False}
    try:
        train_features, dev_features, dev_spectrum, dev_edge, refs = reference_features(target, coords)
        write("status.json", {"stage": "training_only_feature_fit", "train_count": len(train_features),
                              "development_count": len(dev_features), "elapsed_seconds": time.perf_counter() - started})
        codebook = torch.load(HERE / parent["codebook"], map_location="cpu", weights_only=True)
        token_model = prior_lib.GlobalTokenPrior().cuda().eval()
        token_state = torch.load(HERE / parent["coarse_checkpoint"], map_location="cpu", weights_only=False)
        token_model.load_state_dict(token_state["model"])
        del token_state
        centers = codebook["centers"].float().cuda()
        token_batches = []
        with torch.no_grad():
            for batch_index in range(4):
                torch.manual_seed(p["fresh_token_seed_first_batch"] + batch_index)
                bank = torch.empty((16, 0), device="cuda", dtype=torch.long)
                bos = torch.full((16, 1), 64, device="cuda", dtype=torch.long)
                for _ in range(256):
                    logits = token_model(torch.cat([bos, bank], dim=1))[:, -1, :]
                    bank = torch.cat((bank, torch.multinomial(logits.softmax(-1), 1)), dim=1)
                token_batches.append(bank.reshape(16, 16, 16).cpu())
                write("status.json", {"stage": "new_coarse_prior", "batch": batch_index + 1,
                                      "elapsed_seconds": time.perf_counter() - started})
        tokens = torch.cat(token_batches)
        torch.save({"tokens": tokens}, OUT / "coarse_tokens.pt")
        token_array = tokens.reshape(64, 256).numpy()
        train_tokens = codebook["train_tokens"].long().reshape(805, 256).numpy()
        result["coarse_min_nearest_train_token_hamming"] = float(np.mean(token_array[:, None] != train_tokens[None], axis=2).min())
        result["coarse_active_code_count"] = int(len(np.unique(token_array)))
        del token_model
        torch.cuda.empty_cache()

        author = previous.handoff.old.F.module()
        net = author.UNet(**dict(previous.handoff.old.CONFIG4, image_size=128))
        model = author.GaussianDiffusion(net, image_size=128, channels=4, loss_type="l1", conditional=False).cuda()
        model.set_loss("cuda")
        model.set_new_noise_schedule(previous.handoff.old.SCHEDULE, "cuda")
        state = torch.load(HERE / parent["refiner_checkpoint"], map_location="cpu", weights_only=False)
        assert state["step"] == 12800
        model.load_state_dict(state["ema_model"])
        model.eval()
        del state
        alpha = float(model.sqrt_alphas_cumprod_prev[1000])
        features = {"bounded": [], "strict": []}
        spectra = {"bounded": np.zeros(128, dtype=np.float64), "strict": np.zeros(128, dtype=np.float64)}
        edges = {"bounded": [], "strict": []}
        latents = []
        rgb_delta_sum = 0.0
        edge_a = []
        edge_b = []
        physical_totals = {"pixels": 0, "strict_coeff_below_minus_1e6": 0,
            "strict_coeff_above_one_plus_1e6": 0, "strict_sum1_abs_error": 0.0,
            "strict_preclamp_spectrum_outside_tolerance": 0, "strict_preclamp_spectrum_outside_exact": 0,
            "spectrum_bands": 0, "strict_preclamp_spectrum_min": 1e9,
            "strict_preclamp_spectrum_max": -1e9}
        for batch_index in range(4):
            grid = tokens[batch_index * 16:(batch_index + 1) * 16].cuda()
            coarse = nnf.interpolate(centers[grid].permute(0, 3, 1, 2), size=(128, 128),
                                     mode="bilinear", align_corners=False)
            noise = torch.randn((16, 4, 128, 128), device="cuda",
                                generator=torch.Generator(device="cuda").manual_seed(p["fresh_highres_noise_seed_first_batch"] + batch_index))
            x = alpha * coarse + (1 - alpha * alpha) ** 0.5 * noise
            torch.manual_seed(p["fresh_reverse_noise_seed_first_batch"] + batch_index)
            with torch.no_grad():
                for t in range(999, -1, -1):
                    x = model.p_sample(x, t)
                    if t % 400 == 0:
                        if not torch.isfinite(x).all():
                            raise FloatingPointError(f"Nonfinite t{t}, batch{batch_index + 1}")
                        write("status.json", {"stage": "high_resolution", "batch": batch_index + 1,
                                              "t": t, "elapsed_seconds": time.perf_counter() - started})
                bounded, strict, physical = decode_pair(x, target)
                if not np.isfinite(bounded).all() or not np.isfinite(strict).all():
                    raise FloatingPointError(f"Nonfinite decoded cube, batch{batch_index + 1}")
            latents.append(x.cpu().half())
            for key, value in physical.items():
                if key == "strict_preclamp_spectrum_min":
                    physical_totals[key] = min(physical_totals[key], value)
                elif key == "strict_preclamp_spectrum_max":
                    physical_totals[key] = max(physical_totals[key], value)
                else:
                    physical_totals[key] += value
            bounded_rgb, strict_rgb = bounded[..., [85, 50, 18]], strict[..., [85, 50, 18]]
            rgb_delta_sum += float(np.abs(bounded_rgb - strict_rgb).sum())
            edge_a.append(gradient(bounded_rgb).flatten())
            edge_b.append(gradient(strict_rgb).flatten())
            for name, cubes in (("bounded", bounded), ("strict", strict)):
                f, e = descriptors(cubes)
                features[name].append(f)
                edges[name].extend(e.tolist())
                spectra[name] += cubes.mean((1, 2)).sum(0)
            panel(batch_index * 2, bounded_rgb[:8], strict_rgb[:8], refs)
            panel(batch_index * 2 + 1, bounded_rgb[8:], strict_rgb[8:], refs)
            write("status.json", {"stage": "decoded", "batches_done": batch_index + 1,
                                  "elapsed_seconds": time.perf_counter() - started})
        latent_samples = torch.cat(latents)
        torch.save({"two_stage": latent_samples}, OUT / "latent_samples.pt")
        result["feature_diagnostic"] = score_features(train_features, dev_features,
                                                        {name: np.concatenate(blocks) for name, blocks in features.items()})
        result["spectral_mean_L1_vs_dev"] = {name: float(np.abs(spectra[name] / p["n"] - dev_spectrum).mean())
                                             for name in spectra}
        result["edge_strength"] = {"development_mean": dev_edge,
                                   "bounded_mean": float(np.mean(edges["bounded"])),
                                   "strict_mean": float(np.mean(edges["strict"]))}
        result["paired_RGB_mean_absolute_change"] = rgb_delta_sum / (physical_totals["pixels"] * 3)
        result["paired_edge_magnitude_correlation"] = float(np.corrcoef(np.concatenate(edge_a), np.concatenate(edge_b))[0, 1])
        result["strict_physical"] = {
            "negative_coefficient_fraction_beyond_1e-6": physical_totals["strict_coeff_below_minus_1e6"] / (physical_totals["pixels"] * 5),
            "coefficient_above_one_fraction_beyond_1e-6": physical_totals["strict_coeff_above_one_plus_1e6"] / (physical_totals["pixels"] * 5),
            "mean_sum1_abs_error": physical_totals["strict_sum1_abs_error"] / physical_totals["pixels"],
            "preclamp_spectral_outside_fraction_beyond_1e-6": physical_totals["strict_preclamp_spectrum_outside_tolerance"] / physical_totals["spectrum_bands"],
            "preclamp_spectral_outside_fraction_exact": physical_totals["strict_preclamp_spectrum_outside_exact"] / physical_totals["spectrum_bands"],
            "preclamp_spectral_min": physical_totals["strict_preclamp_spectrum_min"],
            "preclamp_spectral_max": physical_totals["strict_preclamp_spectrum_max"]}
        training = target["train_z4"].float()
        distances, indices, transforms = nearest(training, latent_samples.float())
        result["nearest_train_latent_D4"] = {"min_MSE": float(min(distances)), "median_MSE": float(np.median(distances)),
                                               "min_nearest_train_index": int(indices[int(np.argmin(distances))]),
                                               "min_nearest_D4": transforms[int(np.argmin(distances))]}
        screen = p["numerical_screen"]
        bounded_score = result["feature_diagnostic"]["bounded"]
        strict_score = result["feature_diagnostic"]["strict"]
        phys = result["strict_physical"]
        result["checks"] = {
            "all_finite": True,
            "strict_nonnegative": phys["negative_coefficient_fraction_beyond_1e-6"] <= screen["strict_coefficient_below_minus_1e6_fraction_max"],
            "strict_bounded_above_one": phys["coefficient_above_one_fraction_beyond_1e-6"] <= screen["strict_coefficient_above_one_plus_1e6_fraction_max"],
            "sum_to_one": phys["mean_sum1_abs_error"] <= screen["strict_mean_sum1_abs_error_max"],
            "spectrum_range_numeric_tolerance": phys["preclamp_spectral_outside_fraction_beyond_1e-6"] <= screen["preclamp_spectrum_outside_minus_1e6_to_one_plus_1e6_fraction_max"],
            "spectral_nonregression": result["spectral_mean_L1_vs_dev"]["strict"] <= result["spectral_mean_L1_vs_dev"]["bounded"] + screen["strict_spectral_mean_L1_allowed_increase_over_bounded"],
            "RGB_small_change": result["paired_RGB_mean_absolute_change"] <= screen["strict_RGB_mean_abs_difference_max"],
            "edge_preservation": result["paired_edge_magnitude_correlation"] >= screen["strict_edge_magnitude_correlation_min"],
            "precision_nonregression": strict_score["PRDC"]["precision"] >= bounded_score["PRDC"]["precision"] - screen["strict_PRDC_precision_allowed_drop"],
            "coverage_nonregression": strict_score["PRDC"]["coverage"] >= bounded_score["PRDC"]["coverage"] - screen["strict_PRDC_coverage_allowed_drop"],
            "KID_nonregression": strict_score["KID"] <= bounded_score["KID"] * (1 + screen["strict_KID_allowed_relative_increase"]),
            "Frechet_nonregression": strict_score["Frechet"] <= bounded_score["Frechet"] * (1 + screen["strict_Frechet_allowed_relative_increase"]),
            "not_near_train_copy": result["nearest_train_latent_D4"]["min_MSE"] >= screen["copy_proxy_min_MSE"]}
        result["numeric_pass"] = all(result["checks"].values())
        result["status"] = "complete"
        result["elapsed_seconds"] = time.perf_counter() - started
        result["visual_review"] = "pending_all_64_images"
        result["interpretation_limit"] = p["interpretation_limit"]
        write("complete.json", result)
        print(json.dumps({"status": "complete", "numeric_pass": result["numeric_pass"],
                          "checks": result["checks"], "spectral_mean_L1_vs_dev": result["spectral_mean_L1_vs_dev"],
                          "edge_strength": result["edge_strength"], "feature_diagnostic": result["feature_diagnostic"],
                          "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    except Exception as exc:
        write("failure.json", {"type": type(exc).__name__, "message": str(exc),
                               "elapsed_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
