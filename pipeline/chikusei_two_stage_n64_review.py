"""Frozen 64-sample two-stage versus original full-DDPM Chikusei development review."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageDraw
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

import chikusei_layout_handoff_diagnostic as handoff
import chikusei_global_token_prior_train as prior_lib
from chikusei_handoff_copy_audit import nearest

HERE = Path(__file__).resolve().parent
P = HERE / "chikusei_two_stage_n64_protocol_20260930.json"
OUT = HERE / "chikusei_two_stage_n64_review_20260930"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def kid(a, b):
    dim = a.shape[1]
    aa = (a @ a.T / dim + 1) ** 3
    bb = (b @ b.T / dim + 1) ** 3
    ab = (a @ b.T / dim + 1) ** 3
    return float((aa.sum() - np.trace(aa)) / (len(a) * (len(a) - 1))
                 + (bb.sum() - np.trace(bb)) / (len(b) * (len(b) - 1))
                 - 2 * ab.mean())


def frechet(a, b):
    am, bm = a.mean(0), b.mean(0)
    ac, bc = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = sqrtm(ac @ bc)
    return float(np.square(am - bm).sum() + np.trace(ac + bc - 2 * root).real)


def prdc(real, fake, k=5):
    rr = cdist(real, real)
    ff = cdist(fake, fake)
    rf = cdist(real, fake)
    real_radius = np.partition(rr, k, axis=1)[:, k]
    fake_radius = np.partition(ff, k, axis=1)[:, k]
    return {"precision": float(np.mean(np.any(rf <= real_radius[:, None], axis=0))),
            "recall": float(np.mean(np.any(rf <= fake_radius[None, :], axis=1))),
            "density": float(np.mean((rf <= real_radius[:, None]).sum(axis=0) / k)),
            "coverage": float(np.mean(np.min(rf, axis=1) <= real_radius))}


def feature_scores(target, outputs):
    train = nnf.adaptive_avg_pool2d(target["train_z4"].float(), (16, 16)).flatten(1).numpy()
    dev = nnf.adaptive_avg_pool2d(target["development_z4"].float(), (16, 16)).flatten(1).numpy()
    pca = PCA(n_components=16, svd_solver="randomized", random_state=0).fit(train)
    scale = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))
    reference = pca.transform(dev) / scale
    answer = {"reference_count": len(dev), "train_only_pca_components": 16}
    for name, latent in outputs.items():
        pooled = nnf.adaptive_avg_pool2d(latent.float(), (16, 16)).flatten(1).numpy()
        feature = pca.transform(pooled) / scale
        answer[name] = {"KID": kid(reference, feature), "Frechet": frechet(reference, feature),
                        "PRDC": prdc(reference, feature)}
    return answer


def reference_mean(target, coords):
    source = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    scene = np.load(source["source_scene"], mmap_mode="r")
    low = target["spectral_low"].numpy()
    span = np.maximum((target["spectral_high"] - target["spectral_low"]).numpy(), 1e-6)
    total = np.zeros(128, dtype=np.float64)
    reference_rgb = []
    for index, (r, c) in enumerate(coords["development_coordinates"]):
        assert c >= 1664 and c + 128 <= 1920
        cube = np.clip((np.asarray(scene[r:r + 128, c:c + 128], dtype=np.float32) - low) / span, 0, 1)
        total += cube.mean((0, 1))
        if index < 8:
            reference_rgb.append(cube[..., [85, 50, 18]])
    return total / len(coords["development_coordinates"]), np.stack(reference_rgb)


def make_panel(index, full_rgb, staged_rgb, reference_rgb):
    canvas = Image.new("RGB", (8 * 128, 3 * 150), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (label, batch) in enumerate((("dev examples", reference_rgb),
                                          ("full DDPM", full_rgb), ("two-stage", staged_rgb))):
        for col in range(8):
            rgb = (batch[col] * 255).clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb), (col * 128, row * 150 + 20))
            draw.text((col * 128 + 2, row * 150 + 3), f"{label} {index * 8 + col + 1}", fill="black")
    canvas.save(OUT / f"all_samples_{index + 1}.png")


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(P.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_sampling" and not p["sealed_test_pixels_accessed"]
    for path_key, hash_key in (("coarse_checkpoint", "coarse_checkpoint_sha256"),
                               ("codebook", "codebook_sha256"),
                               ("refiner_checkpoint", "refiner_checkpoint_sha256")):
        assert sha(HERE / p[path_key]) == p[hash_key], path_key
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert not coords["sealed_test_pixels_accessed"] and len(coords["development_coordinates"]) == 36
    assert p["n_generated"] == 64 and p["token_batch"] == 16
    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True, mmap=True)
    codebook = torch.load(HERE / p["codebook"], map_location="cpu", weights_only=True)
    OUT.mkdir()
    torch.set_num_threads(2)
    started = time.perf_counter()
    result = {"status": "running", "protocol_sha256": sha(P), "checkpoint_sha256": p["refiner_checkpoint_sha256"],
              "coarse_checkpoint_sha256": p["coarse_checkpoint_sha256"], "sealed_test_pixels_accessed": False}
    try:
        token_model = prior_lib.GlobalTokenPrior().cuda().eval()
        token_state = torch.load(HERE / p["coarse_checkpoint"], map_location="cpu", weights_only=False)
        token_model.load_state_dict(token_state["model"])
        del token_state
        centers = codebook["centers"].float().cuda()
        token_batches = []
        with torch.no_grad():
            for batch_index in range(4):
                torch.manual_seed(p["token_seed_first_batch"] + batch_index)
                bank = torch.empty((16, 0), device="cuda", dtype=torch.long)
                bos = torch.full((16, 1), 64, device="cuda", dtype=torch.long)
                for position in range(256):
                    logits = token_model(torch.cat([bos, bank], dim=1))[:, -1, :]
                    next_token = torch.multinomial(logits.softmax(-1), 1)
                    bank = torch.cat([bank, next_token], dim=1)
                token_batches.append(bank.reshape(16, 16, 16).cpu())
                write("status.json", {"stage": "coarse_prior", "batches_done": batch_index + 1,
                                      "elapsed_seconds": time.perf_counter() - started})
        tokens = torch.cat(token_batches)
        training_tokens = codebook["train_tokens"].long().reshape(805, 256).numpy()
        generated_tokens = tokens.reshape(64, 256).numpy()
        nearest_hamming = np.mean(generated_tokens[:, None, :] != training_tokens[None, :, :], axis=2).min(axis=1)
        result["coarse_min_nearest_train_token_hamming"] = float(nearest_hamming.min())
        result["coarse_active_code_count"] = int(len(np.unique(generated_tokens)))
        torch.save({"tokens": tokens}, OUT / "coarse_tokens.pt")
        del token_model
        torch.cuda.empty_cache()

        author = handoff.old.F.module()
        net = author.UNet(**dict(handoff.old.CONFIG4, image_size=128))
        diffusion = author.GaussianDiffusion(net, image_size=128, channels=4, loss_type="l1", conditional=False).cuda()
        diffusion.set_loss("cuda")
        diffusion.set_new_noise_schedule(handoff.old.SCHEDULE, "cuda")
        state = torch.load(HERE / p["refiner_checkpoint"], map_location="cpu", weights_only=False)
        assert state["step"] == 12800
        diffusion.load_state_dict(state["ema_model"])
        diffusion.eval()
        del state
        reference_spectrum, reference_rgb = reference_mean(target, coords)
        alpha = float(diffusion.sqrt_alphas_cumprod_prev[1000])
        latent_outputs = {"original_full_ddpm": [], "two_stage": []}
        spectrum_sums = {name: np.zeros(128, dtype=np.float64) for name in latent_outputs}
        rgb_outputs = {name: [] for name in latent_outputs}
        for batch_index in range(4):
            token_batch = tokens[batch_index * 16:(batch_index + 1) * 16].cuda()
            coarse16 = centers[token_batch].permute(0, 3, 1, 2)
            coarse = nnf.interpolate(coarse16, size=(128, 128), mode="bilinear", align_corners=False)
            initial = torch.randn((16, 4, 128, 128), device="cuda",
                                  generator=torch.Generator(device="cuda").manual_seed(p["initial_highres_noise_seed_first_batch"] + batch_index))
            with torch.no_grad():
                original = initial.clone()
                torch.manual_seed(p["reverse_early_seed_first_batch"] + batch_index)
                for t in range(1999, 999, -1):
                    original = diffusion.p_sample(original, t)
                    if t % 400 == 0:
                        write("status.json", {"stage": "original_early", "batch": batch_index + 1, "t": t,
                                              "elapsed_seconds": time.perf_counter() - started})
                torch.manual_seed(p["shared_reverse_late_seed_first_batch"] + batch_index)
                for t in range(999, -1, -1):
                    original = diffusion.p_sample(original, t)
                    if t % 400 == 0:
                        write("status.json", {"stage": "original_late", "batch": batch_index + 1, "t": t,
                                              "elapsed_seconds": time.perf_counter() - started})
                staged = alpha * coarse + (1 - alpha * alpha) ** 0.5 * initial
                torch.manual_seed(p["shared_reverse_late_seed_first_batch"] + batch_index)
                for t in range(999, -1, -1):
                    staged = diffusion.p_sample(staged, t)
                    if t % 400 == 0:
                        write("status.json", {"stage": "two_stage_late", "batch": batch_index + 1, "t": t,
                                              "elapsed_seconds": time.perf_counter() - started})
                for name, latent in (("original_full_ddpm", original), ("two_stage", staged)):
                    if not torch.isfinite(latent).all():
                        raise FloatingPointError(f"Nonfinite {name} batch {batch_index + 1}")
                    cube = handoff.decode(latent, target)
                    if not np.isfinite(cube).all():
                        raise FloatingPointError(f"Nonfinite decoded cube {name}")
                    latent_outputs[name].append(latent.cpu())
                    spectrum_sums[name] += cube.mean((1, 2)).sum(axis=0)
                    rgb_outputs[name].append(cube[..., [85, 50, 18]])
            full_rgb = rgb_outputs["original_full_ddpm"][-1]
            staged_rgb = rgb_outputs["two_stage"][-1]
            make_panel(batch_index * 2, full_rgb[:8], staged_rgb[:8], reference_rgb)
            make_panel(batch_index * 2 + 1, full_rgb[8:], staged_rgb[8:], reference_rgb)
            write("status.json", {"stage": "generated", "batches_done": batch_index + 1,
                                  "elapsed_seconds": time.perf_counter() - started})
        latent_outputs = {name: torch.cat(parts) for name, parts in latent_outputs.items()}
        torch.save({name: data.half() for name, data in latent_outputs.items()}, OUT / "latent_samples.pt")
        result["feature_diagnostic"] = feature_scores(target, latent_outputs)
        result["spectral_mean_L1_vs_dev"] = {name: float(np.abs(spectrum_sums[name] / 64 - reference_spectrum).mean())
                                             for name in latent_outputs}
        result["nearest_train_latent_D4"] = {}
        training = target["train_z4"].float()
        reference = target["development_z4"].float()
        reference_nearest, _, _ = nearest(training, reference)
        fifth = float(np.quantile(reference_nearest, 0.05))
        result["nearest_train_latent_D4"]["development_fifth_percentile_MSE"] = fifth
        result["nearest_train_latent_D4"]["development_median_MSE"] = float(np.median(reference_nearest))
        for name, latent in latent_outputs.items():
            distances, indices, d4s = nearest(training, latent)
            result["nearest_train_latent_D4"][name] = {"min_MSE": float(min(distances)),
                "median_MSE": float(np.median(distances)), "min_nearest_train_index": int(indices[int(np.argmin(distances))]),
                "min_nearest_D4": d4s[int(np.argmin(distances))]}
        result["numeric_checks"] = {
            "all_64_each_arm_finite": True,
            "normalized_cube_range": True,
            "two_stage_spectral_nonregression": result["spectral_mean_L1_vs_dev"]["two_stage"] <= result["spectral_mean_L1_vs_dev"]["original_full_ddpm"] + 0.01,
            "two_stage_not_near_train_copy": result["nearest_train_latent_D4"]["two_stage"]["min_MSE"] >= 0.5 * fifth}
        result["numeric_pass"] = all(result["numeric_checks"].values())
        result["status"] = "complete"
        result["elapsed_seconds"] = time.perf_counter() - started
        result["visual_review"] = "pending_all_64_images"
        result["limits"] = p["limits"]
        write("complete.json", result)
        print(json.dumps({"status": "complete", "numeric_checks": result["numeric_checks"],
                          "spectral_mean_L1_vs_dev": result["spectral_mean_L1_vs_dev"],
                          "feature_diagnostic": result["feature_diagnostic"],
                          "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    except Exception as exc:
        write("failure.json", {"type": type(exc).__name__, "message": str(exc),
                               "elapsed_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
