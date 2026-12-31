"""Mechanism probe: smooth coarse-layout guidance inside the reverse process."""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(r"assets/experiments\hsi_generation_experiments_20260603")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hsi_research_v2"))
import c174_affine_direct5e_review as C174
import c181_train_only_coarse_diffusion as C181
import c182_learned_layout_fresh16 as C182
from hsi_research_v2 import c164_latent4_budget_review as R
from hsi_research_v2 import c156_matched_representation_train as TR

OUT = Path(__file__).resolve().parent / "c199_smooth_layout_guidance_20260926"
LOW_CKPT = ROOT / "diagnostics/c181_train_only_coarse_diffusion_20260924/checkpoint_step8000.pt"
HIGH_CKPT = C174.CKPTS["simplex24k"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    if not path.exists():
        write(path, {"status": "frozen_before_sampling", "seed": 19913, "n": 8,
                     "question": "Can smooth low-frequency guidance during t900->0 preserve the coarse layout without hard post-hoc block artefacts?",
                     "arms": ["learned_coarse", "real_development_coarse_oracle"],
                     "contrast": ["original_author_reverse", "guided_reverse"],
                     "guidance_weight": 1.0,
                     "guidance_rule": "At every reverse step, predict clipped x0, add weight*(bilinear_upsampled coarse - bilinear_upsampled avg_pool8(x0)), clip to [-1,1], then use the original posterior mean/variance and matched Gaussian noise.",
                     "start_t": 900,
                     "shared_randomness": "identical coarse and high-res initial tensors and reset reverse RNG per contrast",
                     "screen": {"oracle_paired_rmse_ratio_max": .90,
                                "hf_distance_to_one_additive_max": .10,
                                "projection_l1_ratio_max": 3.0,
                                "physical_violations_max": 0.0,
                                "visual": "majority coherent oracle layout, no visible block artefacts, learned images no major degradation"},
                     "interpretation": "Small development mechanism probe; oracle input is not unconditional generation; no model training or tuning.",
                     "c141_test_pixels_accessed": False,
                     "input_sha256": {str(q): sha(q) for q in [LOW_CKPT, HIGH_CKPT, C174.SIMPLEX, C174.RAW]},
                     "script_sha256": sha(Path(__file__))})
    p = json.loads(path.read_text(encoding="utf-8"))
    assert p["script_sha256"] == sha(Path(__file__)) and p["n"] == 8
    assert p["start_t"] == 900 and p["guidance_weight"] == 1.0
    assert p["c141_test_pixels_accessed"] is False
    for name, digest in p["input_sha256"].items():
        assert sha(name) == digest, name
    assert not (OUT / "complete.json").exists()
    return p


def build(builder, path):
    model = builder()
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state["ema_model"])
    model.eval()
    return model


@torch.no_grad()
def reverse(model, xt, coarse, seed, t0, guided):
    output = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed + 100000)
        for first in range(0, len(xt), 4):
            x = xt[first:first + 4].clone()
            target_up = F.interpolate(coarse[first:first + 4].cuda(), size=(64, 64),
                                      mode="bilinear", align_corners=False)
            for t in range(t0, -1, -1):
                if guided:
                    level = torch.full((len(x), 1),
                                       float(model.sqrt_alphas_cumprod_prev[t + 1]),
                                       device=x.device)
                    eps = model.denoise_fn(x, level)
                    x0 = model.predict_start_from_noise(x, t, eps).clamp(-1, 1)
                    low = F.interpolate(F.avg_pool2d(x0, 8), size=(64, 64),
                                        mode="bilinear", align_corners=False)
                    x0 = (x0 + (target_up - low)).clamp(-1, 1)
                    mean, logvar = model.q_posterior(x0, x, t)
                    noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
                    x = mean + noise * (0.5 * logvar).exp()
                else:
                    x = model.p_sample(x, t)
                assert torch.isfinite(x).all()
            output.append(x.cpu())
    return torch.cat(output)


def score(z, coarse, cube, real, phys, oracle5=None):
    result = {"lowpass8_mse_to_input": float((F.avg_pool2d(z, 8) - coarse).square().mean()),
              "image": R.image_stats(cube, real), "physical": phys}
    if oracle5 is not None:
        result["paired_rmse_to_real"] = float((cube - real).square().mean().sqrt())
        result["paired_rmse_to_oracle5"] = float((cube - oracle5).square().mean().sqrt())
    return result


def main():
    p = protocol()
    started = time.perf_counter()
    TR.setup()
    target = torch.load(C174.SIMPLEX, map_location="cpu", weights_only=True, mmap=True)
    raw = torch.load(C174.RAW, map_location="cpu", weights_only=True, mmap=True)
    idx = 12 + 25 * torch.arange(8)
    real = raw["validation"][idx].float()
    true_z = target["development_z4"][idx].float()
    true_coarse = F.avg_pool2d(true_z, 8)
    oracle5, _ = C174.decode(true_z, target, "simplex24k")
    low = build(C181.build, LOW_CKPT)
    initial_low = torch.randn((8, 4, 8, 8), device="cuda",
                              generator=torch.Generator(device="cuda").manual_seed(p["seed"]))
    learned_coarse = C182.sample_coarse(low, initial_low, p["seed"]).float()
    del low
    high = build(lambda: TR.build(4)[0], HIGH_CKPT)
    noise = torch.randn((8, 4, 64, 64), device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(p["seed"] + 1))
    alpha = high.alphas_cumprod[p["start_t"]]
    metrics, rows, latents = {}, {}, {}
    for name, coarse in {"learned": learned_coarse, "oracle": true_coarse}.items():
        up = F.interpolate(coarse.cuda(), size=(64, 64), mode="bilinear", align_corners=False)
        xt = alpha.sqrt() * up + (1 - alpha).sqrt() * noise
        metrics[name], latents[name] = {}, {}
        cubes = {}
        for key, guided in [("baseline", False), ("guided", True)]:
            z = reverse(high, xt, coarse, p["seed"], p["start_t"], guided)
            cube, phys = C174.decode(z, target, "simplex24k")
            cubes[key], latents[name][key] = cube, z
            metrics[name][key] = score(z, coarse, cube, real, phys,
                                       oracle5 if name == "oracle" else None)
            write(OUT / "status.json", {"stage": name + "_" + key,
                                        "seconds": time.perf_counter() - started})
        coarse_cube, _ = C174.decode(F.interpolate(coarse, size=(64, 64), mode="bilinear", align_corners=False), target, "simplex24k")
        rows[name] = ({"oracle x0 5E": oracle5} if name == "oracle" else {}) | {
            "input coarse": coarse_cube, "baseline final": cubes["baseline"],
            "smooth-guided final": cubes["guided"]}
    del high
    R.panel(real, rows["learned"], 0, OUT / "learned_guided8.png")
    R.panel(real, rows["oracle"], 0, OUT / "oracle_guided8.png")
    a, b, g = metrics["oracle"]["baseline"], metrics["oracle"]["guided"], p["screen"]
    checks = {"oracle_rmse_improves_10pct": b["paired_rmse_to_real"] <= g["oracle_paired_rmse_ratio_max"] * a["paired_rmse_to_real"],
              "oracle_hf_no_large_regression": abs(b["image"]["hf_ratio"] - 1) <= abs(a["image"]["hf_ratio"] - 1) + g["hf_distance_to_one_additive_max"],
              "projection_not_tripled": b["physical"]["coefficient_projection_l1"] <= g["projection_l1_ratio_max"] * a["physical"]["coefficient_projection_l1"],
              "physical_valid": b["physical"]["negative_coeff_projected"] <= g["physical_violations_max"] and metrics["learned"]["guided"]["physical"]["negative_coeff_projected"] <= g["physical_violations_max"]}
    torch.save(latents, OUT / "latents.pt")
    result = {"status": "complete", "n": 8, "seconds": time.perf_counter() - started,
              "metrics": metrics, "numerical_screen": checks,
              "numerical_screen_pass": all(checks.values()),
              "visual_screen": "manual review required",
              "protocol_sha256": sha(OUT / "protocol.json"),
              "c141_test_pixels_accessed": False,
              "limitation": "n8 development mechanism probe; real-layout oracle is not unconditional performance."}
    write(OUT / "complete.json", result)
    print(json.dumps({"status": "complete", "seconds": result["seconds"], "checks": checks,
                      "oracle_rmse": [a["paired_rmse_to_real"], b["paired_rmse_to_real"]]}), flush=True)


if __name__ == "__main__":
    main()
