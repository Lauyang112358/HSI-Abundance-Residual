"""Fresh-seed paired unconditional screen of the frozen C199 guidance rule."""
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
import c183_scene_support_audit as C183
import c199_smooth_layout_guidance as GUIDE
from hsi_research_v2 import c164_latent4_budget_review as R
from hsi_research_v2 import c156_matched_representation_train as TR
from hsi_research_v2 import evaluator as EV

OUT = Path(__file__).resolve().parent / "c200_guidance32_confirmation_20260926"
D = ROOT / "diagnostics"
LOW_CKPT = D / "c181_train_only_coarse_diffusion_20260924/checkpoint_step8000.pt"
HIGH_CKPT = C174.CKPTS["simplex24k"]
ENCODER = D / "c145_train_only_evaluator_20260923/hsi_encoder.pt"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    if not path.exists():
        write(path, {"status": "frozen_before_sampling", "seed": 20013, "n": 32,
                     "question": "Does the C199 smooth layout rule improve unconditional images on new seeds?",
                     "arms": ["original_reverse", "smooth_guided_reverse"],
                     "fixed": "C181 EMA step8000, C163 EMA step24000, same new coarse noise, same high-res noise, t900, same reverse-step Gaussian noise and 5E decoder",
                     "single_change": "C199 smooth 8x8 layout residual on predicted x0 at every reverse step, weight 1.0",
                     "reference": "All 375 C141 development patches, 15 independent blocks; C145 train-only feature evaluator; C141 held-out test pixels sealed",
                     "screen": {"lowpass_mse_ratio_max": .30,
                                "spectral_l1_ratio_max": 1.10,
                                "hf_distance_to_one_additive_max": .03,
                                "kid_additive_max": .03,
                                "frechet_additive_max": 2.0,
                                "recall_ratio_min_descriptive": .90,
                                "scene_js_ratio_max_proxy": 1.10,
                                "projection_l1_absolute_max": .003,
                                "near_copy_fraction_max": 0.,
                                "physical_violations_max": 0.,
                                "visual": "review all 32 paired columns; require majority clearer coherent scene geometry and no obvious new artefacts"},
                     "decision": "Development screen only; numerical and full visual review both required before n64 or paper-scale confirmation",
                     "c141_test_pixels_accessed": False,
                     "input_sha256": {str(x): sha(x) for x in
                                      (LOW_CKPT, HIGH_CKPT, ENCODER, C174.SIMPLEX, C174.RAW)},
                     "guidance_script_sha256": sha(Path(GUIDE.__file__)),
                     "script_sha256": sha(Path(__file__))})
    p = json.loads(path.read_text(encoding="utf-8"))
    assert p["script_sha256"] == sha(Path(__file__)) and p["guidance_script_sha256"] == sha(Path(GUIDE.__file__))
    assert p["n"] == 32 and p["c141_test_pixels_accessed"] is False
    for source, digest in p["input_sha256"].items():
        assert sha(source) == digest, source
    assert not (OUT / "complete.json").exists()
    return p


def main():
    p = protocol()
    started = time.perf_counter()
    TR.setup()
    target = torch.load(C174.SIMPLEX, map_location="cpu", weights_only=True, mmap=True)
    raw = torch.load(C174.RAW, map_location="cpu", weights_only=True, mmap=True)
    real = raw["validation"].float()
    assert len(real) == 375
    support = raw["train"][12 + 25 * torch.arange(46)].float()
    low = GUIDE.build(C181.build, LOW_CKPT)
    initial_low = torch.randn((32, 4, 8, 8), device="cuda",
                              generator=torch.Generator(device="cuda").manual_seed(p["seed"]))
    coarse = C182.sample_coarse(low, initial_low, p["seed"]).float()
    del low
    write(OUT / "status.json", {"stage": "coarse_sampled", "seconds": time.perf_counter() - started})
    high = GUIDE.build(lambda: TR.build(4)[0], HIGH_CKPT)
    noise = torch.randn((32, 4, 64, 64), device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(p["seed"] + 1))
    alpha = high.alphas_cumprod[900]
    up = F.interpolate(coarse.cuda(), size=(64, 64), mode="bilinear", align_corners=False)
    xt = alpha.sqrt() * up + (1 - alpha).sqrt() * noise
    latent = {}
    for label, guided in [("original_reverse", False), ("smooth_guided_reverse", True)]:
        latent[label] = GUIDE.reverse(high, xt, coarse, p["seed"], 900, guided)
        write(OUT / "status.json", {"stage": label + "_sampled", "seconds": time.perf_counter() - started})
    del high
    cubes, physical = {}, {}
    for label, z in latent.items():
        cubes[label], physical[label] = C174.decode(z, target, "simplex24k")
    ids = torch.arange(32) % 15
    display_real = real[12 + 25 * ids]
    for first in (0, 8, 16, 24):
        R.panel(display_real, cubes, first, OUT / f"paired_{first // 8 + 1}.png")
    encoder_state = torch.load(ENCODER, map_location="cpu", weights_only=False)
    enc = EV.HSIEncoder().cuda().eval()
    enc.load_state_dict(encoder_state["model"])
    real_feat = EV.descriptors(enc, real, torch.device("cuda"))
    real_centers = real[12 + 25 * torch.arange(15)]
    real_scene = C183.summarize(C183.classify(enc, real_centers))["soft_class_share"]
    metrics = {}
    for label, z in latent.items():
        cube = cubes[label]
        feat = EV.descriptors(enc, cube, torch.device("cuda"))
        kid, kid_sd = EV.kid(real_feat, feat, p["seed"], repeats=100, subset=32)
        scene = C183.summarize(C183.classify(enc, cube))["soft_class_share"]
        metrics[label] = {"lowpass8_mse_to_generated_coarse": float((F.avg_pool2d(z, 8) - coarse).square().mean()),
                          "image": R.image_stats(cube, real), "physical": physical[label],
                          "distribution": {"kid": kid, "kid_resample_sd": kid_sd,
                                           "hsi_frechet": EV.fid(real_feat, feat),
                                           **C174.prdc(real_feat, feat, 3)},
                          "scene_js_to_15_dev_centers_proxy": C183.js(scene, real_scene),
                          "d4_train_center_copy": C174.d4_proxy(cube, support)}
    a, b, g = metrics["original_reverse"], metrics["smooth_guided_reverse"], p["screen"]
    checks = {"layout_retained": b["lowpass8_mse_to_generated_coarse"] <= g["lowpass_mse_ratio_max"] * a["lowpass8_mse_to_generated_coarse"],
              "spectral_no_material_regression": b["image"]["spectral_mean_l1"] <= g["spectral_l1_ratio_max"] * a["image"]["spectral_mean_l1"],
              "hf_no_material_regression": abs(b["image"]["hf_ratio"] - 1) <= abs(a["image"]["hf_ratio"] - 1) + g["hf_distance_to_one_additive_max"],
              "kid_no_material_regression": b["distribution"]["kid"] <= a["distribution"]["kid"] + g["kid_additive_max"],
              "frechet_no_material_regression": b["distribution"]["hsi_frechet"] <= a["distribution"]["hsi_frechet"] + g["frechet_additive_max"],
              "recall_no_material_regression_descriptive": b["distribution"]["recall"] >= g["recall_ratio_min_descriptive"] * a["distribution"]["recall"],
              "scene_proxy_no_material_regression": b["scene_js_to_15_dev_centers_proxy"] <= g["scene_js_ratio_max_proxy"] * a["scene_js_to_15_dev_centers_proxy"],
              "projection_bounded": b["physical"]["coefficient_projection_l1"] <= g["projection_l1_absolute_max"],
              "no_near_copy": b["d4_train_center_copy"]["near_copy_fraction_mse_le_1e4"] <= g["near_copy_fraction_max"],
              "physical_valid": b["physical"]["negative_coeff_projected"] <= g["physical_violations_max"] and b["physical"]["coefficient_sum_max_error"] < 1e-5}
    torch.save({"latent": latent, "coarse": coarse}, OUT / "latents.pt")
    result = {"status": "complete", "n": 32, "seconds": time.perf_counter() - started,
              "metrics": metrics, "numerical_screen": checks,
              "numerical_screen_pass": all(checks.values()),
              "visual_screen": "manual review all 32 columns required",
              "protocol_sha256": sha(OUT / "protocol.json"),
              "c141_test_pixels_accessed": False,
              "limitation": "32 fresh generated patches and 15 independent development reference blocks; metrics are development diagnostics, not paper-scale claims."}
    write(OUT / "complete.json", result)
    print(json.dumps({"status": "complete", "seconds": result["seconds"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
