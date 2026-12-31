"""Frozen n16 matched full-DDPM budget screen for C163 4D continuation."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as TF
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsi_research_v2 import c156_matched_representation_train as TR
from hsi_research_v2 import c157_matched_representation_review as RV
from hsi_research_v2 import c159_denoising_generalization_probe as DP

D = ROOT / "diagnostics"
OUT = D / "c164_latent4_budget_review_20260924"
PROTOCOL = OUT / "protocol.json"
TRAIN = D / "c163_latent4_budget_continue_20260924"
OLD = D / "c160_matched_representation_continue_20260924/latent4/checkpoint_step16000.pt"
TARGET = D / "c155_split_safe_latent_targets_20260924/targets.pt"
ADAPTER = D / "c154_four_to_nine_adapter_oracle_20260924/weights.pt"
REAL = D / "c142_spatial_benchmark_data_20260923/train_development_raw.pt"
IDS = D / "c146_newsplit_baseline_review_20260923/reference_indices.npy"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

@torch.no_grad()
def sample(model, initial, seed):
    model.eval()
    chunks = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed + 100000)
        for start in range(0, len(initial), 4):
            x = initial[start:start+4].clone()
            for t in range(1999, -1, -1):
                x = model.p_sample(x, t)
            assert torch.isfinite(x).all()
            chunks.append(x.cpu())
    return torch.cat(chunks)

def pooled_gap(a, b):
    result = {}
    for k in (1, 4, 8, 16, 32):
        x = TF.avg_pool2d(a, k) if k != 1 else a
        y = TF.avg_pool2d(b, k) if k != 1 else b
        result[str(k)] = float(x.var((-2,-1), unbiased=False).mean() /
                               y.var((-2,-1), unbiased=False).mean())
    gap = float(np.mean([abs(np.log(max(v, 1e-9))) for v in result.values()]))
    return {"ratio": result, "log_gap": gap}

def image_stats(x, ref):
    a, b = x.numpy(), ref.numpy()
    hf = lambda q: .5 * (np.abs(np.diff(q, axis=-2)).mean() +
                         np.abs(np.diff(q, axis=-1)).mean())
    return {"hf_ratio": float(hf(a) / hf(b)),
            "spectral_mean_l1": float(np.abs(a.mean((0,2,3)) - b.mean((0,2,3))).mean()),
            "finite": bool(np.isfinite(a).all()),
            "outside_unit_fraction": float(((a < 0) | (a > 1)).mean())}

def panel(real, cubes, start, path):
    rows = [("real development, unpaired", real)] + list(cubes.items())
    canvas = Image.new("RGB", (8*132, len(rows)*154), "white")
    draw = ImageDraw.Draw(canvas)
    for ri, (name, bank) in enumerate(rows):
        draw.text((3, ri*154+2), name, fill="black")
        for ci, item in enumerate(bank[start:start+8]):
            rgb = (item[[46,27,10]].permute(1,2,0).numpy().clip(0,1)*255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb).resize((128,128), Image.Resampling.NEAREST),
                         (ci*132, ri*154+20))
    canvas.save(path)

def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["source_checkpoint_sha256"] == sha(OLD)
    assert protocol["target_sha256"] == sha(TARGET)
    assert protocol["adapter_sha256"] == sha(ADAPTER)
    assert protocol["c141_test_access"] is False
    assert not (OUT / "complete.json").exists()
    assert json.loads((TRAIN / "complete.json").read_text(encoding="utf-8"))["status"] == "complete"
    TR.setup()
    target = torch.load(TARGET, map_location="cpu", weights_only=True, mmap=True)
    adapter = torch.load(ADAPTER, map_location="cpu", weights_only=True)["quadratic_pixelwise"]
    bank = torch.load(REAL, map_location="cpu", weights_only=True, mmap=True)["validation"].float()
    ids = np.load(IDS, allow_pickle=False)[0, :16]
    real = bank[ids]
    real_z4 = target["development_z4"][ids].float()
    train_probe = target["train_z4"][12+25*torch.arange(46)].float()
    dev_probe = target["development_z4"][12+25*torch.arange(15)].float()
    torch.manual_seed(protocol["seed"])
    initial = torch.randn((16,4,64,64), device="cuda")
    model, _ = TR.build(4)
    rows, denoise, image_metrics, structure, physical, latents = {}, {}, {}, {}, {}, {}
    started = time.perf_counter()
    for step, ckpt in ((16000, OLD), (20000, TRAIN/"latent4/checkpoint_step20000.pt"),
                       (24000, TRAIN/"latent4/checkpoint_step24000.pt")):
        saved = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        assert saved["step"] == step and saved["protocol"]["channels"] == 4
        model.load_state_dict(saved["ema_model"])
        label = "step" + str(step)
        denoise[label] = {}
        for part, bank0 in (("train", train_probe), ("development", dev_probe)):
            trials = [DP.probe(model, bank0, seed) for seed in DP.SEEDS]
            denoise[label][part] = {str(t): {m: float(np.mean([q[str(t)][m] for q in trials]))
                                        for m in ("epsilon_mse","x0_mse")} for t in DP.TIMES}
        z = sample(model, initial, protocol["seed"])
        decoded, phys = RV.decode(z, torch.zeros((16,9,64,64)), target, adapter)
        x = decoded["latent4_to_9E"]
        rows[label], latents[label] = x, z
        physical[label] = {"negative_before_projection":
                           phys["latent4_a5_negative_before_projection"],
                           "simplex_max_error": phys["simplex5_max_error"]}
        image_metrics[label] = image_stats(x, real)
        structure[label] = pooled_gap(z, real_z4)
        (OUT/"status.json").write_text(json.dumps({"step":step,"elapsed":time.perf_counter()-started}),
                                       encoding="utf-8")
        del saved
    panel(real, rows, 0, OUT/"first8.png")
    panel(real, rows, 8, OUT/"second8.png")
    base, new = denoise["step16000"], denoise["step24000"]
    bs, ns = image_metrics["step16000"], image_metrics["step24000"]
    bg, ng = structure["step16000"]["log_gap"], structure["step24000"]["log_gap"]
    gate = {"development_t10_5pct_better":
            new["development"]["10"]["epsilon_mse"] <= .95*base["development"]["10"]["epsilon_mse"],
            "development_t100_no_3pct_regression":
            new["development"]["100"]["epsilon_mse"] <= 1.03*base["development"]["100"]["epsilon_mse"],
            "development_train_t100_ratio_below_1p1":
            new["development"]["100"]["epsilon_mse"] / new["train"]["100"]["epsilon_mse"] < 1.1,
            "spectral_mean_no_material_regression":
            ns["spectral_mean_l1"] <= bs["spectral_mean_l1"] + .01,
            "pooled_spatial_gap_5pct_better": ng <= .95*bg,
            "projection_negative_no_2pt_regression":
            physical["step24000"]["negative_before_projection"] <=
            physical["step16000"]["negative_before_projection"] + .02}
    result = {"status":"complete","seconds":time.perf_counter()-started,"n":16,
              "denoising":denoise,"visual_metrics":image_metrics,
              "latent_structure":structure,"physical":physical,
              "numerical_gate":gate,"numerical_gate_all":all(gate.values()),
              "visual_gate":"manual_review_required",
              "checkpoint_sha256":{str(k):sha(p) for k,p in
                  ((16000,OLD),(20000,TRAIN/"latent4/checkpoint_step20000.pt"),
                   (24000,TRAIN/"latent4/checkpoint_step24000.pt"))},
              "protocol_sha256":sha(PROTOCOL),"c141_test_access":False}
    torch.save({"hsi":rows,"latents":latents}, OUT/"samples.pt")
    (OUT/"complete.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"status":"complete","gate":gate,"metrics":image_metrics}),flush=True)

if __name__ == "__main__":
    main()

