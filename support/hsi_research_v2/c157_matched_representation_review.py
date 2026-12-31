"""Same-seed n64 development review of C156 4D and 9D preflight models."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hsi_research_v2 import evaluator as EV
from c105_prdc_cluster_audit import prdc
from c154_four_to_nine_adapter_oracle import features
from c151_endmember_order_screen import project_simplex
from hsi_research_v2 import c156_matched_representation_train as TR


DIAG = ROOT / "diagnostics"
TRAIN = DIAG / "c156_matched_representation_train_20260924"
TARGET = DIAG / "c155_split_safe_latent_targets_20260924/targets.pt"
ADAPTER = DIAG / "c154_four_to_nine_adapter_oracle_20260924/weights.pt"
REAL = DIAG / "c142_spatial_benchmark_data_20260923/train_development_raw.pt"
ENCODER = DIAG / "c145_train_only_evaluator_20260923/hsi_encoder.pt"
REF_INDEX = DIAG / "c146_newsplit_baseline_review_20260923/reference_indices.npy"
OUT = DIAG / "c157_matched_representation_review_20260924"
N = 64
SEED = 15713
INFERENCE_STEPS = 200


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schedule_indices():
    t = np.unique(np.rint(np.linspace(0, 1999, INFERENCE_STEPS)).astype(int))
    assert len(t) == INFERENCE_STEPS and t[0] == 0 and t[-1] == 1999
    return t[::-1].tolist()


@torch.no_grad()
def ddim(model, initial):
    model.eval()
    times = schedule_indices()
    rows = []
    for start in range(0, len(initial), 4):
        x = initial[start:start+4].clone()
        for index, timestep in enumerate(times):
            alpha = model.alphas_cumprod[timestep]
            next_t = times[index+1] if index+1 < len(times) else -1
            next_alpha = model.alphas_cumprod[next_t] if next_t >= 0 else torch.ones_like(alpha)
            level = torch.full((len(x), 1), float(torch.sqrt(alpha)), device="cuda", dtype=x.dtype)
            eps = model.denoise_fn(x, level)
            x0 = ((x - torch.sqrt(1-alpha)*eps)/torch.sqrt(alpha)).clamp(-1, 1)
            x = torch.sqrt(next_alpha)*x0 + torch.sqrt(1-next_alpha)*eps
        assert torch.isfinite(x).all()
        rows.append(x.cpu())
    return torch.cat(rows)


def sample_arm(arm, channels, initial):
    ckpt = TRAIN / arm / "checkpoint_step4000.pt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    assert saved["step"] == 4000 and saved["protocol"]["channels"] == channels
    model, _ = TR.build(channels)
    model.load_state_dict(saved["ema_model"])
    output = ddim(model, initial[:, :channels])
    del saved, model
    torch.cuda.empty_cache()
    return output


@torch.no_grad()
def decode(z4, z9, target, w):
    device = torch.device("cuda")
    z4, z9 = z4.to(device), z9.to(device)
    t, scale4 = target["tangent_basis"].to(device), target["z4_scale"].to(device)
    e5, e9 = target["e5"].to(device), target["e9"].to(device)
    a5_raw = .2 + torch.einsum("kq,nqhw->nkhw", t, z4*scale4[None, :, None, None])
    n, _, h, width = a5_raw.shape
    flat5 = project_simplex(a5_raw.permute(0, 2, 3, 1).reshape(-1, 5))
    h5 = (flat5 @ e5).reshape(n, h, width, 102).permute(0, 3, 1, 2).clamp(0, 1)
    flat9_mapped = project_simplex(features(flat5, True) @ w.to(device))
    h4to9 = (flat9_mapped @ e9).reshape(n, h, width, 102).permute(0, 3, 1, 2).clamp(0, 1)
    a9_raw = (target["a9_mean"].to(device)[None, :, None, None] +
              z9*target["a9_scale"].to(device)[None, :, None, None])
    flat9 = project_simplex(a9_raw.permute(0, 2, 3, 1).reshape(-1, 9))
    h9 = (flat9 @ e9).reshape(n, h, width, 102).permute(0, 3, 1, 2).clamp(0, 1)
    return {"latent4_to_5E": h5.cpu(), "latent4_to_9E": h4to9.cpu(),
            "abundance9_to_9E": h9.cpu()}, {
                "latent4_a5_negative_before_projection": float((a5_raw < 0).float().mean()),
                "abundance9_a9_negative_before_projection": float((a9_raw < 0).float().mean()),
                "a5_projection_mean_change": float((flat5-a5_raw.permute(0, 2, 3, 1).reshape(-1, 5)).abs().mean()),
                "a9_projection_mean_change": float((flat9-a9_raw.permute(0, 2, 3, 1).reshape(-1, 9)).abs().mean()),
                "simplex5_max_error": float((flat5.sum(1)-1).abs().max()),
                "simplex9_max_error": float((flat9.sum(1)-1).abs().max())}


def panel(real, outputs):
    rows = [("real development; unpaired", real)] + list(outputs.items())
    canvas = Image.new("RGB", (8*132, len(rows)*154), "white")
    draw = ImageDraw.Draw(canvas)
    for ri, (name, cube) in enumerate(rows):
        draw.text((3, ri*154+2), name, fill="black")
        for ci, image in enumerate(cube[:8]):
            rgb = (image[[46, 27, 10]].permute(1, 2, 0).numpy().clip(0, 1)*255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb).resize((128, 128), Image.Resampling.NEAREST),
                         (ci*132, ri*154+20))
    canvas.save(OUT / "first8.png")


def other_metrics(fake, reference):
    x, r = fake.numpy(), reference.numpy()
    hf = lambda v: .5*(np.abs(np.diff(v, axis=-2)).mean()+np.abs(np.diff(v, axis=-1)).mean())
    return dict(hf_ratio=float(hf(x)/hf(r)),
                spectral_mean_l1=float(np.abs(x.mean((0,2,3))-r.mean((0,2,3))).mean()),
                outside_unit_fraction=float(((x<0)|(x>1)).mean()),
                finite=bool(np.isfinite(x).all()))


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    assert json.loads((TRAIN / "complete.json").read_text(encoding="utf-8"))["status"] == "complete"
    for arm in ("latent4", "abundance9"):
        assert json.loads((TRAIN / arm / "complete.json").read_text(encoding="utf-8"))["steps"] == 4000
    TR.setup()
    torch.manual_seed(SEED)
    initial = torch.randn((N, 9, 64, 64), device="cuda")
    protocol = dict(status="frozen_before_sampling", n=N, seed=SEED,
                    inference_steps=INFERENCE_STEPS, sampler="deterministic DDIM eta0",
                    same_first4_initial_noise=True,
                    arms=["latent4_to_5E", "latent4_to_9E", "abundance9_to_9E"],
                    real_reference="C141 development, reused C146 fixed n64 resamples",
                    encoder="C145 training-only", prdc_k=5,
                    caveat="4000-update development preflight; not converged or final C100 ranking",
                    train_protocol_sha256=sha(TRAIN / "protocol.json"),
                    target_sha256=sha(TARGET), adapter_sha256=sha(ADAPTER),
                    c141_test_access=False)
    OUT.mkdir(parents=True)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    started = time.perf_counter()
    z4 = sample_arm("latent4", 4, initial)
    (OUT / "status.json").write_text(json.dumps(dict(stage="sampled_4d", elapsed=time.perf_counter()-started)), encoding="utf-8")
    z9 = sample_arm("abundance9", 9, initial)
    target = torch.load(TARGET, map_location="cpu", weights_only=True, mmap=True)
    weights = torch.load(ADAPTER, map_location="cpu", weights_only=True)["quadratic_pixelwise"]
    outputs, physical = decode(z4, z9, target, weights)
    torch.save(dict(z4=z4, z9=z9, hsi=outputs, physical=physical), OUT / "samples.pt")
    source = torch.load(REAL, map_location="cpu", weights_only=True, mmap=True)
    real = source["validation"].float()
    reference_ids = np.load(REF_INDEX, allow_pickle=False)
    assert reference_ids.shape == (20, N)
    device = torch.device("cuda")
    state = torch.load(ENCODER, map_location="cpu", weights_only=False)
    encoder = EV.HSIEncoder().to(device).eval()
    encoder.load_state_dict(state["model"])
    real_features = EV.descriptors(encoder, real, device)
    scores = {}
    for name, cube in outputs.items():
        feats = EV.descriptors(encoder, cube, device)
        rows = []
        for ids in reference_ids:
            reference = real_features[ids]
            kid, _ = EV.kid(reference, feats, SEED, repeats=30, subset=N)
            row = dict(hsi_frechet=EV.fid(reference, feats), kid=kid)
            row.update({"prdc_"+key: value for key, value in prdc(reference, feats, 5).items()})
            rows.append(row)
        scores[name] = dict(resampled={key:dict(mean=float(np.mean([r[key] for r in rows])),
                                                   sd=float(np.std([r[key] for r in rows], ddof=1)))
                                      for key in rows[0]},
                            other=other_metrics(cube, real[reference_ids[0]]))
        (OUT / "status.json").write_text(json.dumps(dict(stage="scored", name=name,
                                                         elapsed=time.perf_counter()-started)), encoding="utf-8")
    panel(real[reference_ids[0]], outputs)
    result = dict(status="complete", sample_count=N,
                  seconds=time.perf_counter()-started,
                  physical=physical, scores=scores,
                  protocol_sha256=sha(OUT / "protocol.json"),
                  interpretation="Same training budget and 9E decoder for the 4D-to-9E versus 9D-to-9E arms; short training and n64 only")
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(status="complete", scores={name:val["resampled"] for name,val in scores.items()})), flush=True)


if __name__ == "__main__":
    main()
