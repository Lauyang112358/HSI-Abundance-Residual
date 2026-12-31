"""Same-data 36-patch physical projection review; sealed test untouched."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from chikusei_5e_representation_preflight import infer_simplex, metrics


HERE = Path(__file__).resolve().parent
P = HERE / "chikusei_4d_projection_protocol_20260930.json"
OUT = HERE / "chikusei_4d_projection_20260930"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(P.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_review"
    earlier = json.loads((HERE / p["target_result"]).read_text(encoding="utf-8"))
    assert earlier["status"] == "complete" and not earlier["sealed_test_pixels_accessed"]
    coords = json.loads((HERE / p["coordinate_manifest"]).read_text(encoding="utf-8"))
    assert len(coords["development_coordinates"]) == 36 and not coords["sealed_test_pixels_accessed"]
    target = torch.load(HERE / p["target_file"], map_location="cpu", weights_only=True)
    source = json.loads((HERE / "chikusei_5e_representation_protocol_20260930.json").read_text(encoding="utf-8"))
    scene = np.load(source["source_scene"], mmap_mode="r")
    low = target["spectral_low"].numpy()
    span = np.maximum((target["spectral_high"] - target["spectral_low"]).numpy(), 1e-6)
    e5 = target["endmembers5"].cuda()
    e9 = torch.from_numpy(np.load(HERE / "chikusei_5e_representation_20260930/endmembers_9.npy")).cuda()
    tangent = target["tangent_basis"].cuda()
    scale = target["latent_scale"].cuda()
    bank = target["development_z4"]
    OUT.mkdir()
    blocks = []
    pictures = []
    for index, (r, c) in enumerate(coords["development_coordinates"]):
        assert 1664 <= c and c + 128 <= 1920
        raw = np.asarray(scene[r:r + 128, c:c + 128, :], dtype=np.float32)
        real_np = np.clip((raw - low) / span, 0, 1)
        real = torch.from_numpy(real_np).cuda()
        z = bank[index].cuda().permute(1, 2, 0).reshape(-1, 4) * scale
        with torch.no_grad():
            a5 = 0.2 + z @ tangent.T
            pred = (a5 @ e5).reshape(128, 128, 128)
            clipped = pred.clamp(0, 1)
            a9 = infer_simplex(real.reshape(-1, 128), e9, source["simplex_fista_steps"])
            nine = (a9 @ e9).reshape(128, 128, 128)
            blocks.append({"index": index, "unprojected": metrics(real, pred),
                           "projected": metrics(real, clipped), "reference_9e": metrics(real, nine),
                           "projected_outside_fraction": float(((clipped < 0) | (clipped > 1)).float().mean()),
                           "coefficient_sum_max_error": float((a5.sum(1) - 1).abs().max())})
            if index < 9:
                pictures.append((real_np, pred.clamp(0, 1).cpu().numpy(), clipped.cpu().numpy(), nine.cpu().numpy()))
        if (index + 1) % 6 == 0:
            (OUT / "status.json").write_text(json.dumps({"done": index + 1, "total": 36}), encoding="utf-8")
    for start in range(0, 9, 3):
        canvas = Image.new("RGB", (384, 600), "white")
        draw = ImageDraw.Draw(canvas)
        for col, group in enumerate(pictures[start:start + 3]):
            for row, (label, image) in enumerate(zip(("real", "affine display", "projected", "9E oracle"), group)):
                rgb = (image[:, :, [85, 50, 18]] * 255).clip(0, 255).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb), (col * 128, row * 150 + 20))
                draw.text((col * 128 + 2, row * 150 + 3), label, fill="black")
        canvas.save(OUT / f"oracle_first9_{start:02d}.png")
    aggregate = {name: {metric: float(np.mean([b[name][metric] for b in blocks]))
                        for metric in ("rmse", "sam_deg", "hf_ratio")}
                 for name in ("unprojected", "projected", "reference_9e")}
    ratio9 = aggregate["projected"]["rmse"] / aggregate["reference_9e"]["rmse"]
    cost = aggregate["projected"]["rmse"] / aggregate["unprojected"]["rmse"]
    gate = p["gate"]
    checks = {"relative_to_9e": ratio9 <= gate["projected_5e_over_9e_dev_rmse_max"],
              "sam": aggregate["projected"]["sam_deg"] <= gate["projected_5e_sam_deg_max"],
              "hf": gate["projected_5e_hf_ratio_min"] <= aggregate["projected"]["hf_ratio"] <= gate["projected_5e_hf_ratio_max"],
              "physical": max(b["projected_outside_fraction"] for b in blocks) <= gate["projected_5e_outside_unit_fraction_max"],
              "rmse_cost": cost <= gate["projected_5e_worse_than_unprojected_rmse_max"],
              "finite": all(b["projected"]["finite"] for b in blocks)}
    result = {"status": "complete", "decision": "projected_4d_targets_ready" if all(checks.values()) else "stop_before_training",
              "checks": checks, "aggregate": aggregate, "projected_over_9e_rmse": ratio9,
              "projection_rmse_cost": cost, "blocks": blocks, "protocol_sha256": sha(P),
              "target_sha256": sha(HERE / p["target_file"]), "sealed_test_pixels_accessed": False,
              "interpretation": "Physical decoder oracle only, not unconditional generation"}
    (OUT / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "checks", "aggregate", "projected_over_9e_rmse", "projection_rmse_cost")}))


if __name__ == "__main__":
    main()
