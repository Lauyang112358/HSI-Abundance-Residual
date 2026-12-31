"""Train-only 5E/4DoF to 9E adapter oracle on frozen spatial split.

This isolates representation/adapter information loss before new generator
training. All fitting uses unique training-region pixels; evaluation uses one
center patch from each of 15 independent development blocks.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from PIL import Image, ImageDraw

from c151_endmember_order_screen import block_metrics, infer_simplex, project_simplex


ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "diagnostics/c141_spatial_benchmark_split_20260923"
DATA = ROOT / "diagnostics/c142_spatial_benchmark_data_20260923"
C152 = ROOT / "diagnostics/c152_endmember_stability_screen_20260924"
C153 = ROOT / "diagnostics/c153_four_dim_oracle_preflight_20260924"
OUT = ROOT / "diagnostics/c154_four_to_nine_adapter_oracle_20260924"
RAW = ROOT / "data/hud_benchmarks/raw/PaviaC_data.mat"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def features(a, quadratic):
    # A5 lies on a 4-dimensional simplex, so omit its redundant fifth value.
    z = a[:, :4]
    columns = [torch.ones((len(z), 1), device=z.device), z]
    if quadratic:
        columns.extend([z.square(), torch.stack([z[:, i] * z[:, j]
                                                  for i in range(4) for j in range(i+1, 4)], dim=1)])
    return torch.cat(columns, dim=1)


def fit_adapter(x, y, quadratic):
    phi = features(x, quadratic)
    regularizer = torch.eye(phi.shape[1], device=phi.device) * 1e-5
    regularizer[0, 0] = 0
    return torch.linalg.solve(phi.T @ phi + regularizer, phi.T @ y)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    split = json.loads((SPLIT / "protocol.json").read_text(encoding="utf-8"))
    assert json.loads((C153 / "complete.json").read_text(encoding="utf-8"))["status"] == "complete"
    coords = np.load(SPLIT / "coordinates.npz", allow_pickle=False)
    state = np.load(DATA / "train_fit.npz", allow_pickle=False)
    raw = sio.loadmat(RAW)["data"]
    tiles = coords["tiles"]
    train_tiles, dev_tiles = coords["train_tiles"], coords["development_tiles"]
    assert len(train_tiles) == 46 and len(dev_tiles) == 15
    assert set(train_tiles.tolist()).isdisjoint(dev_tiles.tolist())
    m, block = split["margin_per_tile"], split["block"]
    low, high = state["low"], state["high"]
    span = np.maximum(high - low, 1e-6)
    fit = np.concatenate([
        raw[:, y+m:y+block-m, x+m:x+block-m].reshape(102, -1).T.astype(np.float32)
        for y, x in tiles[train_tiles]
    ])
    train = np.clip((fit[state["nmf_fit_indices"]] - low) / span, 0, 1)
    dev = np.stack([
        np.clip((raw[:, y+16:y+80, x+16:x+80].astype(np.float32) -
                 low[:, None, None]) / span[:, None, None], 0, 1)
        for y, x in tiles[dev_tiles]
    ])
    del fit
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required")
    e5 = torch.from_numpy(np.load(C153 / "endmembers_k5.npy")).to(device)
    e9 = torch.from_numpy(np.load(C152 / "endmembers_k9_seed15213.npy")).to(device)
    xtrain = torch.from_numpy(train).to(device)
    dev_t = torch.from_numpy(dev).to(device)
    protocol = dict(status="frozen_before_results", train_pixels=30000,
                    input="train-only simplex 5E abundance; first four coordinates represent all 4DoF",
                    output="train-only simplex 9E abundance",
                    adapters=["linear_pixelwise", "quadratic_pixelwise"], ridge=1e-5,
                    evaluation="15 development spatial blocks, one non-overlapping center patch per block",
                    caveat="No spatial adapter or diffusion; cannot certify C100 full capacity",
                    split_sha256=sha(SPLIT / "protocol.json"),
                    five_E_sha256=sha(C153 / "endmembers_k5.npy"),
                    nine_E_sha256=sha(C152 / "endmembers_k9_seed15213.npy"),
                    test_access=False)
    OUT.mkdir(parents=True)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with torch.no_grad():
        a5train = infer_simplex(xtrain, e5)
        a9train = infer_simplex(xtrain, e9)
        weights = {name: fit_adapter(a5train, a9train, quadratic=(name == "quadratic_pixelwise"))
                   for name in protocol["adapters"]}
        torch.save({name: tensor.cpu() for name, tensor in weights.items()}, OUT / "weights.pt")
        rows = ["real", "five_E", "nine_E", "four_to_nine_linear", "four_to_nine_quadratic"]
        results = {name: [] for name in rows[1:]}
        visuals = []
        for image in dev_t:
            x = image.reshape(102, -1).T
            a5 = infer_simplex(x, e5)
            a9 = infer_simplex(x, e9)
            outputs = {
                "five_E": (a5 @ e5).T.reshape(102, 64, 64).clamp(0, 1),
                "nine_E": (a9 @ e9).T.reshape(102, 64, 64).clamp(0, 1),
            }
            for name, w in weights.items():
                predicted = project_simplex(features(a5, name == "quadratic_pixelwise") @ w)
                outputs["four_to_nine_" + name.split("_")[0]] = (
                    predicted @ e9).T.reshape(102, 64, 64).clamp(0, 1)
            for name in results:
                results[name].append(block_metrics(image, outputs[name]))
            visuals.append([image.cpu()] + [outputs[name].cpu() for name in rows[1:]])
    aggregate = {name: {metric: float(np.mean([b[metric] for b in blocks]))
                        for metric in ("rmse", "sam_deg", "sid", "hf_ratio")}
                 for name, blocks in results.items()}
    for start in range(0, 15, 5):
        canvas = Image.new("RGB", (5 * 128, 5 * 150), "white")
        draw = ImageDraw.Draw(canvas)
        for j in range(5):
            for row, cube in enumerate(visuals[start+j]):
                rgb = (cube[[46, 27, 10]].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb).resize((128, 128), Image.Resampling.NEAREST),
                             (j * 128, row * 150 + 20))
                draw.text((j * 128 + 2, row * 150 + 3), rows[row], fill="black")
        canvas.save(OUT / f"adapter_blocks_{start:02d}_{start+4:02d}.png")
    summary = dict(status="complete", aggregate=aggregate, blocks=results,
                   note="5E 4DoF adapters are deterministic oracle diagnostics, not generated images",
                   protocol_sha256=sha(OUT / "protocol.json"))
    (OUT / "complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(dict(status="complete", aggregate=aggregate)), flush=True)


if __name__ == "__main__":
    main()
