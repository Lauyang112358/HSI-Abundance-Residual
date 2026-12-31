"""Train-only 5E versus 9E Chikusei oracle; never opens sealed test pixels."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "chikusei_5e_representation_protocol_20260930.json"
OUT = HERE / "chikusei_5e_representation_20260930"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def project_simplex(v):
    s = torch.sort(v, dim=1, descending=True).values
    cumulative = torch.cumsum(s, dim=1) - 1
    j = torch.arange(1, v.shape[1] + 1, device=v.device, dtype=v.dtype)
    rho = (s - cumulative / j > 0).sum(dim=1).clamp(min=1) - 1
    theta = cumulative.gather(1, rho[:, None]) / (rho + 1).to(v.dtype)[:, None]
    return (v - theta).clamp(min=0)


@torch.no_grad()
def infer_simplex(x, e, steps):
    gram = e @ e.T
    target = x @ e.T
    lipschitz = torch.linalg.eigvalsh(gram)[-1].clamp(min=1e-6)
    a = torch.full((len(x), len(e)), 1 / len(e), device=x.device)
    y = a.clone()
    t = 1.0
    for _ in range(steps):
        next_a = project_simplex(y - (y @ gram - target) / lipschitz)
        next_t = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = next_a + ((t - 1) / next_t) * (next_a - a)
        a, t = next_a, next_t
    return a


def metrics(x, reconstruction):
    delta = x - reconstruction
    rmse = float(torch.sqrt((delta * delta).mean()))
    cosine = (x * reconstruction).sum(-1) / (
        x.norm(dim=-1) * reconstruction.norm(dim=-1)).clamp(min=1e-8)
    sam = float(torch.rad2deg(torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))).mean())
    original_hf = (x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()
    reconstructed_hf = ((reconstruction[1:] - reconstruction[:-1]).abs().mean()
                        + (reconstruction[:, 1:] - reconstruction[:, :-1]).abs().mean())
    return {"rmse": rmse, "sam_deg": sam,
            "hf_ratio": float(reconstructed_hf / original_hf.clamp(min=1e-8)),
            "finite": bool(torch.isfinite(reconstruction).all())}


def save_panel(blocks, low, high):
    # Same train-side scaling and bands across rows; image is diagnostic, not a model sample.
    bands = [85, 50, 18]
    for start in range(0, len(blocks), 3):
        subset = blocks[start:start + 3]
        canvas = Image.new("RGB", (128 * len(subset), 150 * 3), "white")
        draw = ImageDraw.Draw(canvas)
        for column, block in enumerate(subset):
            for row, label in enumerate(("real", "5E oracle", "9E oracle")):
                rgb = (block[label][:, :, bands] * 255).clip(0, 255).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb), (column * 128, row * 150 + 20))
                draw.text((column * 128 + 2, row * 150 + 3), label, fill="black")
        canvas.save(OUT / f"oracle_dev_{start:02d}_{start + len(subset) - 1:02d}.png")


def main():
    if OUT.exists():
        raise FileExistsError(f"Existing result directory: {OUT}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert protocol["status"] == "frozen_before_fit"
    split_path = Path(protocol["source_split"])
    scene_path = Path(protocol["source_scene"])
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert split["source"]["sha256"] == protocol["source_zip_sha256"]
    assert not split["test_accessed"]
    cube = np.load(scene_path, mmap_mode="r")
    assert cube.shape == (2517, 2335, 128)
    train_boxes = [tuple(map(int, v)) for v in split["train"]]
    dev_boxes = [tuple(map(int, v)) for v in split["development"]]
    assert len(train_boxes) == 187 and len(dev_boxes) == 9
    assert all(c + 256 <= 1536 for _, c in train_boxes)
    assert all(1664 <= c and c + 256 <= 1920 for _, c in dev_boxes)
    assert all(0 <= r and r + 256 <= 2517 for r, _ in train_boxes + dev_boxes)
    rng = np.random.default_rng(protocol["seed"])
    train = []
    for r, c in train_boxes:
        rows = r + rng.integers(0, 256, protocol["train_pixels_per_parent_256_block"])
        cols = c + rng.integers(0, 256, protocol["train_pixels_per_parent_256_block"])
        train.append(np.asarray(cube[rows, cols, :], dtype=np.float32))
    train = np.concatenate(train)
    assert train.shape == (187 * 64, 128) and np.isfinite(train).all()
    low = np.quantile(train, 0.01, axis=0).astype(np.float32)
    high = np.quantile(train, 0.99, axis=0).astype(np.float32)
    span = np.maximum(high - low, 1e-6)
    train_normalized = np.clip((train - low) / span, 0, 1)
    OUT.mkdir(parents=True)
    (OUT / "source.json").write_text(json.dumps({
        "status": "fit_started", "protocol_sha256": sha(PROTOCOL_PATH),
        "split_sha256": sha(split_path), "train_pixels": len(train),
        "development_parent_blocks": len(dev_boxes), "sealed_test_pixels_accessed": False
    }, indent=2), encoding="utf-8")
    np.savez(OUT / "train_normalization.npz", low=low, high=high)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for this bounded preflight")
    xtrain = torch.from_numpy(train_normalized).to(device)
    model = {}
    for k in protocol["orders"]:
        start = time.perf_counter()
        with threadpool_limits(limits=4):
            nmf = NMF(n_components=k, init="nndsvda", random_state=protocol["seed"],
                      max_iter=protocol["nmf_max_iter"], tol=1e-4)
            nmf.fit(train_normalized)
        e = nmf.components_.astype(np.float32)
        e /= np.maximum(e.max(axis=1, keepdims=True), 1e-8)
        e = torch.from_numpy(np.clip(e, 0, 1)).to(device)
        reg = 1e-5 * torch.eye(k, device=device)
        with torch.no_grad():
            for _ in range(protocol["simplex_alternations"]):
                a = infer_simplex(xtrain, e, protocol["simplex_fista_steps"])
                e = torch.linalg.solve(a.T @ a + reg, a.T @ xtrain).clamp(0, 1)
            a = infer_simplex(xtrain, e, protocol["simplex_fista_steps"])
            fit_rmse = float(torch.sqrt(((xtrain - a @ e) ** 2).mean()))
        model[k] = e
        np.save(OUT / f"endmembers_{k}.npy", e.cpu().numpy())
        print(json.dumps({"fit_order": k, "train_rmse": fit_rmse,
                          "nmf_iterations": int(nmf.n_iter_),
                          "seconds": round(time.perf_counter() - start, 1)}), flush=True)
    blocks = []
    pictures = []
    for i, (r, c) in enumerate(dev_boxes):
        raw = np.asarray(cube[r + 64:r + 192, c + 64:c + 192, :], dtype=np.float32)
        original = np.clip((raw - low) / span, 0, 1)
        x = torch.from_numpy(original).to(device)
        flat = x.reshape(-1, 128)
        record = {"parent_block": i, "top_left": [r, c]}
        picture = {"real": original}
        with torch.no_grad():
            for k, label in ((5, "5E oracle"), (9, "9E oracle")):
                a = infer_simplex(flat, model[k], protocol["simplex_fista_steps"])
                recon = (a @ model[k]).reshape(128, 128, 128)
                record[str(k)] = metrics(x, recon)
                record[str(k)]["simplex_error_max"] = float((a.sum(1) - 1).abs().max())
                picture[label] = recon.cpu().numpy()
        blocks.append(record)
        pictures.append(picture)
        (OUT / "status.json").write_text(json.dumps({"done_blocks": len(blocks),
                                                      "total_blocks": len(dev_boxes)}, indent=2),
                                          encoding="utf-8")
    save_panel(pictures, low, high)
    aggregate = {}
    for k in (5, 9):
        aggregate[str(k)] = {name: float(np.mean([b[str(k)][name] for b in blocks]))
                             for name in ("rmse", "sam_deg", "hf_ratio")}
    ratio = aggregate["5"]["rmse"] / max(aggregate["9"]["rmse"], 1e-8)
    gate = protocol["gate"]
    checks = {
        "rmse_absolute": aggregate["5"]["rmse"] <= gate["mean_dev_rmse5_max"],
        "rmse_relative_to_9E": ratio <= gate["rmse5_over_rmse9_max"],
        "sam": aggregate["5"]["sam_deg"] <= gate["mean_dev_sam5_deg_max"],
        "high_frequency": gate["hf_ratio5_min"] <= aggregate["5"]["hf_ratio"] <= gate["hf_ratio5_max"],
        "finite": all(b["5"]["finite"] and b["9"]["finite"] for b in blocks),
        "simplex": all(b["5"]["simplex_error_max"] <= gate["simplex_error_max"] for b in blocks)
    }
    summary = {"status": "complete", "decision": "representation_pass" if all(checks.values()) else "stop_5E_branch",
               "checks": checks, "aggregate": aggregate, "rmse5_over_9": ratio,
               "blocks": blocks, "train_fit_pixels": len(train),
               "dev_parent_blocks": len(dev_boxes), "sealed_test_pixels_accessed": False,
               "protocol_sha256": sha(PROTOCOL_PATH), "source_split_sha256": sha(split_path),
               "interpretation": "Oracle representation only; not unconditional generation quality."}
    (OUT / "complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"decision": summary["decision"], "checks": checks,
                      "aggregate": aggregate, "rmse5_over_9": ratio}), flush=True)


if __name__ == "__main__":
    main()
