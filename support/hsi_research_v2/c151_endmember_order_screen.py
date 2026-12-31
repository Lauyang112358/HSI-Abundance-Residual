"""Train-only endmember-order screen on the frozen C141 spatial split.

This is a decoder-capacity diagnostic, not a generative-model comparison.
Each development block contributes one non-overlapping 64x64 center patch.
The untouched C141 test bank is never opened.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "diagnostics/c141_spatial_benchmark_split_20260923"
DATA = ROOT / "diagnostics/c142_spatial_benchmark_data_20260923"
OUT = ROOT / "diagnostics/c151_endmember_order_screen_20260924"
RAW = ROOT / "data/hud_benchmarks/raw/PaviaC_data.mat"
ORDERS = [4, 5, 7, 9, 12, 16]
SEED = 14213
STEPS = 300


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project_simplex(v):
    sorted_v = torch.sort(v, dim=1, descending=True).values
    cumulative = torch.cumsum(sorted_v, dim=1) - 1
    j = torch.arange(1, v.shape[1] + 1, device=v.device, dtype=v.dtype)
    active = sorted_v - cumulative / j > 0
    rho = active.sum(dim=1).clamp(min=1) - 1
    theta = cumulative.gather(1, rho[:, None]) / (rho + 1).to(v.dtype)[:, None]
    return (v - theta).clamp(min=0)


def infer_simplex(x, e):
    """Solve min_{a>=0, sum(a)=1} ||x-aE||^2 using projected FISTA."""
    gram = e @ e.T
    target = x @ e.T
    lipschitz = torch.linalg.eigvalsh(gram)[-1].clamp(min=1e-6)
    a = torch.full((len(x), len(e)), 1 / len(e), device=x.device)
    y = a.clone()
    t = 1.0
    for _ in range(STEPS):
        next_a = project_simplex(y - (y @ gram - target) / lipschitz)
        next_t = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = next_a + ((t - 1) / next_t) * (next_a - a)
        a, t = next_a, next_t
    return a


def block_metrics(real, recon):
    # Inputs are [102, 64, 64], all bands in the same train-fit normalization.
    diff = real - recon
    rmse = float(torch.sqrt((diff * diff).mean()))
    a = real.reshape(102, -1).T
    b = recon.reshape(102, -1).T
    cosine = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-8)
    sam_deg = float(torch.rad2deg(torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))).mean())
    p = (a + 1e-6) / (a + 1e-6).sum(1, keepdim=True)
    q = (b + 1e-6) / (b + 1e-6).sum(1, keepdim=True)
    sid = float(((p - q) * (p / q).log()).sum(1).mean())
    real_hf = (real[:, 1:] - real[:, :-1]).abs().mean() + (real[:, :, 1:] - real[:, :, :-1]).abs().mean()
    recon_hf = (recon[:, 1:] - recon[:, :-1]).abs().mean() + (recon[:, :, 1:] - recon[:, :, :-1]).abs().mean()
    return dict(rmse=rmse, sam_deg=sam_deg, sid=sid,
                hf_ratio=float(recon_hf / real_hf.clamp(min=1e-8)))


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    protocol = json.loads((SPLIT / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    assert protocol["status"] == "prospective_split_frozen"
    assert manifest["fit_uses_development_or_test_pixels"] is False
    assert sha(SPLIT / "protocol.json") == manifest["split_protocol_sha256"]
    coords = np.load(SPLIT / "coordinates.npz", allow_pickle=False)
    fit_state = np.load(DATA / "train_fit.npz", allow_pickle=False)
    raw = sio.loadmat(RAW)["data"]
    assert raw.shape == (102, 1096, 715)
    tiles = coords["tiles"]
    train_tiles = coords["train_tiles"]
    dev_tiles = coords["development_tiles"]
    assert len(train_tiles) == 46 and len(dev_tiles) == 15
    assert not set(train_tiles.tolist()) & set(dev_tiles.tolist())
    margin, block = protocol["margin_per_tile"], protocol["block"]
    low, high = fit_state["low"], fit_state["high"]
    span = np.maximum(high - low, 1e-6)
    fit = np.concatenate([
        raw[:, y+margin:y+block-margin, x+margin:x+block-margin]
        .reshape(102, -1).T.astype(np.float32)
        for y, x in tiles[train_tiles]
    ])
    train_pixels = np.clip((fit[fit_state["nmf_fit_indices"]] - low) / span, 0, 1)
    del fit
    # One center patch per independent development tile, no overlapping copies.
    dev = np.stack([
        np.clip((raw[:, y+16:y+80, x+16:x+80].astype(np.float32) -
                 low[:, None, None]) / span[:, None, None], 0, 1)
        for y, x in tiles[dev_tiles]
    ])
    assert dev.shape == (15, 102, 64, 64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This full-patch screen requires CUDA")
    dev_t = torch.from_numpy(dev).to(device)
    OUT.mkdir(parents=True)
    frozen = dict(status="protocol_frozen_before_results", orders=ORDERS,
                  seed=SEED, nmf_fit_pixels=30000, nmf_max_iter=250,
                  optimization="simplex projected FISTA", optimization_steps=STEPS,
                  development_units="15 distinct spatial tiles; one center 64px patch each",
                  selection_rule="smallest K within one block-level standard error of the best mean RMSE; inspect SAM, SID, HF and rank stability before promotion",
                  split_sha256=sha(SPLIT / "protocol.json"),
                  train_fit_sha256=sha(DATA / "train_fit.npz"),
                  test_access=False)
    (OUT / "protocol.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    results = []
    for k in ORDERS:
        started = time.perf_counter()
        with threadpool_limits(limits=4):
            nmf = NMF(n_components=k, init="nndsvda", random_state=SEED,
                      max_iter=250, tol=1e-4)
            nmf.fit(train_pixels)
        e_np = nmf.components_.astype(np.float32)
        e_np /= np.maximum(e_np.max(axis=1, keepdims=True), 1e-8)
        e_np = np.clip(e_np, 0, 1)
        e = torch.from_numpy(e_np).to(device)
        by_block = []
        with torch.no_grad():
            for image in dev_t:
                x = image.reshape(102, -1).T
                a = infer_simplex(x, e)
                recon = (a @ e).T.reshape(102, 64, 64).clamp(0, 1)
                metrics = block_metrics(image, recon)
                metrics.update(simplex_max_error=float((a.sum(1) - 1).abs().max()),
                               abundance_max=float(a.max()), abundance_min=float(a.min()))
                by_block.append(metrics)
        keys = ("rmse", "sam_deg", "sid", "hf_ratio")
        means = {name: float(np.mean([v[name] for v in by_block])) for name in keys}
        ses = {name: float(np.std([v[name] for v in by_block], ddof=1) / np.sqrt(len(by_block)))
               for name in keys}
        record = dict(k=k, means=means, block_se=ses, blocks=by_block,
                      nmf_iterations=int(nmf.n_iter_),
                      runtime_sec=round(time.perf_counter() - started, 2),
                      e_sha256=hashlib.sha256(e_np.tobytes()).hexdigest())
        results.append(record)
        np.save(OUT / f"endmembers_k{k}.npy", e_np)
        (OUT / "status.json").write_text(json.dumps(dict(done=len(results), total=len(ORDERS),
                                                         latest=record), indent=2), encoding="utf-8")
        print(json.dumps(dict(k=k, means=means, seconds=record["runtime_sec"])), flush=True)
    best = min(results, key=lambda v: v["means"]["rmse"])
    tolerance = best["means"]["rmse"] + best["block_se"]["rmse"]
    eligible = [v["k"] for v in results if v["means"]["rmse"] <= tolerance]
    summary = dict(status="complete", selected_k_by_frozen_one_se_rule=min(eligible),
                   selection_provisional=True,
                   note="Decoder oracle only. Inspect spectral/detail metrics and repeat-fit stability before choosing a generative configuration.",
                   best_rmse_k=best["k"], rmse_one_se_limit=tolerance,
                   results=results, protocol_sha256=sha(OUT / "protocol.json"))
    (OUT / "complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(dict(status="complete", selected=summary["selected_k_by_frozen_one_se_rule"])), flush=True)


if __name__ == "__main__":
    main()
