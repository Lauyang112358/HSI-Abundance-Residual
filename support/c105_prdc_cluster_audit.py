"""C105: robust PRDC metrics and unsupervised scene-mode audit for C100."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import c87_hsi_feature_evaluator as EV


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics/c105_prdc_cluster_audit_20260922"


def d2(x, y):
    return np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T, 0)


def prdc(real, fake, k=5):
    rr = d2(real, real)
    ff = d2(fake, fake)
    rf = d2(real, fake)
    real_r = np.partition(rr, k, axis=1)[:, k]
    fake_r = np.partition(ff, k, axis=1)[:, k]
    return {
        "precision": float(np.mean(np.any(rf <= real_r[:, None], axis=0))),
        "recall": float(np.mean(np.any(rf <= fake_r[None, :], axis=1))),
        "density": float(np.mean(np.sum(rf <= real_r[:, None], axis=0)) / k),
        "coverage": float(np.mean(np.min(rf, axis=1) <= real_r)),
    }


def js_divergence(p, q):
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64)
    p /= p.sum(); q /= q.sum(); m = (p + q) / 2
    def kl(a, b):
        mask = a > 0
        return np.sum(a[mask] * np.log(a[mask] / b[mask]))
    return float((kl(p, m) + kl(q, m)) / 2)


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = torch.load(
        ROOT / "diagnostics/c102_c100_paper1024_final_20260922/samples.pt",
        map_location="cpu", weights_only=True, mmap=True,
    )
    ckpt = torch.load(
        ROOT / "diagnostics/c87_hsi_feature_evaluator_20260922/hsi_ssnet_seed13.pt",
        map_location="cpu", weights_only=False,
    )
    device = torch.device("cuda")
    encoder = EV.HSIEncoder(); encoder.load_state_dict(ckpt["model"]); encoder.to(device).eval()
    real = np.load(ROOT / "diagnostics/c87_hsi_feature_evaluator_20260922/features.npz")["real_train"].astype(np.float64)
    generated = {
        "c85": EV.descriptors(encoder, source["c85_hsi"].float(), device),
        "c100": EV.descriptors(encoder, source["c100_hsi"].float(), device),
    }
    np.savez_compressed(OUT / "features.npz", real=real.astype(np.float32),
                        c85=generated["c85"].astype(np.float32), c100=generated["c100"].astype(np.float32))

    rng = np.random.default_rng(20260922)
    repeated = {}
    for name, fake in generated.items():
        rows = []
        for _ in range(50):
            r = real[rng.choice(len(real), 256, False)]
            f = fake[rng.choice(len(fake), 256, False)]
            rows.append(prdc(r, f, 5))
        repeated[name] = {
            key: {"mean": float(np.mean([row[key] for row in rows])),
                  "std": float(np.std([row[key] for row in rows], ddof=1))}
            for key in rows[0]
        }

    mean = real.mean(0); scale = real.std(0); scale[scale < 1e-6] = 1
    real_z = (real - mean) / scale
    cluster_rows = []
    models = {}
    for k in (4, 6, 8):
        model = KMeans(n_clusters=k, random_state=13, n_init=20).fit(real_z)
        labels = model.labels_
        counts = np.bincount(labels, minlength=k)
        row = {"k": k, "silhouette": float(silhouette_score(real_z, labels)),
               "real_counts": counts.tolist(), "min_count": int(counts.min())}
        for name, fake in generated.items():
            assigned = model.predict((fake - mean) / scale)
            fake_counts = np.bincount(assigned, minlength=k)
            row[name] = {
                "counts": fake_counts.tolist(),
                "js_divergence": js_divergence(counts, fake_counts),
                "max_proportion_error": float(np.max(np.abs(counts / counts.sum() - fake_counts / fake_counts.sum()))),
            }
        cluster_rows.append(row); models[k] = model
    valid = [row for row in cluster_rows if row["min_count"] >= 100]
    selected = max(valid, key=lambda row: row["silhouette"])
    model = models[selected["k"]]
    np.save(OUT / "cluster_labels.npy", model.labels_.astype(np.int64))
    np.savez_compressed(OUT / "cluster_model.npz", centers=model.cluster_centers_.astype(np.float32),
                        feature_mean=mean.astype(np.float32), feature_scale=scale.astype(np.float32))
    result = {
        "execution_complete": True,
        "metric_protocol": "PRDC k=5, equal-size n=256, 50 repeats",
        "prdc": repeated,
        "cluster_rows": cluster_rows,
        "selected_k": selected["k"],
        "selection_rule": "highest silhouette with every real cluster containing at least 100 patches",
        "decision": "train_pseudolabel_conditional_diffusion",
    }
    (OUT / "complete.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
