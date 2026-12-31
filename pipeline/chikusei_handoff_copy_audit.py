"""Read-only nearest-training-patch latent copy proxy for handoff confirmation."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf

HERE = Path(__file__).resolve().parent
OUT = HERE / "chikusei_generated_handoff_confirm_20260930" / "copy_audit.json"


def variants(x):
    for rotation in range(4):
        y = torch.rot90(x, rotation, (2, 3))
        yield f"rot{rotation}", y
        yield f"rot{rotation}_flip", torch.flip(y, (3,))


def nearest(train, query):
    result = torch.full((len(query),), float("inf"), device="cuda")
    best_index = torch.full((len(query),), -1, device="cuda", dtype=torch.long)
    best_variant = [None] * len(query)
    q = query.flatten(1).cuda()
    qnorm = q.square().sum(1)
    for label, transform in variants(train):
        for first in range(0, len(train), 80):
            block = transform[first:first + 80].flatten(1).cuda()
            d = (qnorm[:, None] + block.square().sum(1)[None, :] - 2 * (q @ block.T)) / q.shape[1]
            vals, inds = d.min(1)
            mask = vals < result
            for k in torch.nonzero(mask).flatten().tolist():
                best_variant[k] = label
            result = torch.where(mask, vals, result)
            best_index = torch.where(mask, first + inds, best_index)
    return result.cpu().tolist(), best_index.cpu().tolist(), best_variant


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    target = torch.load(HERE / "chikusei_4d_targets_batched_20260930" / "targets.pt", map_location="cpu", weights_only=True, mmap=True)
    confirmation = np.load(HERE / "chikusei_generated_handoff_confirm_20260930" / "samples.npz")
    train = target["train_z4"].float()
    generated = torch.from_numpy(confirmation["latent"]).float()
    reference = target["development_z4"].float()[:16]
    result = {"purpose": "Copy proxy, not proof of independence", "generated_count": len(generated), "train_count": len(train),
              "development_reference_count": len(reference), "sealed_test_pixels_accessed": False}
    for side in (16, 128):
        training = nnf.adaptive_avg_pool2d(train, (side, side))
        gen = nnf.adaptive_avg_pool2d(generated, (side, side))
        ref = nnf.adaptive_avg_pool2d(reference, (side, side))
        gdist, gidx, gvariant = nearest(training, gen)
        rdist, ridx, rvariant = nearest(training, ref)
        result[f"side{side}"] = {"generated_nearest_mse": gdist, "generated_nearest_train_index": gidx,
                                  "generated_nearest_d4": gvariant, "development_nearest_mse": rdist,
                                  "development_nearest_train_index": ridx, "development_nearest_d4": rvariant,
                                  "generated_median": float(np.median(gdist)), "development_median": float(np.median(rdist))}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: {"generated_median": value["generated_median"], "development_median": value["development_median"]}
                      for key, value in result.items() if key.startswith("side")}), flush=True)


if __name__ == "__main__":
    main()
