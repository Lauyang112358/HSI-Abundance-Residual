"""Run each stage from the repository root. No downloads or hidden data paths."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import study


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=study.__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "generate", "evaluate", "all"])
    parser.add_argument("--run", type=Path, default=Path("runs/demo"))
    parser.add_argument("--input", type=Path, help="Local NPZ for prepare or all")
    parser.add_argument("--steps", type=int, default=study.STEPS)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error("steps must be positive and seed must be nonnegative")
    if args.input and args.stage not in ("prepare", "all"):
        parser.error("--input applies to prepare or all only")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    torch.set_num_threads(2)
    root = args.run
    root.mkdir(parents=True, exist_ok=True)
    data, ckpt, result, report = [root / name for name in
                                  ("data.npz", "model.pt", "generated.npz", "metrics.json")]
    for stage, target in zip(["prepare", "train", "generate", "evaluate"], [data, ckpt, result, report]):
        if args.stage not in ("all", stage):
            continue
        if target.exists():
            parser.error(f"{target} exists. Pick a fresh --run path.")
        torch.manual_seed(args.seed)
        if stage == "prepare":
            if args.input:
                with np.load(args.input, allow_pickle=False) as f:
                    arrays = {k: f[k] for k in f.files}
            else:
                arrays = study.fixture()
            study.validate(arrays)
            np.savez(data, **arrays)
            (root / "source.json").write_text(json.dumps(dict(
                synthetic=args.input is None, seed=args.seed, data_sha256=digest(data),
                shapes={k: list(v.shape) for k, v in arrays.items()}), indent=2))
        else:
            if not data.exists():
                parser.error("Run prepare first with the same --run path")
            with np.load(data, allow_pickle=False) as f:
                batch = {k: torch.from_numpy(f[k]).float().to(args.device) for k in f.files}
            if stage == "train":
                state = study.train(batch, args.steps)
                torch.save(dict(state=state, data_hash=digest(data), steps=args.steps, seed=args.seed), ckpt)
            elif stage == "generate":
                if not ckpt.exists():
                    parser.error("Run train first")
                model = torch.load(ckpt, map_location=args.device, weights_only=True)
                if model["data_hash"] != digest(data):
                    parser.error("Data and checkpoint belong to different runs")
                with torch.no_grad():
                    generated = study.generate(batch, model["state"])
                arrays = {k: v.cpu().numpy() for k, v in generated.items()}
                if not all(np.isfinite(x).all() for x in arrays.values()):
                    raise ValueError("Nonfinite output")
                np.savez(result, **arrays)
                (root / "sampling.json").write_text(json.dumps(dict(
                    seed=args.seed, model_sha256=digest(ckpt), result_sha256=digest(result)), indent=2))
            else:
                if not result.exists():
                    parser.error("Run generate first")
                meta = json.loads((root / "sampling.json").read_text())
                source = json.loads((root / "source.json").read_text())
                if meta["result_sha256"] != digest(result) or source["data_sha256"] != digest(data):
                    parser.error("Data or generated output changed")
                with np.load(result, allow_pickle=False) as f:
                    scores = study.evaluate(batch, {k: torch.from_numpy(f[k]).to(args.device) for k in f.files})
                values = dict(synthetic=source["synthetic"], **{k: float(v) for k, v in scores.items()})
                report.write_text(json.dumps(values, indent=2, allow_nan=False))
                print(report.read_text())
        print(stage, "->", target)


if __name__ == "__main__":
    main()
