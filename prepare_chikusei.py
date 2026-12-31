"""Pack a local Chikusei image. This script does not download data."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(2)
root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", type=Path, required=True)
parser.add_argument("--out", type=Path, default=Path("runs/input.npz"))
from kernels import project_box_sum1
parser.add_argument("--count", type=int, default=8)
args = parser.parse_args()
if args.out.exists() or args.out.suffix != ".npz":
    parser.error("--out must be a new .npz file")
args.out.parent.mkdir(parents=True, exist_ok=True)
image = np.load(args.scene, mmap_mode="r", allow_pickle=False)
if image.shape != (2517, 2335, 128):
    parser.error("Expected Chikusei HWC (2517,2335,128), raw scale 10000")


def crop(origin, size):
    row, col = origin
    x = np.array(image[row:row+size, col:col+size], dtype=np.float32)/10000
    if not np.isfinite(x).all() or (x < 0).any() or (x == 1.5).any():
        raise ValueError(f"Invalid measurements near {origin}. Check axis order and no-data values.")
    return x.clip(0, 1)


meta = json.loads((root/"pipeline/chikusei_128_coordinates_20260930.json").read_text())
if not 1 <= args.count <= len(meta["train_coordinates"]):
    parser.error("Invalid number of training tiles")
train = meta["train_coordinates"][:args.count]
dev = meta["development_coordinates"][0]
tiles = torch.tensor(np.stack([crop(rc, 128) for rc in train+[dev]]))
# Deterministic farthest points from fit pixels only. This is a portable baseline.
pixels = tiles[:-1, ::4, ::4].reshape(-1,128)
center = pixels.mean(0)
distance = (pixels-center).square().sum(1)
library = []
for index in range(5):
    end = pixels[distance.argmax()]
    library.append(end)
    d = (pixels-end).square().sum(1)
    distance = d if index == 0 else torch.minimum(distance, d)
end = torch.stack(library)
gram = end @ end.T
rate = 1/torch.linalg.eigvalsh(gram)[-1].clamp_min(1e-6)
maps = []
for tile in tiles:
    target = tile.reshape(-1,128) @ end.T
    a = torch.full_like(target,.2)
    for _ in range(15):
        a = project_box_sum1(a-rate*(a@gram-target),0.)
    maps.append(a.reshape(128,128,5).permute(2,0,1))
maps = torch.stack(maps).numpy()
np.savez(args.out,train=maps[:-1],base=maps[-1:],endmembers=end.numpy())
print(args.out, "fit tiles:", len(train), "conditioning tile:", dev)
