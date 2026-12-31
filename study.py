"""Train the Haar detail prior and fuse it with a supplied base abundance map."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def check(data, shapes):
    if set(data) != set(shapes):
        raise ValueError(f"Expected exactly these arrays: {shapes}")
    for key, shape in shapes.items():
        x = data[key]
        if x.ndim != len(shape) or any(n != -1 and n != m for n, m in zip(shape, x.shape)):
            raise ValueError(f"{key}: expected {shape}, got {x.shape}")
        if not x.size or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(f"{key}: expected nonempty finite real values")


from kernels import Net, analysis, synthesis, project_box_sum1

STEPS = 8


def fixture():
    a = F.interpolate(torch.randn(9, 5, 12, 12), size=128, mode="bilinear").softmax(1)
    return dict(train=a[:-1].numpy(), base=a[-1:].numpy(),
                endmembers=torch.rand(5, 128).numpy())


def validate(d):
    check(d, dict(train=(-1, 5, 128, 128), base=(1, 5, 128, 128), endmembers=(5, -1)))
    for name in ("train", "base"):
        if d[name].min() < 0 or not np.allclose(d[name].sum(1), 1, atol=1e-5):
            raise ValueError(f"{name} must be nonnegative and sum to one over the five channels")


def schedule(x):
    return (1 - torch.linspace(.0001, .02, 1000, device=x.device)).cumprod(0)


def train(d, steps):
    x = d["train"]
    basis = torch.linalg.qr(torch.eye(5, device=x.device)[:, :4] - .2).Q
    cond, coeff, _ = analysis(F.avg_pool2d(x, 2), basis)
    mean = coeff.mean((0, 2, 3), keepdim=True)
    std = coeff.std((0, 2, 3), keepdim=True).clamp_min(1e-5)
    net = Net(16).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0002)
    abar = schedule(x)
    for _ in range(steps):
        ids = torch.randint(len(x), (4,), device=x.device)
        clean = (coeff[ids] - mean) / std
        t = torch.randint(1000, (4,), device=x.device)
        a = abar[t, None, None, None]
        noise = torch.randn_like(clean)
        pred = net(a.sqrt()*clean + (1-a).sqrt()*noise, t, cond[ids])
        loss = F.mse_loss(pred, noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(weights=net.state_dict(), basis=basis, mean=mean, std=std)


def generate(d, state):
    base = d["base"]
    net = Net(16).to(base.device).eval()
    net.load_state_dict(state["weights"])
    cond = F.avg_pool2d(base, 4)
    abar = schedule(base)
    seq = torch.linspace(999, 0, 20).round().long().tolist()
    x = torch.randn(1, 12, 32, 32, device=base.device)
    for i, t in enumerate(seq):
        eps = net(x, torch.tensor([t], device=x.device), cond)
        clean = (x - (1-abar[t]).sqrt()*eps) / abar[t].sqrt()
        a = abar[seq[i+1]] if i+1 < len(seq) else x.new_tensor(1.)
        x = a.sqrt()*clean + (1-a).sqrt()*eps
    raw, _ = synthesis(cond.cpu(), (x*state["std"]+state["mean"]).cpu(), state["basis"].cpu())
    detail = raw.to(base.device) - F.interpolate(cond, scale_factor=2, mode="bilinear", align_corners=False)
    fused = base + .5*F.interpolate(detail, scale_factor=2, mode="bilinear", align_corners=False)
    abundance = project_box_sum1(fused.movedim(1, -1).reshape(-1, 5), 0).reshape(128, 128, 5)
    return dict(abundance=abundance, cube=abundance @ d["endmembers"], detail=detail[0])


def evaluate(d, g):
    a = g["abundance"]
    return dict(max_sum_error=(a.sum(-1)-1).abs().max(), minimum_abundance=a.min(),
                mean_abundance_change=(a-d["base"][0].movedim(0, -1)).abs().mean(),
                decoding_error=(g["cube"]-a @ d["endmembers"]).abs().max())
