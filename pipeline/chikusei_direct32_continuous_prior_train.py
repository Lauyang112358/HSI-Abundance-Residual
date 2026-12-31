"""Targeted train-only 32x32 continuous layout prior for Chikusei."""
import hashlib, json, math, os, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "chikusei_direct32_continuous_prior_protocol_20261001.json"
OUT = HERE / "chikusei_direct32_continuous_prior_train_20261001"
TARGET = HERE / "chikusei_4d_targets_batched_20260930" / "targets.pt"
sys.path.insert(0, str(HERE))
import c211_train_only_coarse16 as C211


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def ids_for(step, count, batch, seed):
    batches = math.ceil(count / batch)
    epoch, within = divmod(step - 1, batches)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + epoch))
    return order[within * batch:(within + 1) * batch]


def d4(samples, indices, step, seed):
    out = []
    for sample, index in zip(samples, indices.tolist()):
        code = (seed + step * 17 + int(index) * 13) % 8
        x = torch.rot90(sample, code % 4, dims=(-2, -1))
        out.append(torch.flip(x, dims=(-1,)) if code >= 4 else x)
    return torch.stack(out)


def build(seed):
    torch.manual_seed(seed)
    author = C211.C181.F.module()
    config = dict(C211.C181.CONFIG, image_size=32, attn_res=[16])
    network = author.UNet(**config)
    author.init_weights(network, init_type="orthogonal")
    model = author.GaussianDiffusion(network, image_size=32, channels=4,
                                     loss_type="l1", conditional=False).cuda()
    model.set_loss("cuda")
    model.set_new_noise_schedule(C211.C181.SCHEDULE, "cuda")
    return model, config


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert p["status"] == "frozen_before_training" and not p["sealed_test_pixels_accessed"]
    targets = torch.load(TARGET, map_location="cpu", weights_only=True, mmap=True)
    bank = F.avg_pool2d(targets["train_z4"].float(), 4)
    assert bank.shape == (805, 4, 32, 32) and torch.isfinite(bank).all()
    OUT.mkdir()
    write(OUT / "runtime.json", {"pid": os.getpid(), "parent_pid": os.getppid()})
    write(OUT / "source.json", {"protocol_sha256": sha(PROTOCOL), "target_sha256": sha(TARGET),
                                 "sealed_test_pixels_accessed": False})
    seed, batch = p["training_seed"], p["effective_batch"]
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    model, config = build(seed)
    parameters = sum(x.numel() for x in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    visits = torch.zeros(len(bank), dtype=torch.int64)
    bank = bank.cuda(); history=[]; started=time.perf_counter(); durations=[]
    for step in range(1, 2001):
        tick=time.perf_counter()
        ids=ids_for(step,len(bank),batch,seed)
        x=d4(bank[ids.cuda()],ids,step,seed)
        torch.manual_seed(seed*100000+step)
        optimizer.zero_grad(set_to_none=True)
        loss=model({"Abu":x})/x.numel()
        if not torch.isfinite(loss): raise FloatingPointError(f"loss step {step}")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if not torch.isfinite(grad): raise FloatingPointError(f"gradient step {step}")
        optimizer.step()
        with torch.no_grad():
            for key,value in model.state_dict().items():
                if torch.is_floating_point(value): ema[key].mul_(.999).add_(value.detach(),alpha=.001)
                else: ema[key].copy_(value)
        visits[ids]+=1; durations.append(time.perf_counter()-tick)
        if step <= 4 or step % 100 == 0:
            row={"step":step,"loss":float(loss.detach()),"gradient_norm":float(grad),
                 "mean_step_seconds":float(np.mean(durations)),"elapsed_seconds":time.perf_counter()-started,
                 "estimated_total_seconds":float(np.mean(durations)*2000)}
            history.append(row); write(OUT/"status.json",row)
            print(json.dumps(row),flush=True)
        if step in (1000,2000):
            dest=OUT/f"checkpoint_step{step}.pt"; tmp=dest.with_suffix(".tmp")
            torch.save({"model":model.state_dict(),"ema_model":ema,"optimizer":optimizer.state_dict(),
                        "step":step,"visits":visits,"config":config,"protocol_sha256":sha(PROTOCOL)},tmp)
            tmp.replace(dest)
    result={"status":"complete","steps":2000,"parameters":parameters,"config":config,
            "seconds":time.perf_counter()-started,"mean_step_seconds":float(np.mean(durations)),
            "loss_final":history[-1]["loss"],"visits_min":int(visits.min()),"visits_max":int(visits.max()),
            "checkpoint_sha256":{str(s):sha(OUT/f"checkpoint_step{s}.pt") for s in (1000,2000)},
            "protocol_sha256":sha(PROTOCOL),"sealed_test_pixels_accessed":False,
            "decision":"run_frozen_coarse_only_review"}
    write(OUT/"complete.json",result); print(json.dumps(result),flush=True)


if __name__ == "__main__":
    try: main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        write(OUT/"failure.json",{"traceback":traceback.format_exc()})
        raise
