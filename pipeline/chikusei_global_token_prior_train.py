"""Small global discrete layout prior; Chikusei train-only tokens."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnf

HERE=Path(__file__).resolve().parent
P=HERE/"chikusei_global_token_prior_protocol_20260930.json"
OUT=HERE/"chikusei_global_token_prior_train_20260930"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


class GlobalTokenPrior(nn.Module):
    def __init__(self, vocab=64, width=128, layers=4, heads=4):
        super().__init__()
        self.token=nn.Embedding(vocab+1,width)
        self.position=nn.Embedding(256,width)
        layer=nn.TransformerEncoderLayer(width,heads,dim_feedforward=512,dropout=0.1,
                                         activation="gelu",batch_first=True,norm_first=True)
        self.blocks=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,vocab)
        self.vocab=vocab

    def forward(self, previous):
        length=previous.shape[1]
        pos=torch.arange(length,device=previous.device)
        x=self.token(previous)+self.position(pos)[None]
        mask=torch.full((length,length),float("-inf"),device=previous.device)
        mask=torch.triu(mask,diagonal=1)
        return self.head(self.norm(self.blocks(x,mask=mask)))


def d4(tokens, code):
    result=torch.rot90(tokens,int(code)%4,dims=(-2,-1))
    return torch.flip(result,dims=(-1,)) if code>=4 else result


def make_batch(bank,step,seed,batch_size):
    n=len(bank)
    batches=math.ceil(n/batch_size)
    epoch,within=divmod(step-1,batches)
    order=torch.randperm(n,generator=torch.Generator().manual_seed(seed+10000+epoch))
    ids=order[within*batch_size:(within+1)*batch_size]
    # Last partial batch is retained. The D4 code is fixed by step/index.
    out=torch.stack([d4(bank[int(index)],(seed+step*17+int(index)*13)%8) for index in ids])
    return ids,out.cuda()


def loss_on(model,grid):
    batch=grid.flatten(1)
    bos=torch.full((len(batch),1),model.vocab,device=grid.device,dtype=torch.long)
    previous=torch.cat([bos,batch[:,:-1]],dim=1)
    logits=model(previous)
    return nnf.cross_entropy(logits.reshape(-1,model.vocab),batch.reshape(-1))


def setup():
    p=json.loads(P.read_text(encoding="utf-8"))
    assert p["status"]=="frozen_before_training" and not p["sealed_test_pixels_accessed"]
    path=HERE/p["representation"]
    assert digest(path)==p["representation_sha256"]
    codebook=torch.load(path,map_location="cpu",weights_only=True)
    train=codebook["train_tokens"].long()
    dev=codebook["development_tokens"].long()
    assert train.shape==(805,16,16) and dev.shape==(36,16,16)
    assert train.min()>=0 and train.max()<64
    return p,train,dev


def pilot():
    p,train,_=setup()
    torch.set_num_threads(2)
    torch.manual_seed(p["train_seed"])
    model=GlobalTokenPrior().cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    ids,grid=make_batch(train,1,p["train_seed"],p["batch_size"])
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    torch.manual_seed(p["train_seed"]*100000+1)
    value=loss_on(model,grid)
    value.backward()
    grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    result={"status":"passed" if torch.isfinite(value) and torch.isfinite(grad) else "failed",
            "loss":float(value),"gradient_norm":float(grad),"seconds":time.perf_counter()-started,
            "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
            "parameters":sum(x.numel() for x in model.parameters()),"first_ids":ids.tolist(),
            "protocol_sha256":digest(P),"sealed_test_pixels_accessed":False}
    (HERE/"chikusei_global_token_prior_pilot_20260930.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


def train():
    if OUT.exists():
        raise FileExistsError(OUT)
    p,train,dev=setup()
    pilot_result=json.loads((HERE/"chikusei_global_token_prior_pilot_20260930.json").read_text(encoding="utf-8"))
    assert pilot_result["status"]=="passed" and pilot_result["protocol_sha256"]==digest(P)
    OUT.mkdir()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(p["train_seed"])
    model=GlobalTokenPrior().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    visits=torch.zeros(len(train),dtype=torch.int32)
    history=[]
    started=time.perf_counter()
    for step in range(1,p["steps"]+1):
        model.train()
        ids,grid=make_batch(train,step,p["train_seed"],p["batch_size"])
        torch.manual_seed(p["train_seed"]*100000+step)
        optimizer.zero_grad(set_to_none=True)
        value=loss_on(model,grid)
        if not torch.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss step{step}")
        value.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient step{step}")
        optimizer.step()
        visits[ids]+=1
        if step%100==0:
            row={"step":step,"loss":float(value),"gradient_norm":float(grad),
                 "elapsed_seconds":time.perf_counter()-started}
            history.append(row)
            (OUT/"status.json").write_text(json.dumps(row),encoding="utf-8")
            print(json.dumps(row),flush=True)
        if step in (p["diagnostic_checkpoint"],p["steps"]):
            checkpoint=OUT/f"checkpoint_step{step}.pt"
            temporary=checkpoint.with_suffix(".tmp")
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                        "step":step,"visits":visits,"protocol_sha256":digest(P)},temporary)
            temporary.replace(checkpoint)
    model.eval()
    dev_losses=[]
    with torch.no_grad():
        for first in range(0,len(dev),4):
            dev_losses.append(float(loss_on(model,dev[first:first+4].cuda())))
    dev_ce=float(np.average(dev_losses,weights=[len(dev[first:first+4]) for first in range(0,len(dev),4)]))
    counts=torch.bincount(train.flatten(),minlength=64).double()
    probs=(counts+1)/(counts.sum()+64)
    baseline_ce=float((-probs.log()[dev.flatten()]).float().mean())
    result={"status":"complete","steps":p["steps"],"train_last_loss":history[-1]["loss"],
            "development_cross_entropy":dev_ce,"train_marginal_development_cross_entropy":baseline_ce,
            "development_beats_marginal":dev_ce<baseline_ce,
            "visited_train_patches":int((visits>0).sum()),"visits_sum":int(visits.sum()),
            "checkpoint_sha256":{str(step):digest(OUT/f"checkpoint_step{step}.pt") for step in (p["diagnostic_checkpoint"],p["steps"])},
            "parameters":sum(x.numel() for x in model.parameters()),
            "protocol_sha256":digest(P),"sealed_test_pixels_accessed":False,
            "interpretation":"Token prediction skill only; must pass unconditional coarse generation before high-resolution integration."}
    (OUT/"complete.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","train"))
    args=parser.parse_args()
    pilot() if args.mode=="pilot" else train()
