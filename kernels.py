"""Portable definitions copied from the P39, P40 and affine preflight scripts."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def tembed(t,d=128):
 half=d//2;f=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/half);x=t.float()[:,None]*f[None];return torch.cat((x.sin(),x.cos()),1)

class Block(nn.Module):
 def __init__(self,ci,co,td=256):super().__init__();self.n1=nn.GroupNorm(8,ci);self.c1=nn.Conv2d(ci,co,3,padding=1);self.tp=nn.Linear(td,co);self.n2=nn.GroupNorm(8,co);self.c2=nn.Conv2d(co,co,3,padding=1);self.s=nn.Conv2d(ci,co,1) if ci!=co else nn.Identity()
 def forward(self,x,t):h=self.c1(F.silu(self.n1(x)))+self.tp(t)[:,:,None,None];h=self.c2(F.silu(self.n2(h)));return self.s(x)+h

class Net(nn.Module):
 def __init__(self,b=64):
  super().__init__();self.tm=nn.Sequential(nn.Linear(128,256),nn.SiLU(),nn.Linear(256,256));self.stem=nn.Conv2d(17,b,3,padding=1);self.r1=Block(b,b);self.d1=nn.Conv2d(b,b*2,4,2,1);self.r2=Block(b*2,b*2);self.d2=nn.Conv2d(b*2,b*4,4,2,1);self.mid=nn.ModuleList([Block(b*4,b*4),Block(b*4,b*4)]);self.u1=nn.Conv2d(b*4,b*2,3,padding=1);self.r3=Block(b*4,b*2);self.u2=nn.Conv2d(b*2,b,3,padding=1);self.r4=Block(b*2,b);self.out=nn.Conv2d(b,12,3,padding=1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,x,t,cond):
  e=self.tm(tembed(t));h1=self.r1(self.stem(torch.cat((x,cond),1)),e);h2=self.r2(self.d1(h1),e);h=self.d2(h2)
  for m in self.mid:h=m(h,e)
  h=self.u1(F.interpolate(h,size=h2.shape[-2:],mode="nearest"));h=self.r3(torch.cat((h,h2),1),e);h=self.u2(F.interpolate(h,size=h1.shape[-2:],mode="nearest"));return self.out(self.r4(torch.cat((h,h1),1),e))

def analysis(a64,basis):
 x00=a64[:,:,0::2,0::2];x01=a64[:,:,0::2,1::2];x10=a64[:,:,1::2,0::2];x11=a64[:,:,1::2,1::2];ll=(x00+x01+x10+x11)/4;details=torch.stack(((x00+x01-x10-x11)/4,(x00-x01+x10-x11)/4,(x00-x01-x10+x11)/4),1);coeff=torch.einsum("ndkhw,kl->ndlhw",details,basis).reshape(len(a64),12,32,32);return ll,coeff,details

def synthesis(ll,coeff,basis):
 shaped=coeff.reshape(len(coeff),3,4,coeff.shape[-2],coeff.shape[-1]);d=torch.einsum("ndlhw,kl->ndkhw",shaped,basis);h,v,q=d[:,0],d[:,1],d[:,2];n,k,H,W=ll.shape;out=torch.empty(n,k,H*2,W*2);out[:,:,0::2,0::2]=ll+h+v+q;out[:,:,0::2,1::2]=ll+h-v-q;out[:,:,1::2,0::2]=ll-h+v-q;out[:,:,1::2,1::2]=ll-h-v+q;return out,d

def project_box_sum1(v, slack):
    lo = (v - (1 + slack)).min(dim=1).values - 1e-5
    hi = (v + slack).max(dim=1).values + 1e-5
    for _ in range(30):
        mid = (lo + hi) * .5
        total = (v - mid[:, None]).clamp(-slack, 1 + slack).sum(dim=1)
        lo = torch.where(total > 1, mid, lo)
        hi = torch.where(total > 1, hi, mid)
    return (v - ((lo + hi) * .5)[:, None]).clamp(-slack, 1 + slack)
