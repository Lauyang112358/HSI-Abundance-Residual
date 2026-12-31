"""Size-explicit abundance DiT for controlled32/64 comparisons; fresh models."""
import math
import torch
import v125_capacity as base

class SizedAbundanceDiT(base.AbundanceDiT):
    def __init__(self,size='medium',image_size=32):
        if image_size not in [32,64]:raise ValueError('Only frozen comparison sizes32/64 are supported')
        super().__init__(size)
        self.image_size=image_size;self.grid=image_size//4
        width=base.SIZES[size][1]
        yy,xx=torch.meshgrid(torch.arange(self.grid),torch.arange(self.grid),indexing='ij')
        freq=torch.exp(-math.log(10000)*torch.arange(width//4)/(width//4))
        pos=[axis.flatten()[:,None]*freq[None] for axis in (xx,yy)]
        self.position=torch.cat([f for p in pos for f in (p.sin(),p.cos())],-1)[None]

    def unpatchify(self,x):
        n=x.shape[0];g=self.grid
        if x.shape[1:]!=(g*g,144):raise ValueError(f'Unexpected token shape: {x.shape}')
        return x.reshape(n,g,g,4,4,9).permute(0,5,1,3,2,4).reshape(n,9,self.image_size,self.image_size)

    def forward(self,x,t):
        if x.shape[1:]!=(9,self.image_size,self.image_size):raise ValueError(f'Unexpected input shape: {x.shape}')
        return super().forward(x,t)

def verify():
    torch.set_num_threads(4);torch.manual_seed(32064)
    original=base.AbundanceDiT('medium').eval()
    candidate=SizedAbundanceDiT('medium',64).eval()
    assert torch.equal(candidate.position,original.position)
    # Exercise nonzero output and modulation paths, not just zero-initialized logits.
    with torch.no_grad():
        original.out.weight.normal_(0,.01)
        for block in original.blocks:block.condition[-1].weight.normal_(0,.005)
    candidate.load_state_dict(original.state_dict())
    with torch.no_grad():
        x=torch.randn(1,9,64,64);t=torch.tensor([48]);a=original(x,t);b=candidate(x,t)
        assert a.abs().max()>0 and torch.equal(a,b)
    del original,candidate
    net=SizedAbundanceDiT('medium',32).eval();g=8
    ordered=torch.arange(9*32*32).reshape(1,9,32,32)
    tokens=ordered.reshape(1,9,g,4,g,4).permute(0,2,4,3,5,1).reshape(1,g*g,144)
    assert torch.equal(net.unpatchify(tokens),ordered)
    with torch.no_grad():assert net(torch.randn(2,9,32,32),torch.tensor([0,999])).shape==(2,9,32,32)
    n=sum(p.numel() for p in net.parameters());assert n==32572944
    result=dict(passed=True,parameters=n,size32_tokens=64,size64_tokens=256,nonzero_64_forward_exact=True,
                unpatchify32_exact=True,fresh_initialization_required_for_training=True,no_training=True)
    base.write_json(base.ROOT/'diagnostics/hud32_pool_20260912/model_preflight.json',result)
    print(result)

if __name__=='__main__':verify()
