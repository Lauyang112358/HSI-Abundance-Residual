"""Size-aware metrics; original32 formula retained, square32/64/128 only."""

import numpy as np

import torch

def frequency_energy(arr):
    assert arr.ndim==4 and arr.shape[-2]==arr.shape[-1] and arr.shape[-1] in (32,64,128)
    arr=arr.astype(np.float64);centered=arr-arr.mean((2,3),keepdims=True);spectrum=np.fft.fft2(centered,axes=(2,3),norm='ortho')
    power=np.abs(spectrum)**2;f=np.fft.fftfreq(arr.shape[-1]);mask=np.maximum(abs(f[:,None]),abs(f[None,:]))>=.25
    total=power.mean((1,2,3));np.testing.assert_allclose(total,(centered**2).mean((1,2,3)),atol=1e-12,rtol=1e-10)
    high=(power*mask[None,None]).mean((1,2,3));return high,total

def metrics(h,truth=None):
    assert h.ndim==4 and h.shape[-2]==h.shape[-1] and h.shape[-1] in (32,64,128)
    h=h.astype(np.float64);high,total=frequency_energy(h)
    result=dict(outside_unit_fraction=((h<0)|(h>1)).mean((1,2,3)),hsi_mean=h.mean((1,2,3)),high_frequency_energy=high,spatial_variance=total,
        edge_energy=.5*((np.diff(h,axis=2)**2).mean((1,2,3))+(np.diff(h,axis=3)**2).mean((1,2,3))))
    if truth is not None:
        e=h-truth.astype(np.float64);dc=e.mean((2,3),keepdims=True);higherr,_=frequency_energy(e)
        result.update(hsi_mse=(e**2).mean((1,2,3)),rgb_mse=(e[:,[46,27,10]]**2).mean((1,2,3)),
            edge_mse=.5*((np.diff(e,axis=2)**2).mean((1,2,3))+(np.diff(e,axis=3)**2).mean((1,2,3))),
            spatial_mean_mse=(dc**2).mean((1,2,3)),spatial_residual_mse=((e-dc)**2).mean((1,2,3)),high_frequency_error=higherr)
    return result

def independent_metrics(bank,truth=None):
    assert bank.ndim==4 and bank.shape[-2]==bank.shape[-1] and bank.shape[-1] in (32,64,128)
    h=torch.from_numpy(bank).double();c=h-h.mean((2,3),keepdim=True);freq=torch.fft.fftfreq(h.shape[-1],dtype=torch.float64)
    mask=torch.maximum(freq[:,None].abs(),freq[None,:].abs())>=.25;fft=torch.fft.fft2(c,norm='ortho');power=fft.abs().square()
    torch.testing.assert_close(power.mean((1,2,3)),c.square().mean((1,2,3)),rtol=1e-10,atol=1e-12)
    out=dict(outside_unit_fraction=((h<0)|(h>1)).double().mean((1,2,3)),hsi_mean=h.mean((1,2,3)),
        high_frequency_energy=(power*mask).mean((1,2,3)),spatial_variance=c.square().mean((1,2,3)),
        edge_energy=.5*(h.diff(dim=2).square().mean((1,2,3))+h.diff(dim=3).square().mean((1,2,3))))
    if truth is not None:
        e=h-torch.from_numpy(truth).double();dc=e.mean((2,3),keepdim=True);res=e-dc
        out.update(hsi_mse=e.square().mean((1,2,3)),rgb_mse=e[:,[46,27,10]].square().mean((1,2,3)),
            edge_mse=.5*(e.diff(dim=2).square().mean((1,2,3))+e.diff(dim=3).square().mean((1,2,3))),
            spatial_mean_mse=dc.square().mean((1,2,3)),spatial_residual_mse=res.square().mean((1,2,3)),
            high_frequency_error=(torch.fft.fft2(res,norm='ortho').abs().square()*mask).mean((1,2,3)))
    return {k:v.numpy() for k,v in out.items()}
