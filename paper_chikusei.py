from pathlib import Path
import os, sys, runpy

root=Path(__file__).resolve().parent
os.chdir(root)
sys.path[:0]=[str(root/key) for key in ('pipeline','support','support/hsi_research_v2')]
runpy.run_path('pipeline/psprd_p119_p46_independent_n64.py',run_name='__main__')

if '--trained' not in sys.argv:
    import json
    import numpy as np
    import torch
    def compare(x,y,key):
        if isinstance(x,dict):
            for field in x:compare(x[field],y[field],key+'.'+field)
        elif isinstance(x,str):
            if x!=y:raise ValueError(key)
        else:np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-6,err_msg=key)
    ref=root/'assets/paired64'
    out=root/'runs/chikusei64'
    expected=json.loads((ref/'complete.json').read_text())
    actual=json.loads((out/'complete.json').read_text())
    for key in ('layout_retention','scores','spectral_mean_l1','edge_strength','pair_diversity','copy_proxy','physical'):
        compare(actual[key],expected[key],key)
    print('Paired Chikusei metrics matched')
    def read(folder):
        return torch.load(folder/'samples_and_latents.pt',weights_only=True,map_location='cpu')
    current,original=read(out),read(ref)
    for name in original:
        print(name,'exact match:',torch.equal(current[name],original[name]))
