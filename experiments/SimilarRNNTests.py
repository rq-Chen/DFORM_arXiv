import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

def dump_cfg_SimilarRNN(out_dir, idx=0, cfg_extra={}):
    """Dump configuration files for SimilarRNN tests.
    """
    os.makedirs(out_dir, exist_ok=True)
    cfg = {
        "output": os.path.join(out_dir, f"test_SimilarRNN_{idx}.pt"),
        "ScaleLip": True,
        "nBatch": 6000,
        "N": 64,
        'n_tests': 30,
        "dvc": "cuda",
        "Sampling": "Gaussian"
    }
    cfg.update(cfg_extra)
    with open(os.path.join(out_dir, f'test_SimilarRNN_{idx}.json'), 'w') as f:
        json.dump(cfg, f, indent=4)
    return cfg

if __name__ == '__main__':
    
    from DFORM import get_topo_sim
    from example_systems import get_similar_RNNs
    import torch
    with open(sys.argv[1], 'r') as f:
        cfg = json.load(f)
    print(cfg)

    kwargs = {key: value for key, value in cfg.items() if key not in ["output", "n_tests", "Sampling"]}
    if isinstance(cfg['Sampling'], str):
        if cfg['Sampling'].lower() == 'uniform':
            kwargs['SampleOld'] = lambda *args, **keywargs: torch.rand(*args, **keywargs) * 6 - 3
            kwargs['SampleTarget'] = lambda *args, **keywargs: torch.rand(*args, **keywargs) * 6 - 3
            kwargs['AsympSampNoiseStd'] = 0.    
    res = []
    for i in range(cfg['n_tests']):
        f1, f2, H = get_similar_RNNs(cfg['N'], dvc=cfg["dvc"], ortho=True)
        sims = get_topo_sim(f1, f2, cfg['N'], **kwargs)[0]
        res.append(sims)
    res = torch.stack(res)
    torch.save(res, cfg['output'])
