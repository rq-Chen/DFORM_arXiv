import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

def dump_cfg_linear(out_dir, test_name="test_equiv_linear", idx=0, cfg_extra={}):
    os.makedirs(out_dir, exist_ok=True)
    cfg = {
        "test_name": test_name,
        "output": os.path.join(out_dir, f"{test_name}_{idx}.pt"),
        "ScaleLip": False,
        "nBatch": 6000,
        "N": 32,
        "dvc": "cuda",
        "Sampling": "Gaussian"
    }
    if test_name == "test_equiv_linear":
        cfg.update({
            'n_tests': 6
        })
    elif test_name == "test_sgn_diff":
        cfg.update({
            'nSgnVec': 5,
            'sys_per_sgn': 1,
            'only_real': False,
        })
    cfg.update(cfg_extra)
    with open(os.path.join(out_dir, f'{test_name}_{idx}.json'), 'w') as f:
        json.dump(cfg, f, indent=4)
    return cfg

if __name__ == '__main__':
    
    from LinearTest_Func import test_equiv_linear, test_sgn_diff
    import torch
    with open(sys.argv[1], 'r') as f:
        cfg = json.load(f)
    print(cfg)
    kwargs = {key: value for key, value in cfg.items() if key not in ["test_name", "output", "n_tests", "Sampling"]}
    if isinstance(cfg['Sampling'], str):
        if cfg['Sampling'].lower() == 'uniform':
            kwargs['SampleOld'] = lambda *args, **keywargs: torch.rand(*args, **keywargs) * 2 - 1
            kwargs['SampleTarget'] = lambda *args, **keywargs: torch.rand(*args, **keywargs) * 2 - 1
            kwargs['AsympSampNoiseStd'] = 0.
    if cfg['test_name'] == 'test_equiv_linear':
        sims = [test_equiv_linear(**kwargs) for _ in range(cfg['n_tests'])]
    elif cfg['test_name'] == 'test_sgn_diff':
        sims = test_sgn_diff(**kwargs)
    torch.save(sims, cfg['output'])