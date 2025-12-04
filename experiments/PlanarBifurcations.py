import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json


def dump_cfg_SuperPitch(out_dir="Noisy_SuperPitch_large", noise_std=[0, 0.2, 0.4, 0.8, 1.6], n_tests=10, n_rep=3):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    for i, nstd in enumerate(noise_std):
        for j in range(n_tests):
            cfg = {
                'system': 'SuperPitch',
                'mu_min': -3.,
                'mu_max': 3.,
                'mu_num': 11,
                'output': os.path.join(out_dir, f'SuperPitch_noise_level_{i}_test_{j}.pt'),
                'N': 2,
                'AsympSampNoiseStd': nstd,
                'nBatch': 3000,
                'n_rep': n_rep,
                'earlyStopThres': 0,
                'ScaleLip': True,
            }
            with open(os.path.join(out_dir, f'SuperPitch_{i * n_tests + j + 1}.json'), 'w') as f:
                json.dump(cfg, f, indent=4)


def dump_cfg_SuperHopf(out_dir="Noisy_SuperHopf_large", noise_std=[0, 0.2, 0.4, 0.8, 1.6], n_tests=10, n_rep=3):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    for i, nstd in enumerate(noise_std):
        for j in range(n_tests):
            cfg = {
                'system': 'SuperHopf',
                'mu_min': -3.,
                'mu_max': 3.,
                'mu_num': 11,
                'output': os.path.join(out_dir, f'SuperHopf_noise_level_{i}_test_{j}.pt'),
                'N': 2,
                'AsympSampNoiseStd': nstd,
                'nBatch': 3000,
                'n_rep': n_rep,
                'earlyStopThres': 0,
                'ScaleLip': True,
            }
            with open(os.path.join(out_dir, f'SuperHopf_{i * n_tests + j + 1}.json'), 'w') as f:
                json.dump(cfg, f, indent=4)


def dump_cfg_WongWang(out_dir="Noisy_WongWang", noise_std=[0, 0.01, 0.02, 0.04, 0.08], n_tests=10, n_rep=3):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    for i, nstd in enumerate(noise_std):
        for j in range(n_tests):
            cfg = {
                'system': 'WongWang',
                'mu_min': 0.,
                'mu_max': 1.,
                'mu_num': 11,
                'output': os.path.join(out_dir, f'WongWang_noise_level_{i}_test_{j}.pt'),
                'N': 2,
                'AsympSampNoiseStd': nstd,
                'nBatch': 6000,
                'n_rep': n_rep,
                'earlyStopThres': 0,
                'ScaleLip': True,
            }
            with open(os.path.join(out_dir, f'WongWang_{i * n_tests + j + 1}.json'), 'w') as f:
                json.dump(cfg, f, indent=4)


# %% Main function

if __name__ == '__main__':

    import torch
    from DFORM import get_topo_sim_mat, get_topo_sim
    from example_systems import get_good_cond_matrix, LinearTransformed

    with open(sys.argv[1]) as f:
        cfg = json.load(f)

    if cfg['system'] == 'SuperPitch':

        from example_systems import SuperPitch
        allMu = [mu for mu in torch.linspace(cfg['mu_min'], cfg['mu_max'], cfg['mu_num'])]
        SPs = [SuperPitch(mu) for mu in allMu]
        Hs = [get_good_cond_matrix(2, ortho=True, orient=True) for _ in SPs]
        fs = [LinearTransformed(f, H) for f, H in zip(SPs, Hs)]
        fout = cfg['output']
        kwargs = {key : value for key, value in cfg.items()
                if key not in ['system', 'output', 'mu_min', 'mu_max', 'mu_num']}
        print(kwargs)
        sims = get_topo_sim_mat(fs, **kwargs)
        torch.save(sims, fout)

    elif cfg['system'] == 'SuperHopf':

        from example_systems import SuperHopf
        allMu = [mu for mu in torch.linspace(cfg['mu_min'], cfg['mu_max'], cfg['mu_num'])]
        SPs = [SuperHopf(mu) for mu in allMu]
        Hs = [get_good_cond_matrix(2, orient=True) for _ in SPs]  # Hopf is rotation invariant
        fs = [LinearTransformed(f, H) for f, H in zip(SPs, Hs)]
        fout = cfg['output']
        kwargs = {key : value for key, value in cfg.items()
                if key not in ['system', 'output', 'mu_min', 'mu_max', 'mu_num']}
        print(kwargs)
        sims = get_topo_sim_mat(fs, **kwargs)
        torch.save(sims, fout)
    
    elif cfg['system'] == 'WongWang':

        from example_systems import WongWang
        from DFORM import Sampler
        allMu = [mu for mu in torch.linspace(cfg['mu_min'], cfg['mu_max'], cfg['mu_num'])]
        SPs = [WongWang(mu) for mu in allMu]
        Hs = [get_good_cond_matrix(2, ortho=True, orient=True) for _ in SPs]
        fs = [LinearTransformed(f, H, torch.rand) for f, H in zip(SPs, Hs)]
        if cfg['AsympSampNoiseStd'] == 0:
            Samplers = [f.get_samples for f in fs]
        else:      
            Samplers = [
                Sampler(f, x0=torch.rand(2000, 2) @ H.T, noise_std=cfg['AsympSampNoiseStd'], T=2000, dt=0.1)
                    for f, H in zip(fs, Hs)
            ]  # Extremely slow system so must change T and dt to get convergence
        fout = cfg['output']
        kwargs = {key : value for key, value in cfg.items()
                if key not in ['system', 'output', 'mu_min', 'mu_max', 'mu_num', 'AsympSampNoiseStd']}
        kwargs['AsympSampNoiseStd'] = 0  # Because we alread provide a sampler
        print(kwargs)
        
        K = len(fs)
        sims = torch.zeros(K, K)
        for i in range(K):
            for j in range(i):
                print(f'Computing similarity between fs[{i}] and fs[{j}]')
                sims[i, j] = get_topo_sim(
                    fs[i], fs[j],
                    SampleOld=Samplers[i], SampleTarget=Samplers[j], **kwargs
                )[0]
                sims[j, i] = sims[i, j]       
        
        torch.save(sims, fout)
