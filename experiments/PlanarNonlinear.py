import os, sys, json

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def dump_cfg(out_dir, system_name, mu_min, mu_max, n_tests=30, n_rep=3, cfg_extra={}):
    
    os.makedirs(out_dir, exist_ok=True)
    cfg_base = {
        'system': system_name,
        'mu_min': mu_min,
        'mu_max': mu_max,
        'n_rep': n_rep,
        'kwargs': {
            'ScaleLip': True,
            'n_layers': 10,
            'nBatch': 2000
        }
    }
    cfg_base.kwargs.update(cfg_extra)
    for i in range(n_tests):
        cfg = cfg_base
        cfg.update({
            'output': os.path.join(out_dir, f'{system_name}_{i}.pth')
        })
        with open(os.path.join(out_dir, f'{system_name}_{i + 1}.json'), 'w') as f:
            json.dump(cfg, f, indent=4)
    
    return cfg_base, cfg


if __name__ == '__main__':

    import torch
    import numpy as np
    from DFORM import Training, Testing
    from example_systems import get_good_cond_matrix, LinearTransformed

    with open(sys.argv[1]) as f:
        cfg = json.load(f)
    
    mu = torch.rand(1) * (cfg['mu_max'] - cfg['mu_min']) + cfg['mu_min']
    
    if cfg['system'] == 'VanDerPol':
        from example_systems import VanDerPol
        f = VanDerPol(mu)
        f_samp = lambda *args, **kwargs: torch.rand(*args, **kwargs) * torch.tensor((6, 8)) - torch.tensor((3, 4))
    elif cfg['system'] == 'SuperPitch':
        from example_systems import SuperPitch
        f = SuperPitch(mu)
        xfp = torch.sqrt(mu)
        f_samp = lambda *args, **kwargs: torch.rand(*args, **kwargs) * torch.tensor((xfp * 3, 2)) - torch.tensor((xfp * 1.5, 1))
    
    H = get_good_cond_matrix(2, orient=True)
    f2 = LinearTransformed(f, H, f_sample=f_samp)
    f_samp_target = f2.get_samples

    msims0, sims0, phi0, psi0 = None, None, None, None
    for i in range(cfg['n_rep']):

        phi, psi = Training(f, f2, SampleOld=f_samp, SampleTarget=f_samp_target, **cfg['kwargs'])[:2]
        sims = np.full((2, 3), float('nan'))
        sims[0] = np.array(Testing(phi, f, f2, rnd_old=f_samp, rnd_target=f_samp_target, vis=False, verbose=False)[0])
        sims[1] = np.array(Testing(psi, f2, f, rnd_old=f_samp_target, rnd_target=f_samp, vis=False, verbose=False)[0])
        msims = np.nanmax(np.nanmin(sims[:, 1:], axis=-1), axis=-1)
        if msims0 is None or msims > msims0:
            msims0 = msims
            sims0 = sims
            phi0 = phi
            psi0 = psi

    
    torch.save({'sim': msims0, 'sims': sims0, 'phi': phi0, 'psi': psi0, 'mu': mu, 'H': H}, cfg['output'])
            
 