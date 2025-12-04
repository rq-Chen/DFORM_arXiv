import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

def dump_cfg_MemoryRNN(out_dir, in_dir='experiments/MemoryRNN', in_file='MemoryRNN_inputs.pth', 
                       noise_level=1.5, sampling='randn', cfg_extra={}):
    """Dump configuration files for MemoryRNN tests.
    
    We have 10 cue networks and 10 astrocyte networks. Each network works under
    four different contexts and three different experimental period (encoding,
    retention, and response). Therefore, we will conduct (20 * 19 / 2) * 4 * 3
    tests in total. The input during encoding period will be set to pi / 4.

    On a single GPU, training a 100-dimensional DFORM for 1000 batches takes
    about 1 minute. When seting earlyStopThres to 1%, for truely equivalent
    systems the training usually stop within 2000 batches, otherwise it might
    run for the whole 6000 batches, or even rerun with `LipScale = True`. So
    at the worst case each test takes about 10 minutes, so it should be fine
    if we first run within-net-type tests with 4 * 3 jobs, each with 45 tests.
    And then try another job array with 4 * 3 jobs for the 10 * 10 between-net-
    type tests.

    `sampling` can be 'randn' or 'data' or 'asymp'. If 'randn', we will use
    standard normal distribution. If 'data', we will use the data from the
    simulations with the same input, under the given context. If 'asymp'
    we use asymptotic sampling with the given noise level, starting from the
    data.

    Note: std(dx) is around 0.4 to 0.8.
    """
    all_phases = ['encoding', 'retention', 'response']
    cfg_base = {
        'theta': 0.25 * 3.1415926,
        'N': 100,
        'nBatch': 6000,
        'earlyStopThres': 0,
        'noise_level': noise_level,
        'dat_file': os.path.join(in_dir, in_file) if in_file is not None else None,
        'ScaleLip': True,
        'sampling': sampling,
    }
    cfg_base.update(cfg_extra)

    # Within CueNet tests
    withincue_dir = os.path.join(out_dir, 'WithinCueNet')
    os.makedirs(withincue_dir, exist_ok=True)
    for i in range(4):
        for j in range(3):
            cfg = {
                'fs1': os.path.join(in_dir, 'Cue_Learnet_net_*.pth'),
                'fs2': None,
                'fs1_type': 'Cue',
                'fs2_type': None,
                'output': os.path.join(withincue_dir, f'WithinCueNet_ctx{i}_phase{j}.pt'),
                'i_context': i,
                'phase': all_phases[j],
            }
            cfg.update(cfg_base)
            with open(os.path.join(withincue_dir, f'WithinCueNet_{i * 3 + j + 1}.json'), 'w') as f:
                json.dump(cfg, f, indent=4)
        
    # Within AstroNet tests
    withinastro_dir = os.path.join(out_dir, 'WithinAstroNet')
    os.makedirs(withinastro_dir, exist_ok=True)
    for i in range(4):
        for j in range(3):
            cfg = {
                'fs1': os.path.join(in_dir, 'Astro_Learnet_net_*.pth'),
                'fs2': None,
                'fs1_type': 'Astro',
                'fs2_type': None,
                'output': os.path.join(withinastro_dir, f'WithinAstroNet_ctx{i}_phase{j}.pt'),
                'i_context': i,
                'phase': all_phases[j],
            }
            cfg.update(cfg_base)
            with open(os.path.join(withinastro_dir, f'WithinAstroNet_{i * 3 + j + 1}.json'), 'w') as f:
                json.dump(cfg, f, indent=4)
    
    # Between CueNet and AstroNet tests
    betweencueastro_dir = os.path.join(out_dir, 'BetweenCueAstroNet')
    os.makedirs(betweencueastro_dir, exist_ok=True)
    for i in range(4):
        for j in range(3):
            cfg = {
                'fs1': os.path.join(in_dir, 'Cue_Learnet_net_*.pth'),
                'fs2': os.path.join(in_dir, 'Astro_Learnet_net_*.pth'),
                'fs1_type': 'Cue',
                'fs2_type': 'Astro',
                'output': os.path.join(betweencueastro_dir, f'BetweenCueAstroNet_ctx{i}_phase{j}.pt'),
                'i_context': i,
                'phase': all_phases[j],
            }
            cfg.update(cfg_base)
            with open(os.path.join(betweencueastro_dir, f'BetweenCueAstroNet_{i * 3 + j + 1}.json'), 'w') as f:
                json.dump(cfg, f, indent=4)
    
    return cfg_base, cfg


# %% Main function
                
if __name__ == '__main__':

    from MemoryRNN import get_memory_RNN
    from MemoryRNN_utilities import get_trial_segments
    from DFORM import get_topo_sim, Sampler
    import glob
    import torch
    import numpy as np
    
    dvc = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(sys.argv[1], 'r') as f:
        cfg = json.load(f)
    print(cfg)

    # Get networks
    fs1_files = glob.glob(cfg['fs1'])
    fs1 = [get_memory_RNN(
        param=f, net_type=cfg['fs1_type'], phase=cfg['phase'],
        i_context=cfg['i_context'], theta=cfg['theta'], dvc=dvc
    ) for f in fs1_files]
    print('fs1_files:', fs1_files)
    
    if cfg['fs2'] is not None:
        fs2_files = glob.glob(cfg['fs2'])
        fs2 = [get_memory_RNN(
            param=f, net_type=cfg['fs2_type'], phase=cfg['phase'],
            i_context=cfg['i_context'], theta=cfg['theta'], dvc=dvc
        ) for f in fs2_files]
    else:
        fs2_files = None
        fs2 = None
    print('fs2_files:', fs2_files)

    # Get sampler
    def get_sampler(f, inputs, delay, cfg1, ctx=None):
        if f is None or inputs is None or cfg1['sampling'] == 'randn':
            return torch.randn
        x = f.simulate(inputs)[0].permute((1, 2, 0))
        x = get_trial_segments(x, delay)[cfg1['phase']]
        if ctx is not None:
            x = [curr for curr, c in zip(x, ctx) if c == cfg1['i_context']]
        x = torch.cat(x, dim=0)
        T = 100 if cfg1['sampling'] == 'asymp' else 0
        return Sampler(f, x, T=T, noise_std=cfg1['noise_level'], updating=(T > 0))

    if cfg['dat_file'] is not None:
        dat = torch.load(cfg['dat_file'])
        inputs = dat['inputs'].to(dvc).permute((2, 0, 1))  # (nTrials, T, input_dim)
        delay = dat['delay']
        ctx = dat['looks']
    else:
        inputs = None
        delay = None
        ctx = None

    fout = cfg['output']
    kwargs = {key: value for key, value in cfg.items() if key not in [
        'fs1', 'fs2', 'fs1_type', 'fs2_type', 'output', 'phase', 'i_context', 'theta',
        'dat_file', 'noise_level', 'sampling'
    ]}
    kwargs['AsympSampNoiseStd'] = 0  # Because we already provide a sampler
    print(kwargs)

    # Get similarity matrix
    if fs2 is None:
        K = len(fs1)
        sim_mat = torch.full((K, K), np.nan)
        all_phi = [[None for _ in range(K)] for _ in range(K)]
        all_psi = [[None for _ in range(K)] for _ in range(K)]
        Samplers = [get_sampler(f, inputs, delay, cfg, ctx) for f in fs1]
        for i in range(K):
            for j in range(i):
                print(f'Computing similarity between f1[{i}] and f1[{j}]')
                sim_mat[i, j], all_phi[i][j], all_psi[i][j] = get_topo_sim(
                    fs1[i], fs1[j],
                    SampleOld=Samplers[i], SampleTarget=Samplers[j], **kwargs
                )[:3]
                sim_mat[j, i] = sim_mat[i, j]
        res = {'sim_mat': sim_mat, 'all_phi': all_phi, 'all_psi': all_psi}
    else:
        K1 = len(fs1)
        K2 = len(fs2)
        sim_mat = torch.full((K1, K2), np.nan)
        all_phi = [[None for _ in range(K2)] for _ in range(K1)]
        all_psi = [[None for _ in range(K2)] for _ in range(K1)]
        Samplers1 = [get_sampler(f, inputs, delay, cfg, ctx) for f in fs1]
        Samplers2 = [get_sampler(f, inputs, delay, cfg, ctx) for f in fs2]
        for i in range(K1):
            for j in range(K2):
                print(f'Computing similarity between f1[{i}] and f2[{j}]')
                sim_mat[i, j], all_phi[i][j], all_psi[i][j] = get_topo_sim(
                    fs1[i], fs2[j],
                    SampleOld=Samplers1[i], SampleTarget=Samplers2[j], **kwargs
                )[:3]
        res = {'sim_mat': sim_mat, 'all_phi': all_phi, 'all_psi': all_psi}

    torch.save(res, fout)  # Note: when loading, set map_location='cpu' and might need to cd to 'experiments' directory