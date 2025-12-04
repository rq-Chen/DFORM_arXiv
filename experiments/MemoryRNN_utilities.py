"""RNNs for memory tasks

Author: Giacomo Vedovati
Adapted by Ruiqi Chen
"""
import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch import Tensor
from typing import Any, Sequence
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


# %% Simulating and visualization

def generate_cued_trials(min_trials: int = 0, input_dim: int = 3, output_dim:int = 2, cue_dim: int = 4,
                        trial_duration: list = [0, 50, 25, 50], look: int = -1, std_devs: float = 0):
    """
    The first output is a Tensor of size (sum(trial_duration), input_dim + cue_dim, n_trials)
    """

    T = sum(trial_duration) + min_trials
    n_trials = 1000
        
    if look == -1:
        #n_trials = min_trials * cue_dim
        min_trial = n_trials//cue_dim
        delay = torch.randint(0, trial_duration[2], (n_trials,))
        looks = torch.zeros(n_trials)  
        for i in range(cue_dim):
            looks[i * min_trial: (i+1)* (min_trial)] = int(i)
    elif look < -1:
        #n_trials = min_trials * (cue_dim-1)
        min_trial = n_trials//(cue_dim-1)
        delay = torch.randint(0, trial_duration[2], (n_trials,))
        looks = torch.zeros(n_trials)  
        for i in range(cue_dim-1):
            looks[i * min_trial: (i+1)* (min_trial)] = int(i)
    else:
        #n_trials = min_trials 
        delay = torch.randint(0, trial_duration[2], (n_trials,))
        looks = look*torch.ones(n_trials)

    input_1 = torch.zeros((T, input_dim + cue_dim, n_trials))   # (x_1,y_1,0,0,c_1) to mem/Astro-ne
    targets_1 = torch.zeros((T, output_dim, n_trials))          # mem-net desired output (x_1,y_1).
    mask_1 = torch.zeros((T, 1, n_trials))
    context_modulation = torch.zeros((1, cue_dim, n_trials))

    # Create an array of angles evenly spaced around the circle
    angles = torch.linspace(0, 2 * torch.pi, n_trials).repeat(4)
    angles = angles[torch.randperm(n_trials)]
    
    looks = looks[torch.randperm(n_trials)]
    
    angle_mod1 = [0, torch.pi, 0.5*torch.pi, 0, torch.pi, 0, 0.5*torch.pi]
    angle_mod2 = [0, torch.pi, 0.5*torch.pi, torch.pi, 0, 0.5*torch.pi, 0]
    for i in range(n_trials):
        # if look_ = 0: no look task -> input present in the end
        # Targert: point not in the memory
        #
        # if look_ = 1: look task -> input not present in the end
        # Target: point in the memory
        #
        # Cue: if look_ = 0 -> (1,0)
        # Cue: if look_ = 1 -> (0,1)
        # saccade_ = int(end_s[i])
        delays_s = int(delay[i])
        look_ = int(looks[i])

        # Time points
        fixate = trial_duration[0]
        show_time = fixate + trial_duration[1]
        memory_formation = show_time + delays_s
        end_saccade = memory_formation + trial_duration[3]
        
        # Input_1: 
        # (0,0,0,0) during fixation
        # (x_1,y_1,0,0) during show_time
        # (0,0,0,0) else
        input_1[fixate:show_time, 0, i] = torch.cos(angles[i])# + angle_mod[look_])
        input_1[fixate:show_time, 1, i] = torch.sin(angles[i])# + angle_mod[look_])
        input_1[:, 2, i] = 0
        input_1[memory_formation:end_saccade, 2, i] = 1
        input_1[trial_duration[0] + trial_duration[1] + trial_duration[2] + trial_duration[3]:, 2, i] = 1


        if cue_dim > 0:
            size = (input_1[:, :, :].shape[0], cue_dim)
            men_sel = torch.eye(cue_dim) 
            input_1[:, -cue_dim: , i] = (men_sel[look_] + std_devs * torch.randn(size))

        
        # Target_1: formation of the point as output
        targets_1[memory_formation:end_saccade, 0, i] = torch.cos(angles[i] + angle_mod1[look_])
        targets_1[memory_formation:end_saccade, 1, i] = torch.sin(angles[i] + angle_mod2[look_])
        # targets_1[memory_formation:end_saccade, 2, i] = 1
        mask_1[fixate:end_saccade, :, i] = 1
        context_modulation[:, look_, i] = 1


    shuffled_indices = torch.randperm(input_1.shape[2])

    # Then, use these shuffled indices to shuffle the z dimension
    input_1 = input_1[:, :, shuffled_indices]
    targets_1 = targets_1[:, :, shuffled_indices]
    mask_1 = mask_1[:, :, shuffled_indices]
    delay = delay[shuffled_indices]
    context_modulation = context_modulation[:, :, shuffled_indices]
    looks = looks[shuffled_indices]
    
    #return input_1, targets_1, mask_1, delay, looks, context_modulation
    return input_1, targets_1, mask_1, delay, looks    


def get_trial_segments(dat: Tensor, delay: Sequence[int],
                       trial_duration: list = [0, 50, 25, 50], merge_trials: bool = False):
    """Get different segments of the trial
    
    Inputs:
        dat: (sum(trial_duration), dat_dim, n_trials)
        delay: (n_trials,)
        trial_duration: [fixate, encoding, retention (max), response]
        merge_trials: if True, merge the segments of different trials
    
    Output:
        segs: a dictionary with key ["fixate", "encoding", "retention", "response", "ITI"]
    
    If merge_trials is True, the values of `segs` are lists with n_trials 2D tensors
    of shape (actual_duration, dat_dim). Otherwise, they will be 2D tensors of shape
    (total_timesteps_all_trials, dat_dim).
    """
    dat = dat.permute(2, 0, 1)  # (n_trials, T, dat_dim)
    segs = {"fixate": [], "encoding": [], "retention": [], "response": [], "ITI": []}
    fixate = trial_duration[0]
    show_time = fixate + trial_duration[1]
    for trial, d in zip(dat, delay):
        memory_formation = show_time + d
        end_saccade = memory_formation + trial_duration[3]
        segs["fixate"].append(trial[:fixate, :])
        segs["encoding"].append(trial[fixate:show_time, :])
        segs["retention"].append(trial[show_time:memory_formation, :])
        segs["response"].append(trial[memory_formation:end_saccade, :])
        segs["ITI"].append(trial[end_saccade:, :])
    if merge_trials:
        for seg in segs:
            segs[seg] = torch.cat(segs[seg], dim=0)
    return segs


def PCA_(Reference_Space, PCA_space1, save=False):
    """PCA on the reference space and then project the PCA_space1 on the PCA components of the reference space
    
    Inputs:
        Reference_Space, PCA_space1: (T, net_size, n_trials)
    
    Outputs:
        Extd0: (T, n_trials, 3)
    """    
    dim0 = PCA_space1.shape[0]
    dim1 = PCA_space1.shape[1]
    dim2 = PCA_space1.shape[2]
    
    Perm = torch.tanh(Reference_Space).permute(1,0,2).contiguous().view(dim1,-1).detach().cpu().numpy()
    
    Pca2 = PCA()
    Pca2.fit(Perm.T)

    pca_components = Pca2.components_[:, :3]
    
    PCA_space1 = torch.tanh(PCA_space1)
    
    x_e0 = PCA_space1.permute(1,0,2).contiguous().view(dim1,-1).detach().cpu().numpy()
    
    Extd0 = (x_e0.T @ pca_components).reshape(dim0,dim2,3)
    
    if save:
        torch.save([Pca2, Extd0], 'Pca_Extended.pt')

    return Extd0

def pca_plot(pca_ext_0, delay, trial_duration, _look):
    
    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection='3d')
    color_ = ['tab:red','tab:blue','tab:green','tab:purple','tab:orange']

    for i in range(delay.shape[0]):
        t_fix = trial_duration[0]
        t_show = t_fix + trial_duration[1]
        t_delay = t_show + delay [i]
        t_endsaccade = t_delay + trial_duration[3]

        #ax.plot(pca_ext_0[:,i,0], pca_ext_0[:,i,1], pca_ext_0[:,i,2], alpha=0.01, color=color_[int(_look[i])])
        ax.plot(pca_ext_0[:,i,0], pca_ext_0[:,i,1], pca_ext_0[:,i,2], alpha=0.01, color='tab:gray')
        #ax.plot(pca_ext_0[t_show,i,0], pca_ext_0[t_show,i,1], pca_ext_0[t_show,i,2], alpha=1, marker='x', color=color_[int(_look[i])])
        ax.plot(pca_ext_0[-1,i,0], pca_ext_0[-1,i,1], pca_ext_0[-1,i,2], alpha=1, marker='.', markersize=7, color=color_[int(_look[i])])
        ax.plot(pca_ext_0[t_endsaccade,i,0], pca_ext_0[t_endsaccade,i,1], pca_ext_0[t_endsaccade,i,2], alpha=1, marker='x', color=color_[int(_look[i])])

    return fig, ax

def test_net(net: nn.Module):
    net_type = net.net_type
    trial_duration = [0, 50, 25, 50]
    input_1, targets_1, mask_1, delay, looks = generate_cued_trials(trial_duration=trial_duration)
    # input_1.shape = (T, input_dim, n_trials)
    for free_running_time in [0, 2500]:
        u = torch.cat([input_1, torch.tile(input_1[-1, ...], (free_running_time, 1, 1))], dim=0)
        x, y = net.simulate(u.permute((2, 0, 1)))  # x.shape = (n_trials, T, net_size)
        x = x.permute((1, 2, 0))  # x.shape = (T, net_size, n_trials)
        pca_res = PCA_(x, x)
        fig, ax = pca_plot(pca_res, delay, trial_duration, looks)
        plt.title(f'{net_type} RNN, free running time = {free_running_time}')
        plt.show()