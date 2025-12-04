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
from typing import Any

# %% Define the RNNs

class CueRNN(nn.Module):
    """
    This network takes as input a signal representing a point on a plan. The objective is to create a memory representation of that point.
    Input: (3 + n_context,) -> (r cos(theta), r sin(theta), Fixation, context1, ..., contextN)
    Output: (2,) -> (r cos(theta), r sin(theta))

    Encoding phase: input = (r cos(theta), r sin(theta), 0, [one-hot context vector])
    Retention phase: input = (0, 0, 0, [one-hot context vector])
    Recall phase: input = (0, 0, 1, [one-hot context vector])

    Also, we fix r = 1 in the task.
    """

    def __init__(self, B1: Tensor, J1: Tensor, F1: Tensor, W1: Tensor, u: Tensor, **kwargs) -> None:
        
        super().__init__()  # pytorch administration line

        # Setting some internal variables
        self.net_size = B1.shape[0]        # RNN size
        self.input_dim = B1.shape[1]      # Input signal
        self.output_dim = W1.shape[0]      # Output signal
        self.n_context = self.input_dim - 3  # Number of context signals
        self.i_context = torch.where(u[3:])[0].item()  # Index of the current context
        self.net_type = "Cue"

        # Defining the parameters of RNN
        self.B1 = nn.Parameter(B1, requires_grad=False)     # input weights
        self.J1 = nn.Parameter(J1, requires_grad=False)        # connectivity matrix
        self.F1 = nn.Parameter(F1, requires_grad=False)     # Feedback weights
        self.W1 = nn.Parameter(W1, requires_grad=False)    # output weights
        self.u = nn.Parameter(u, requires_grad=False)      # input

        # Some shortcuts
        self.Bu = nn.Parameter(self.u @ self.B1.T, requires_grad=False)
        self.RecW = nn.Parameter(self.J1 + self.F1 @ self.W1, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        """Returns dx/dt where x is the hidden state of the RNN"""
        return -x + torch.tanh(x) @ self.RecW.T + self.Bu

    def output(self, x: Tensor) -> Tensor:
        """Returns network output where x is the hidden state of the RNN"""
        return torch.tanh(x) @ self.W1.T
    
    def simulate(self, u: Tensor, x0: Tensor | None = None, dt: float = 0.1) -> tuple[Tensor, Tensor]:
        """Simulate the network, overwriting the input u
        
        Inputs:
            u: (n_trials, T, input_dim) input signal
            x0: (n_trials, net_size) initial condition, default to 0
            dt: time step
        
        Outputs:
            x: (n_trials, T, net_size) hidden state
            y: (n_trials, T, output_dim) output signal
        """
        if len(u.shape) == 2:
            u = u.unsqueeze(0)
        n_trials, T, _ = u.shape
        dvc = self.B1.device
        if x0 is None:
            x0 = torch.zeros((n_trials, self.net_size), device=dvc)
        x = torch.zeros((n_trials, T, self.net_size), device=dvc)
        for t in range(T):
            x[:, t, :] = x0
            x0 += dt * (-x0 + torch.tanh(x0) @ self.RecW.T + u[:, t, :] @ self.B1.T)
        return x, self.output(x)


class AstroRNN(nn.Module):
    """Astrocyte RNN
    
    Note that the input u is still 7D, but only the first three are passed to B1.
    """

    def __init__(self, B1: Tensor, B2: Tensor, J1: Tensor, F1: Tensor, W1: Tensor, u: Tensor,
                Gamma: Tensor, **kwargs) -> None:

        super().__init__()  # pytorch administration line

        # Setting some internal variables
        self.input1_dim = B1.shape[1]      # Input signal
        self.net_size = B1.shape[0]        # RNN size
        self.output_dim = W1.shape[0]      # Output signal
        self.n_context = B2.shape[1]  # Number of context signals
        self.i_context = torch.where(u[self.input1_dim:])[0].item()  # Index of the current context
        self.net_type = "Astro"

        # Defining the parameters of RNN
        self.B1 = nn.Parameter(B1, requires_grad=False)     # input weights
        self.J1 = nn.Parameter(J1, requires_grad=False)        # connectivity matrix
        self.F1 = nn.Parameter(F1, requires_grad=False)     # Feedback weights
        self.W1 = nn.Parameter(W1, requires_grad=False)    # output weights
        self.u = nn.Parameter(u, requires_grad=False)      # input
        # Weight purturbation, permuted to (n_context, net_size, net_size)
        self.Gamma = nn.Parameter(Gamma.permute((2, 0, 1)), requires_grad=False)

        # Some shortcuts
        self.RecW = nn.Parameter(self.J1 + self.F1 @ self.W1 + self.Gamma[self.i_context], requires_grad=False)
        self.Bu = nn.Parameter(self.u[..., :self.input1_dim] @ self.B1.T, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        """Returns dx/dt where x is the hidden state of the RNN"""
        return -x + torch.tanh(x) @ self.RecW.T + self.Bu

    def output(self, x: Tensor) -> Tensor:
        """Returns network output where x is the hidden state of the RNN"""
        return torch.tanh(x) @ self.W1.T
    
    def simulate(self, u: Tensor, x0: Tensor | None = None, dt: float = 0.1) -> tuple[Tensor, Tensor]:
        """Simulate the network, overwriting the input u
        
        Inputs:
            u: (n_trials, T, input1_dim + n_context) input signal
            x0: (n_trials, net_size) initial condition, default to 0
            dt: time step
        
        Outputs:
            x: (n_trials, T, net_size) hidden state
            y: (n_trials, T, output_dim) output signal
        """
        if len(u.shape) == 2:
            u = u.unsqueeze(0)
        n_trials, T, _ = u.shape
        dvc = self.B1.device
        if x0 is None:
            x0 = torch.zeros((n_trials, self.net_size), device=dvc)
        x = torch.zeros((n_trials, T, self.net_size), device=dvc)

        all_RecW = self.J1 + self.F1 @ self.W1 + self.Gamma  # (n_context, net_size, net_size)

        for t in range(T):
            x[:, t, :] = x0
            for i in range(self.n_context):
                idx = u[:, t, self.input1_dim + i].bool()
                x0[idx, :] += dt * (
                    -x0[idx, :] + torch.tanh(x0[idx, :]) @ all_RecW[i].T + u[idx, t, :self.input1_dim] @ self.B1.T
                )
        return x, self.output(x)


# %% Load parameters and get networks
        
def get_memory_RNN(param: str | dict, net_type: str = "Cue", phase: str = "response", i_context: int = 0,
                theta: float | Tensor = 0., dvc: str | torch.device = "cpu") -> nn.Module:
    
    if net_type not in ["Cue", "Astro"]:
        raise ValueError("net_type must be either \"Cue\" or \"Astro\"")
    if phase not in ["encoding", "retention", "response"]:
        raise ValueError("phase must be either \"encoding\", \"retention\" or \"response\"")

    # Load parameters
    if isinstance(param, str):
        param = torch.load(param)
    
    # Construct input
    if net_type == "Cue":
        input_dim = param["B1"].shape[1]
    elif net_type == "Astro":
        input_dim = param["B1"].shape[1] + param["B2"].shape[1]
    u = torch.zeros(input_dim)
    u[3 + i_context] = 1
    if phase == "encoding":
        if isinstance(theta, float):
            theta = torch.tensor(theta)
        u[:2] = torch.tensor([torch.cos(theta), torch.sin(theta)])
    elif phase == "retention":
        pass
    elif phase == "response":
        u[2] = 1
    
    # Construct network
    net = CueRNN(u=u, **param) if net_type == "Cue" else AstroRNN(u=u, **param)
    net.to(dvc)

    return net


# %% Main function

if __name__ == "__main__":

    import os
    from MemoryRNN_utilities import test_net, PCA_

    # dvc = "cuda" if torch.cuda.is_available() else "cpu"
    dvc = "cpu"
    cueNet = get_memory_RNN(os.path.join("MemoryRNN", "Cue_Learnet_net_5.pth"), net_type="Cue", phase="response", i_context=0, theta=0., dvc=dvc)
    astroNet = get_memory_RNN(os.path.join("MemoryRNN", "Astro_Learnet_net_5.pth"), net_type="Astro", phase="response", i_context=3, theta=0., dvc=dvc)
    test_net(cueNet)
    test_net(astroNet)
    
    from matplotlib import pyplot as plt
    S1 = cueNet.simulate(x0=torch.randn(100, 100),u=torch.tile(cueNet.u, (100, 1000, 1)))[0]
    S1 = S1[:, 20:, :].permute((1, 2, 0))  # (1000, 100, 3)
    s1 = PCA_(S1, S1).transpose((2, 0, 1))  # (3, 1000, 100)
    S2 = astroNet.simulate(x0=torch.randn(100, 100),u=torch.tile(astroNet.u, (100, 1000, 1)))[0]
    S2 = S2[:, 20:, :].permute((1, 2, 0))  # (1000, 100, 3)
    s2 = PCA_(S2, S2).transpose((2, 0, 1))  # (3, 1000, 100)

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(121, projection='3d')
    for i in range(100):
        ax.plot(s1[0, :, i], s1[1, :, i], s1[2, :, i], 'k', alpha=0.1)
        ax.plot(s1[0, -1, i], s1[1, -1, i], s1[2, -1, i], c='r', marker='o', markersize=5)
    plt.title("Cue")
    ax = fig.add_subplot(122, projection='3d')
    for i in range(100):
        ax.plot(s2[0, :, i], s2[1, :, i], s2[2, :, i], 'k', alpha=0.1)
        ax.plot(s2[0, -1, i], s2[1, -1, i], s2[2, -1, i], c='r', marker='o', markersize=5)
    ax.view_init(30, 120)
    plt.title("Astro")
    plt.show()