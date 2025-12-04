"""visualizations.py - Functions for visualizing data."""

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor
from typing import Any, Sequence, Callable
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA


# %% 2D vector field visualization

def PlotField(fs, x=torch.linspace(-5, 5, 20), y=torch.linspace(-5, 5, 20), title=None):
    """Streamline plot of 2D vector fields"""
    nF = len(fs)
    if title is None:
        title = [f'Field {i}' for i in range(nF)]
    X, Y = torch.meshgrid(x, y, indexing='xy')
    fig, axs = plt.subplots(1, nF, sharex=True, sharey=True, figsize=(10, 6))
    axs = axs.flatten()
    for i in range(nF):
        Fx = fs[i](torch.stack([X, Y], dim=-1))
        U, V = Fx.numpy()[..., 0], Fx.numpy()[..., 1]
        vfx = np.sqrt(U ** 2 + V ** 2)
        axs[i].streamplot(X.numpy(), Y.numpy(), U, V, color=vfx, linewidth=2, cmap='autumn')
        axs[i].set_title(title[i])
    plt.show()
    return fig, axs


def PlotVec(f, hxJfx=None, x=np.linspace(-5., 5., 20), y=np.linspace(-5., 5., 20),
            color=None, alpha=None, normlen=False, arrow_rescale=1.,
            f_samp_func=None, plt_traj=True, X0=None, T=20, step_per_T=20, traj_color='gray'):
    """Vector plot of a 2D vector field or its push-forward
    
    If `hxJfx` is provided, it should return a tuple hxJfx(x) = (h(x), J_h(x)f(x)) and the push-forward
    vector field will be plotted. Otherwise, the original vector field will be plotted.

    If `f_samp_func` is provided, will add a contour plot of the distribution represented by `f_samp_func`,
    or its push-forward if `f` returns a tuple.

    If `plt_traj` is True, will plot the trajectory of nine samples from 1/4, 2/4, 3/4 of the x and y ranges.

    Note: the vector field is plotted using the `arrow` function, so the arrow length and width depends on
    the aspect ratio of the plot.
    """

    if hxJfx is not None:
        is_push_forward = True
    else:
        is_push_forward = False

    # Number of samples to visualize the distribution
    n_samples = 2000
    # Simulate trajectories
    nSteps = T * step_per_T

    if isinstance(x, torch.Tensor):
        x = x.numpy()
    if isinstance(y, torch.Tensor):
        y = y.numpy()
    X, Y = np.meshgrid(x, y, indexing='xy')
    X, Y = X.flatten(), Y.flatten()
    if alpha is None:
        R = np.hypot(X - x.mean(), Y - y.mean())
        R /= R.max()
        R = 1 - R
    else:
        R = [alpha for _ in range(len(X))]
    if color is None:
        C = np.arctan2(Y - y.mean(), X - x.mean())
        C = (C - C.min()) / (C.max() - C.min())
        C = [plt.cm.turbo(c) for c in C]
    else:
        C = [color for _ in range(len(X))]

    fX = torch.tensor(np.stack([X, Y], axis=-1), dtype=torch.float32)
    if is_push_forward:
        fX, Jf = hxJfx(fX)
    else:
        Jf = f(fX)
    
    fX, Jf = fX.numpy(), Jf.numpy()
    X, Y, U, V = fX[..., 0], fX[..., 1], Jf[..., 0], Jf[..., 1]
    lim = min(X.max() - X.min(), Y.max() - Y.min())
    arrow_lim = lim / len(x)
    arrow_scale = arrow_lim / np.max(np.abs(Jf)) * 1.5 * arrow_rescale
    U, V = U * arrow_scale, V * arrow_scale
    arrow_width = arrow_lim / 20
    head_width = arrow_width * 5

    if normlen:
        tmp = np.hypot(U, V)
        U /= (tmp / tmp.max() * 2)
        V /= (tmp / tmp.max() * 2)
    
    # Density plot
    if f_samp_func is not None:
        samples = f_samp_func(n_samples, 2)
        if is_push_forward:
            samples = hxJfx(samples)[0]
        samples = samples.numpy()
        sns.kdeplot(x=samples[:, 0], y=samples[:, 1], ax=plt.gca(),
                    cmap='gray_r', fill=True, levels=15, cut=10, thresh=0.01,
                    bw_adjust=1)

    for xx, yy, u, v, c, r in zip(X, Y, U, V, C, R):
        plt.arrow(xx, yy, u, v, color=c, width=arrow_width, head_width=head_width, alpha=r)
    
    if plt_traj:
        if X0 is None:
            x0 = np.linspace(x.min(), x.max(), 5)[1:-1]
            y0 = np.linspace(y.min(), y.max(), 5)[1:-1]
            x0, y0 = np.meshgrid(x0, y0, indexing='xy')
            x0, y0 = x0.flatten(), y0.flatten()
            X0 = torch.tensor(np.stack([x0, y0], axis=-1), dtype=torch.float32)
            X0 += torch.randn_like(X0) * X0.std() / 20  # In case of the origin being a fixed point
        traj = torch.zeros(nSteps, X0.shape[0], 2)
        with torch.no_grad():
            XT = X0.clone().detach()
            for i in range(nSteps):
                traj[i] = XT
                XT += (f(XT) / step_per_T)
        if is_push_forward:
            traj = hxJfx(traj.reshape(-1, 2))[0].reshape(nSteps, -1, 2)
        plt.plot(traj[:, :, 0].numpy(), traj[:, :, 1].numpy(), color=traj_color)
    
    plt.xlim(X.min() - arrow_lim, X.max() + arrow_lim)
    plt.ylim(Y.min() - arrow_lim, Y.max() + arrow_lim)


# %% Simulate trajectories and visualize with PCA

def SimTraj(f: Callable, x0: Tensor, steps: int = 1000, dt: float = 0.1):
    """Simulate trajectories of a dynamical system and add noise

    Parameters:
    - f: Callable function representing the dynamical system's vector field
    - x0: Initial conditions of the trajectories, shape (n_trials, n_features)
    - steps: Simulation time steps
    - dt: Time step size

    Returns:
    - traj: Tensor of shape (steps + 1, n_trials, n_features) representing the trajectories
    """
    if len(x0.shape) == 1:
        x0 = x0.unsqueeze(0)
    traj = torch.zeros(steps + 1, *x0.shape)
    with torch.no_grad():
        XT = x0.clone().detach()
        traj[0] = XT
        for i in range(steps):
            XT += f(XT) * dt
            traj[i + 1] = XT
    return traj


def PlotTraj(dat: Tensor | ndarray, PCspace: PCA | Tensor | ndarray | None = None, skip_steps: int = 0, ax=None):
    """Plot trajectories in the first 3 principal components

    Parameters:
    - dat: Tensor of shape (T, n_trials, n_features)
    - PCspace: PCA object used to transform the data, or another dataset similar to `dat`.
    - skip_steps: Number of initial steps to skip in the plot (for clearer visualization)
    - ax: Matplotlib axis to plot on. If None, will create a new figure.
    
    If PCspace is provided, will plot data in the principal components of PCspace instead.
    """
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
    if skip_steps > 0:
        dat = dat[skip_steps:]
    
    if isinstance(dat, Tensor):
        dat = dat.cpu().numpy()
    T, n = dat.shape[0], dat.shape[2]
    
    if isinstance(PCspace, Tensor):
        PCspace = PCspace.cpu().numpy()
    if isinstance(PCspace, ndarray):
        assert PCspace.shape[-1] == n, "PCspace must have the same number of features as dat"
        PCspace = PCA(n_components=3).fit(PCspace.reshape(-1, n))
    
    if isinstance(PCspace, PCA):
        dat_score = PCspace.transform(dat.reshape(-1, n)).reshape(T, -1, PCspace.n_components_)
    else:
        dat_score = PCA(n_components=3).fit_transform(dat.reshape(-1, n)).reshape(T, -1, 3)
    dat_score = dat_score.transpose(2, 0, 1)  # (3, T, n_trials)

    for i in range(dat_score.shape[2]):
        ax.plot(dat_score[0, :, i], dat_score[1, :, i], dat_score[2, :, i], alpha=0.5, color='tab:gray')
    
    # ax.plot(dat_score[0, 0], dat_score[1, 0], dat_score[2, 0], 'o', color='tab:blue')
    ax.plot(dat_score[0, -1], dat_score[1, -1], dat_score[2, -1], 'x', color='tab:red')

    return ax


def PlotDFORM(f: Callable, g: Callable, phi: Callable, n: int = 0, axes: list | None = None, skip_steps: int = 0, **kwargs):
    """Compare deformed vector fields with target
    
    Parameters:
    - f: Original vector field
    - g: Target vector field
    - phi: Deformation field
    - axes: List of three matplotlib axes to plot on. If None, will create a new figure.
    """
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(12, 6), subplot_kw={'projection': '3d'})
    
    if n == 0:
        try:
            n = f.get_dim()
        except AttributeError:
            raise ValueError("Please provide the dimension of the system!")
    Y0 = torch.randn(60, n)

    with torch.no_grad():
        X0 = phi.inverse(Y0)
        trajY = SimTraj(g, Y0, **kwargs)
        trajX = SimTraj(f, X0, **kwargs)
        phiTrajX = phi(trajX)

        # Plot target vector field
        ax = PlotTraj(trajY, ax=axes[-1], skip_steps=skip_steps)
        xl, yl, zl = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
        ax.set_title('Target system')

        # Plot original vector field
        ax = PlotTraj(trajX, PCspace=trajY, ax=axes[0], skip_steps=skip_steps)
        ax.set_title('Original system')

        # Plot deformed vector field
        ax = PlotTraj(phiTrajX, PCspace=trajY, ax=axes[1], skip_steps=skip_steps)
        ax.set_title('Deformed system')
    
    for ax in axes:
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_zlim(zl)
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_zlabel('PC3')
    
    return axes


# %% Tests

if __name__ == "__main__":
    from DFORM import *
    dvc = 'cuda' if torch.cuda.is_available() else 'cpu'

    from example_systems import get_similar_RNNs
    n = 32
    f, g, H = get_similar_RNNs(n, dvc=dvc, ortho=True)
    sims, phi, psi = get_topo_sim(f, g, n, ScaleLip=False, warpTime=True, nBatch=3000)[:3]
    f.to('cpu')
    g.to('cpu')
    phi.to('cpu')
    PlotDFORM(f, g, phi, dt=0.05, skip_steps=20)
    plt.suptitle(f'Rotated {n}-dimensional RNNs')
    plt.show()

    exit()

    from example_systems import get_all_MINDys
    mdls = get_all_MINDys()
    f = mdls[0, 0].to(dvc)
    g = mdls[2, 0].to(dvc)
    sims, phi, psi = get_topo_sim(f, g, 100, ScaleLip=False, warpTime=False, nBatch=3000)[:3]
    f.to('cpu')
    g.to('cpu')
    phi.to('cpu')
    PlotDFORM(f, g, phi, dt = 1, skip_steps=0)
    plt.show()