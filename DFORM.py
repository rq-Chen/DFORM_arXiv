"""DFORM: Diffeomorphic vector field alignment for assessing dynamics across learned models

Known issue: in the implementation of noisy simulation sampler, the noise
term is scaled by dt while it should be scaled by sqrt(dt) instead. This
could be factored into the noise_std parameter. We leave it as is to be
consistent with the arXiv paper, but will fix it in stable versions in the
future.
"""


# %% Dependencies

import torch
import torch.nn as nn
try:
    from torch.func import jvp, vmap
except:
    from functorch import jvp, vmap
from torch.nn.functional import cosine_similarity
from torch.linalg import vector_norm
import numpy as np
import warnings
from typing import Callable, Any, Tuple
from torch import Tensor
from matplotlib import pyplot as plt
from visualizations import PlotVec

# For debugging
import logging


# %% iResNet model

class ResFC(nn.Module):
    def __init__(self, all_dims=(2, 4, 2), act_fn='ReLU'):
        super().__init__()
        assert len(all_dims) >= 3, 'Must have at least one hidden layer!'
        act = {
            'ReLU': nn.ReLU(),
            'ELU': nn.ELU(),
            'Softplus': nn.Softplus(),
        }[act_fn]
        layers = []
        for i in range(len(all_dims) - 2):
            layers.append(nn.Linear(all_dims[i], all_dims[i+1]))
            layers.append(act)
        layers.append(nn.Linear(all_dims[-2], all_dims[-1]))
        self.residual = nn.Sequential(*layers)
        self.all_dims = all_dims
    def forward(self, x):
        return x + self.residual(x)
    def inverse(self, y, max_iter=30):
        x = y
        for _ in range(max_iter):
            res = self.residual(x)
            x = y - res
        with torch.no_grad():
            if vector_norm(res, dim=-1).max() > 1e-2:
                warnings.warn('Numerical inverse iteration: update still larger than 1e-2!')
        return x
     

class iResNet(nn.Module):
    def __init__(self, n_layers=10, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([ResFC(**kwargs) for _ in range(n_layers)])
        self.dim = self.layers[0].all_dims[0]
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x
    def inverse(self, y, **kwargs):
        x = y
        for l in self.layers[::-1]:
            x = l.inverse(x, **kwargs)
        return x


# %% Controling the Lipshcitz constant
    
def LipScale(mdl, c=0.99, ord=1):
    with torch.no_grad():
        for n, p in mdl.named_parameters():
            if n.endswith('weight'):
                r = torch.linalg.matrix_norm(p, ord=ord)
                if r > c:
                    p.mul_(c / r)


# %% Draw samples from noisy simulations

class Sampler:
    """Draw samples from a dynamical system.

    Args:
        f: A dynamical system.
        x0: [N, D] initial states, where D is the dimension of f.
        noise_std: Standard deviation of the Gaussian noise.
        dt: Time step.
        T: Simulation time to obtain asymptotic distribution
        updating: See below.

    Will simulate system f from x0 for T/dt time steps and store the final states
    as the asymptotic distribution. When required to draw samples, if `updating`
    is False, samples will be directly drawn from the asymptotic distribution. If
    `updating` is True, we will simulate the system for one more step and update
    the saved samples before returning them. Doing so can ensure that the samples
    never repeat.

    IMPORTANT: if `updating` is true, we will call `f` each time we draw samples,
    which requires `f` to remain unchanged. Usually this should be the case because
    `f` is supposed to represent a time-invariant system.

    Also note that please move `f` to the device it will be on during training before
    constructing this class. `x0` also need to be on the same device as `f`.

    Besides, sometimes nan or inf will occur during initialization or sampling due to
    singularities or numerical integration error. We will remove these samples, so the
    number of samples might change slightly from batch to batch.
    """
    def __init__(self, f: Callable[[Tensor], Tensor], x0: Tensor,
            noise_std: float = 0.1, dt: float = 0.01, T: float = 100.,
            updating: bool = True) -> None:
        
        nan_thres = 0.1  # If more than this portion of samples are NaN, raise error

        with torch.no_grad():
            self.f = f
            self.noise_std = noise_std
            self.dt = dt
            self.updating = updating
            self.samples = x0.clone().detach()
            self.device = self.samples.device
            self.N, self.D = self.samples.shape
            
            # Simulate system
            n_steps = int(T / dt)
            for _ in range(n_steps):
                noise = torch.randn(self.N, self.D, device=self.device) * noise_std
                self.samples += (self.f(self.samples) + noise) * dt
            
            # Remove nan or inf samples
            nan_idx = torch.isnan(self.samples).any(dim=-1)
            if nan_idx.any():
                warnings.warn(f'Found {nan_idx.sum()}/{self.N} NaN samples!')
                if nan_idx.sum() / self.N > nan_thres:
                    raise RuntimeError(f'More than {nan_thres * 100}% of samples are NaN! Please check whether the system is bounded.')
                else:
                    warnings.warn('Could be numerical integration error. Removing NaN samples...')
                    self.samples = self.samples[~nan_idx]
                    self.N = self.samples.shape[0]
    
    def __call__(self, n: int, d: int) -> Any:
        """Get n samples from the asymptotic distribution.

        Args:
            n: Number of samples.
            d: Dimension of the system (not used, just for consistency with `randn()`).
        """

        with torch.no_grad():
            idx = torch.randint(0, self.N, (n,), device=self.device)
            noise = torch.randn(n, self.D, device=self.device) * self.noise_std
            samples = self.samples[idx] + (self.f(self.samples[idx]) + noise) * self.dt
            # Remove nan or inf samples
            idx_bad = torch.logical_or(torch.any(torch.isnan(samples), dim=-1),
                                       torch.any(torch.isinf(samples), dim=-1))
            if idx_bad.sum():
                warnings.warn(f'Removing {idx_bad.sum()}/{n} bad samples.')
            idx_good = torch.logical_not(idx_bad)
            if self.updating:
                self.samples[idx[idx_good]] = samples[idx_good]
            return samples[idx_good].clone().detach()

    def to(self, device: str | torch.device):
        self.device = device
        self.samples = self.samples.to(device)
        try:
            self.f = self.f.to(device)
        except:
            warnings.warn('Cannot move Sampler.f, ignoring...')
        return self

    def cpu(self):
        return self.to('cpu')


# %% Loss functions

class MyLoss(nn.Module):
    def __init__(self, lossFn: str = 'cosine', normalized: bool = False) -> None:
        super().__init__()
        assert lossFn in ['cosine', 'MSE'], 'lossFn must be either cosine or MSE'
        self.lossFn = lossFn
        self.normalized = normalized
        self.mse = nn.MSELoss()
    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        if self.lossFn == 'cosine':
            return 1 - torch.mean(cosine_similarity(a, b, dim=-1))
        elif self.lossFn == 'MSE':
            if self.normalized:
                return self.mse(a / vector_norm(a, dim=-1, keepdim=True),
                    b / vector_norm(b, dim=-1, keepdim=True))
            else:
                return self.mse(a, b)
        else:
            raise ValueError('lossFn must be either cosine or MSE')


# %% Training (phi: fOld -> fTarget, psi: fTarget -> fOld)

def Training(fOld, fTarget, SampleOld=torch.randn, SampleTarget=torch.randn, AsympSampNoiseStd=0.,
        nBatch=100, batch_size=128, warpTime=True, earlyStopThres=0, ScaleLip=True,
        invLossW=1., backwardLossW=1., lossFn='MSE', lr=1e-3, vis=True, verbose=True, Sampler_kw={}, **kwargs):
    """Training iResNet to match the topology of two vector fields
    
    Args:
        `fOld` (callable): The old vector field
        `fTarget` (callable): The target vector field
        `SampleOld` (callable): A function that samples from the old domain, default to
            standard normal. Function signature should be `dat = SampleOld(batch_size, D)`
            where `D` is the dimension of the systems.
        `SampleTarget` (callable): A function that samples from the target domain,
            default to standard normal.
        `AsympSampNoiseStd` (float): default to 0. If larger than zero, samples will be drawn
            from noisy simulations of `fOld` and `fTarget` instead of using `SampleOld` and
            `SampleTarget`, and the sd of the noise is `AsympSampNoiseStd`.
        `nBatch` (int): Number of training batches
        `batch_size` (int): Batch size
        `warpTime` (bool): Whether to warp the time dimension (i.e., normalize the speed)
        `earlyStopThres` (float): Stop training if loss decreases in `early_stop_len` batches
            is less than this ratio. Default to 0, which means no early stopping.
        `ScaleLip` (bool): Whether to scale the Lipshcitz constant of the model after each batch.
            Default to True.
        `invLossW` (float): Weight of the inverse loss (psi(phi(x)), x)
        `backwardLossW` (float): Weight of the backward loss (J_psi(phi(x))g(phi(x)), f(psi(phi(x)))) 
        `lossFn` (str): Loss function, either `MSE` or `cosine`
        `lr` (float): Learning rate for Adam
        `vis` (bool): Whether to visualize the training loss
        `verbose` (bool): Whether to print the training loss
        `Sampler_kw` (dict): Keyword arguments for `Sampler`
        `**kwargs`: Keyword arguments for `iResNet`
    
    Returns:
        `phi`: a iResNet that maps from the old domain to the target domain
        `psi`: a iResNet that maps from the target domain to the old domain
        `rnd_old`: a function that samples from the old domain
        `rnd_target`: a function that samples from the target domain
        `losses`: a tensor of shape (nBatch, 4) that records the loss at each batch:
            Lie derivative loss (forward, backward), inverse loss, total loss
    
    Note that when `ScaleLip` is False, phi and psi may not be invertible and the numerical
    inverse might be wrong. We found that when fOld and fTarget are actually equivalent, the
    obtained phi and psi are always invertible by numerical inverse iteration even without scaling
    during training. However, if you found that after training the numerical and model-based inverse
    both failed, you should set `ScaleLip` to True so that you can have an accurate estimate of
    cosine similarity based on the numerical inverse.
    """

    assert lossFn in ['MSE', 'cosine'], 'lossFn must be either MSE or cosine'
    assert warpTime or lossFn == 'MSE', 'warpTime must be True if lossFn is cosine'

    LipC = 0.99  # Lipshcitz constant
    loss_avg_w = 0.95  # AR(1) loss moving average weight
    early_stop_len = 100  # Compare current loss with loss from this many batches ago (for early stopping)
    asymp_n_smp = 4096  # Number of samples for asymptotic sampling

    # Initialize models
    phi, psi = iResNet(**kwargs), iResNet(**kwargs)
    try:
        dvc = next(fOld.parameters()).device
        phi.to(dvc)
        psi.to(dvc)
    except:
        warnings.warn('Cannot detect the device of `fOld`, using CPU...')
        dvc = 'cpu'
    
    # Ensure invertibility of the initial models
    LipScale(phi, c=LipC)
    LipScale(psi, c=LipC)

    # Optimizer
    optimizer = torch.optim.Adam([
        {'params': phi.parameters()},
        {'params': psi.parameters()}
    ], lr=lr)

    # Loss function for inverse (MSE without normalization)
    inv_lossfn = nn.MSELoss()
    # Loss function for pushforward
    Lie_lossfn = MyLoss(lossFn, normalized=warpTime)
    
    # Keep track of losses
    losses = torch.zeros(nBatch, 4)  # Lie derivative loss (forward, backward), inverse loss, total loss
    avg_loss = torch.zeros(nBatch)  # Smoothed total loss

    # Functions to sample from the old and target domains
    if AsympSampNoiseStd > 0:
        print(f'Sampling asymptotic distribution with noise std = {AsympSampNoiseStd} ...', end=' ')
        rnd_old = Sampler(fOld, SampleOld(asymp_n_smp, phi.dim).to(dvc), AsympSampNoiseStd, **Sampler_kw)
        rnd_target = Sampler(fTarget, SampleTarget(asymp_n_smp, psi.dim).to(dvc), AsympSampNoiseStd, **Sampler_kw)
        print('done.')
    else:
        rnd_old = SampleOld
        rnd_target = SampleTarget

    ############################################################

    def one_pass(f, g, mdl, mdl_inv, f_samp_func):
        """Run one pass of training, for phi or psi"""

        loss, backwardLoss, invLoss = Tensor((0.,)).to(dvc), Tensor((0.,)).to(dvc), Tensor((0.,)).to(dvc)

        # Forward
        x = f_samp_func(batch_size, mdl.dim).to(dvc)
        fx = f(x)
        vJvp = vmap(lambda x, v: jvp(mdl, (x,), (v,)), randomness='different')
        mdlx, Jfx = vJvp(x, fx)
        ghx = g(mdlx)
        Jloss = Lie_lossfn(Jfx, ghx)
        loss += Jloss

        # Backward
        if backwardLossW > 0:
            vJvpInv = vmap(lambda x, v: jvp(mdl_inv, (x,), (v,)), randomness='different')
            mdlxinv, Jgmdlx = vJvpInv(mdlx, ghx)
            fmdlxinv = f(mdlxinv)
            backwardLoss = Lie_lossfn(Jgmdlx, fmdlxinv)
            loss += backwardLossW * backwardLoss
       
        # Inverse loss
        if invLossW > 0:
            if backwardLossW > 0:
                invLoss = inv_lossfn(mdlxinv, x)
            else:
                invLoss = inv_lossfn(mdl_inv(mdlx), x)
            loss += invLossW * invLoss

        # Update weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Ensure invertibility
        if ScaleLip:
            LipScale(mdl, c=LipC)
            LipScale(mdl_inv, c=LipC)

        return Tensor([Jloss.item(), backwardLoss.item(), invLoss.item(), loss.item()])
    
    ############################################################

    # Warm up (otherwise the first few batches' loss is too large for visualization)
    print('Warming up...')
    for i in range(min(20, nBatch // 5)):
        curr_loss = one_pass(fOld, fTarget, phi, psi, rnd_old)
        curr_loss += one_pass(fTarget, fOld, psi, phi, rnd_target)
        if torch.isnan(curr_loss).any():
            raise RuntimeError('NaN loss encountered during warm up!')
    print(f'Warm up Lie loss = {curr_loss[0]}, backward Lie loss = {curr_loss[1]}, inverse loss = {curr_loss[2]}')

    # Training
    for i in range(nBatch):

        losses[i, :] = one_pass(fOld, fTarget, phi, psi, rnd_old)
        losses[i, :] += one_pass(fTarget, fOld, psi, phi, rnd_target)
        if verbose or i == nBatch - 1 or i % 100 == 99:
            print(f'Batch {i+1}/{nBatch}, Lie loss = {losses[i, 0]}, backward Lie loss = {losses[i, 1]},' +
                f' inverse loss = {losses[i, 2]}, weighted loss = {losses[i, 3]}')
        
        # Average loss
        if i == 0:
            last_loss = curr_loss[-1]
        else:
            last_loss = avg_loss[i - 1]
        avg_loss[i] = last_loss * loss_avg_w + (1 - loss_avg_w) * losses[i, -1]

        # Early stopping
        if earlyStopThres > 0 and i >= early_stop_len and i % 100 == 0:
            tmp = avg_loss[i] / avg_loss[i - early_stop_len]
            if tmp > 1 - earlyStopThres and tmp < 1:
                print(f'\nEarly stopping at batch {i}!')
                print(f'\nBatch {i+1}/{nBatch}, Lie loss = {losses[i, 0]}, backward Lie loss = {losses[i, 1]},' +
                    f' inverse loss = {losses[i, 2]}, weighted loss = {losses[i, 3]}')
                break

    print()
    if vis:
        tmp = torch.cat([losses, avg_loss.unsqueeze(1)], dim=1)
        plt.figure()
        plt.plot(tmp[:i + 1, :].numpy())
        plt.xlabel('Batch')
        plt.ylabel('Loss')
        plt.legend(['Lie derivative loss', 'Backward Lie loss', 'Inverse loss',
                    'Weighted loss', 'Smoothed weighted loss'])
        plt.title('Training Loss')
        plt.show()

    return phi, psi, rnd_old, rnd_target, losses


# %% Testing

def Testing(mdl, fOld, fTarget, rnd_old=torch.randn, rnd_target=torch.randn, mdl_inv=None,
            vis=True, x=torch.linspace(-5, 5, 20), y=torch.linspace(-5, 5, 20), verbose=True,
            **kwargs):

    try:
        dvc = next(mdl.parameters()).device
    except:
        dvc = 'cpu'
    
    with torch.no_grad():

        # vJvp = vmap(lambda x, v: jvp(mdl, (x,), (v,)), randomness='different')
        
        # Sampling from the old domain
        X = rnd_old(300, mdl.dim).to(dvc)
        FX = fOld(X)
        vJvp = vmap(lambda x, v: jvp(mdl, (x,), (v,)), randomness='different')
        HX, JFX = vJvp(X, FX)

        # Sampling from the target domain
        Y = rnd_target(300, mdl.dim).to(dvc)
        if mdl_inv is None:
            print('mdl_inv not provided, using numerical inverse iteration...')
            Yinv = mdl.inverse(Y, max_iter=100)
        else:
            Yinv = mdl_inv(Y)
        HYinv, JFYinv = vJvp(Yinv, fOld(Yinv))

        # Check error of the inverse
        SSR = torch.var(HYinv - Y)
        TSS = torch.var(Y)
        inv_err = SSR / TSS
        if inv_err > 1e-2:
            warnings.warn('Inverse error variance is larger than one percent of the variance of y!')

        fTX, fTHX, fTY = fTarget(X), fTarget(HX), fTarget(Y)
        sim = (
            cosine_similarity(FX, fTX, dim=-1).mean().item(),
            cosine_similarity(JFX, fTHX, dim=-1).mean().item(),
            cosine_similarity(JFYinv, fTY, dim=-1).mean().item()
        )
        MSE = nn.MSELoss()
        mse = (
            MSE(FX, fTX).item(),
            MSE(JFX, fTHX).item(),
            MSE(JFYinv, fTY).item()
        )
        NEuclid = MyLoss('MSE', normalized=True)
        nEuclid = (
            NEuclid(FX, fTX).item(),
            NEuclid(JFX, fTHX).item(),
            NEuclid(JFYinv, fTY).item()
        )

        print('var(mdl(mdl_inv(y)) - y) / var(y):', inv_err)
        print('Cosine similarity between original and target without coordinate transformation: ',
              sim[0], ', normalized euclidean distance: ', nEuclid[0], ', MSE: ', mse[0], sep='')
        print('Cosine similarity between push-forward and target, sampling from f(x): ',
              sim[1], ', normalized euclidean distance: ', nEuclid[1], ', MSE: ', mse[1], sep='')
        print('Cosine similarity between push-forward and target, sampling from g(y): ',
              sim[2], ', normalized euclidean distance: ', nEuclid[2], ', MSE: ', mse[2], sep='')

        # Visualize vector fields
        if vis and mdl.dim == 2:

            # Visualize f(x) and its push-forward by mdl
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 3, 1)
            PlotVec(fOld, x=x.numpy(), y=y.numpy(), f_samp_func=rnd_old, **kwargs)
            plt.xlabel('$x_1$')
            plt.ylabel('$x_2$')
            plt.title('$f$')

            plt.subplot(1, 3, 2)
            PlotVec(fOld, lambda x: vJvp(x, fOld(x)), x=x.numpy(), y=y.numpy(), f_samp_func=rnd_old, **kwargs)
            plt.xlabel('$y_1$')
            plt.ylabel('$y_2$')
            xl = plt.xlim()
            yl = plt.ylim()
            plt.title('$mdl_{*}f$')
            
            plt.subplot(1, 3, 3)
            PlotVec(fTarget, x=np.linspace(xl[0], xl[1], len(x)), y=np.linspace(yl[0], yl[1], len(y)),
                    f_samp_func=rnd_target, color='r', alpha=0.5, **kwargs)
            plt.xlabel('$y_1$')
            plt.ylabel('$y_2$')
            plt.xlim(xl)
            plt.ylim(yl)
            plt.title('$g$')

            plt.suptitle('f(x) and its push-forward by mdl')
            plt.show()
    
    return sim, inv_err, mse, nEuclid


# %% Quantify similarity

def get_topo_sim(fOld, fNew, N=0, ScaleLip=True, n_rep=1,
            **kwargs) -> Tuple[float, iResNet, iResNet, Sampler | Callable, Sampler | Callable, Tensor]:

    if 'all_dims' not in kwargs:
        assert N > 0, 'Must provide N if `all_dims` is not provided!'
        kwargs['all_dims'] = (N, 2 * N, N)

    inv_loss_thres = 1e-2  # Retrain if inverse error variance portion is above this threshold

    try:
        phi, psi, rnd_old, rnd_new, losses = Training(fOld, fNew, ScaleLip=ScaleLip,
            vis=False, verbose=False, **kwargs)
        sims_phi, inv_loss_phi = Testing(phi, fOld, fNew, rnd_old, rnd_new, vis=False, verbose=False)[:2]
        sims_psi, inv_loss_psi = Testing(psi, fNew, fOld, rnd_new, rnd_old, vis=False, verbose=False)[:2]
        all_sims = [min(sims[1], sims[2]) for sims, err in zip([sims_phi, sims_psi], [inv_loss_phi, inv_loss_psi])
                    if err < inv_loss_thres]
    except Exception as e:
        # print(e)
        logging.exception(e)
        all_sims, phi, psi, rnd_old, rnd_new, losses = [], None, None, None, None, None
    
    if len(all_sims) == 0:
        if ScaleLip:
            warnings.warn('Cannot find a mapping with good enough inverse even with ScaleLip!')
            res = (float('nan'), phi, psi, rnd_old, rnd_new, losses)
        else:
            warnings.warn('Cannot find a mapping with good enough inverse! Trying again with ScaleLip=True.')
            res = get_topo_sim(fOld, fNew, N, ScaleLip=True, **kwargs)
    else:
        res = (max(all_sims), phi, psi, rnd_old, rnd_new, losses)
    
    if n_rep <= 1:
        return res
    else:
        res2 = get_topo_sim(fOld, fNew, N, ScaleLip=ScaleLip, n_rep=n_rep-1, **kwargs)
        if res[0] > res2[0] or res2[0] == float('nan'):
            return res
        else:
            return res2


def get_topo_sim_mat(fs, diag=False, **kwargs):
    K = len(fs)
    sims = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i + 1):
            if i == j and not diag:
                continue
            sims[i, j] = get_topo_sim(fs[i], fs[j], **kwargs)[0]
            sims[j, i] = sims[i, j]
    return sims


def get_topo_sim_mat2(fs1, fs2=None, **kwargs):
    if fs2 is None:
        return get_topo_sim_mat(fs1, **kwargs)
    K1, K2 = len(fs1), len(fs2)
    sims = np.full((K1, K2), np.nan)
    for i in range(K1):
        for j in range(K2):
            sims[i, j] = get_topo_sim(fs1[i], fs2[j], **kwargs)[0]
    return sims


# %% Some tests

if __name__ == '__main__':

    # Test CUDA
    from example_systems import get_similar_LTIs
    import time
    
    N, n_batch = 64, 100
    f1, f3, H = get_similar_LTIs(N)
    if torch.cuda.is_available():
        f1.to("cuda")
        f3.to("cuda")
        dvc = "cuda"
    else:
        dvc = "cpu"

    start_time = time.time()
    phi, psi, rnd_old, rnd_target, losses = Training(f1, f3, all_dims = (N, 2 * N, N), nBatch=n_batch, vis=False, verbose=False)
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"It took {execution_time} seconds to train {N}-dimensional systems with {n_batch} batches of 128 samples on {dvc}.")

    print('Testing phi with numerical inverse:')
    Testing(phi, f1, f3, rnd_old, rnd_target, x=torch.linspace(-4, 4, 20), y=torch.linspace(-4, 4, 20))
    print('Testing psi with model-based inverse:')
    Testing(psi, f3, f1, rnd_target, rnd_old, phi, x=torch.linspace(-4, 4, 20), y=torch.linspace(-4, 4, 20))

    exit()

    # An example with two equivalent systems
    from example_systems import VanDerPol, get_good_cond_matrix
    f1 = VanDerPol(mu=1.1)
    f2 = VanDerPol(mu=1.2)
    H = get_good_cond_matrix(2, orient=True)
    HInv = torch.inverse(H)
    f3 = lambda x: f2(x @ HInv.T) @ H.T
    phi, psi, rnd_old, rnd_target, losses = Training(f1, f3, nBatch=1000, AsympSampNoiseStd=0.5)
    print('Testing phi with numerical inverse:')
    Testing(phi, f1, f3, rnd_old, rnd_target, x=torch.linspace(-4, 4, 20), y=torch.linspace(-4, 4, 20))
    print('Testing psi with model-based inverse:')
    Testing(psi, f3, f1, rnd_target, rnd_old, phi, x=torch.linspace(-4, 4, 20), y=torch.linspace(-4, 4, 20))

    # An example showing how two different systems can be made similar if using super strong noise
    from example_systems import SuperPitch
    f1 = SuperPitch(1)
    f2 = SuperPitch(-1)
    phi, psi, rnd_old, rnd_target, losses = Training(f1, f2, nBatch=1000, AsympSampNoiseStd=1.5)
    print('Testing phi with numerical inverse:')
    Testing(phi, f1, f2, rnd_old, rnd_target, x=torch.linspace(-2, 2, 20), y=torch.linspace(-2, 2, 20))