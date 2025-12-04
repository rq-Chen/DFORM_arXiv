"""Example dynamical systems for topological equivalence analysis."""

# %% Imports

from scipy.io import loadmat
import numpy as np
import torch
from torch import nn
from torch import Tensor
from typing import Any, Sequence, Callable


# %% Dynamical systems

class WongWang(nn.Module):
    """(Wong & Wang, 2006) decision-making model.
    
    The bifurcation parameter is cprime (0 to 1). See Figure 5 in the paper.
    The dt is 1 ms.
    """
    def __init__(self, cprime=0.):
        super().__init__()
        assert 0 <= cprime <= 1
        self.cprime = cprime
        self.JAext = 5.2e-4  # [nA/Hz]
        self.mu0 = 30.  # [Hz]
        self.I0 = 0.3255  # [nA]
        self.I1 = self.JAext * self.mu0 * (1 + self.cprime)
        self.I2 = self.JAext * self.mu0 * (1 - self.cprime)
        self.xBias = self.I0 + Tensor([self.I1, self.I2])
        self.JN = Tensor([
            [0.2609, -0.0497],
            [-0.0497, 0.2609]
        ])  # self.x = [S1, S2] @ self.JN.T + self.xBias, [nA]
        self.a = 270.  # [1/VnC]
        self.b = 108.  # [Hz]
        self.d = 0.154  # [s]
        # Define y = ax - b = yw @ [[S1], [S2]] + yBias
        self.yw = self.a * self.JN
        self.yBias = self.a * self.xBias - self.b
        self.gamma = 0.641 / 1000  # To change H from [1/s] to [1/ms]
        self.taus = 100.  # [ms]
    def forward(self, S):
        y = S @ self.yw.T + self.yBias
        H = y / (1 - torch.exp(-self.d * y))
        dS = -S / self.taus + (1 - S) * self.gamma * H
        return dS


class SaddleNode(nn.Module):
    """Sadddle-node bifurcation at mu = 0."""
    def __init__(self, mu=0.):
        super().__init__()
        self.mu = mu
    def forward(self, x):
        return torch.stack([
            self.mu - x[..., 0] ** 2,
            -x[..., 1]
        ], dim=-1)
    

class SuperPitch(nn.Module):
    """Supercritical pitchfork bifurcation at mu = 0."""
    def __init__(self, mu=0.):
        super().__init__()
        self.mu = mu
    def forward(self, x):
        return torch.stack([
            self.mu * x[..., 0] - x[..., 0] ** 3,
            -x[..., 1]
        ], dim=-1)


class SubPitch(nn.Module):
    """Subcritical pitchfork bifurcation at mu = 0."""
    def __init__(self, mu=0.):
        super().__init__()
        self.mu = mu
    def forward(self, x):
        return torch.stack([
            self.mu * x[..., 0] + x[..., 0] ** 3,
            -x[..., 1]
        ], dim=-1)


class SuperHopf(nn.Module):
    """Supercritical Hopf bifurcation at mu = 0."""
    def __init__(self, mu=0., omega=1.):
        super().__init__()
        self.mu = mu
        self.omega = omega
    def forward(self, x):
        MuSubR2 = self.mu - torch.sum(x ** 2, dim=-1)
        return torch.stack([
            MuSubR2 * x[..., 0] - self.omega * x[..., 1],
            self.omega * x[..., 0] + MuSubR2 * x[..., 1]
        ], dim=-1)


class SubHopf(nn.Module):
    """Subcritical Hopf bifurcation at mu = 0."""
    def __init__(self, mu=0.):
        super().__init__()
        self.mu = mu
    def forward(self, x):
        return torch.stack([
            self.mu * x[..., 0] - x[..., 1] + x[..., 0] * (x[..., 1] ** 2),
            x[..., 0] + self.mu * x[..., 1] + x[..., 1] ** 3
        ], dim=-1)


class VanDerPol(nn.Module):
    """Van der Pol oscillator. Non-generic bifurcation at mu = 0."""
    def __init__(self, mu=0.):
        super().__init__()
        self.mu = mu
    def forward(self, x):
        return torch.stack([
            x[..., 1],
            self.mu * (1 - x[..., 0] ** 2) * x[..., 1] - x[..., 0]
        ], dim=-1)
    

class Homoclinic(nn.Module):
    """Homoclinic bifurcation at mu = -0.8645"""
    def __init__(self, mu=-0.8645):
        super().__init__()
        self.mu = mu
    def forward(self, x):
        return torch.stack([
            x[..., 1],
            self.mu * x[..., 1] + x[..., 0] - x[..., 0] ** 2 + x[..., 0] * x[..., 1]
        ], dim=-1)


class LoktaVolterra(nn.Module):
    """Lokta-Volterra predator-prey model.
    
    The original equations are:
        dx/dt = x * (a - b * y)
        dy/dt = -y * (c - d * x)
    
    Bifurcation happens at a=0.
    """
    def __init__(self, a=2, b=1.2, c=1, d=0.9):
        super().__init__()
        self.a = a
        self.b = b
        self.c = c
        self.d = d
    def forward(self, x):
        return torch.stack([
            x[..., 0] * (self.a - self.b * x[..., 1]),
            -x[..., 1] * (self.c - self.d * x[..., 0])
        ], dim=-1)


class Lorenz(nn.Module):
    """Lorenz system."""
    def __init__(self, sigma=10, rho=28, beta=8/3):
        super().__init__()
        self.sigma = sigma
        self.rho = rho
        self.beta = beta
    def forward(self, x):
        return torch.stack([
            self.sigma * (x[..., 1] - x[..., 0]),
            x[..., 0] * (self.rho - x[..., 2]) - x[..., 1],
            x[..., 0] * x[..., 1] - self.beta * x[..., 2]
        ], dim=-1)


class LinearAutonomous(nn.Module):
    """Linear autonomous system."""
    def __init__(self, A):
        super().__init__()
        assert len(A.shape) == 2 and A.shape[0] == A.shape[1], 'A must be a square matrix!'
        self.A = nn.Parameter(A, requires_grad=False)
        self.n = A.shape[0]
    def forward(self, x):
        return x @ self.A.T
    def get_dim(self):
        return self.n
    def get_A(self):
        return self.A


class RNN(nn.Module):
    """Continuous-time vanilla RNN."""
    def __init__(self, W):
        super().__init__()
        assert len(W.shape) == 2 and W.shape[0] == W.shape[1], 'W must be a square matrix!'
        self.W = nn.Parameter(W, requires_grad=False)
        self.n = W.shape[0]
    def forward(self, x):
        return torch.tanh(x) @ self.W.T - x
    def get_dim(self):
        return self.n


class LinearTransformed(nn.Module):
    """Linearly transformed dynamical system y = Hx + bias"""
    def __init__(self, f: nn.Module, H: Tensor, 
                 f_sample: Callable | None = torch.randn, bias: Tensor | None = None):
        super().__init__()
        self.f = f
        self.H = nn.Parameter(H, requires_grad=False)
        self.HInv = nn.Parameter(torch.linalg.inv(H), requires_grad=False)
        self.f_sample = f_sample
        self.bias = bias
        self.n = H.shape[0]
    def forward(self, x: Tensor):
        if self.bias is not None:
            x = x - self.bias
        return self.f(x @ self.HInv.T) @ self.H.T
    def get_samples(self, *args, **kwargs):
        if self.bias is not None:
            return self.f_sample(*args, **kwargs) @ self.H.T + self.bias
        else:
            return self.f_sample(*args, **kwargs) @ self.H.T
    def get_dim(self):
        return self.n


class SinhTransformed(nn.Module):
    """Sinh-transformed dynamical system."""
    def __init__(self, f: nn.Module, f_sample: Callable | None = torch.randn):
        super().__init__()
        self.f = f
        self.f_sample = f_sample
    def forward(self, x: Tensor):
        x = torch.asinh(x)
        return self.f(x) * torch.cosh(x)
    def get_samples(self, *args, **kwargs):
        return torch.sinh(self.f_sample(*args, **kwargs))
    def get_dim(self):
        return self.f.get_dim()


class Noisy(nn.Module):
    """Additive noise to a dynamical system."""
    def __init__(self, f: nn.Module, sigma: float = 0.1):
        super().__init__()
        self.f = f
        self.sigma = sigma
    def forward(self, x: Tensor):
        return self.f(x) + self.sigma * torch.randn_like(x)
    def get_dim(self):
        return self.f.get_dim()


class LinearProject(nn.Module):
    """Full-rank linear projection of a dynamical system.

    If the old system is dx/dt = f(x), and the new coordinates are y = Ax,
    where A is a full-rank matrix of size (nNew, nOld), then dy/dt = Af(xHat),
    where xHat = A^{+}y is the minimum-norm least squares solution to y = Ax.

    1. If nNew < nOld, there are infinite many xhat that satisfy y = A * xHat.
    For example, if A is the first nNew PCs, then xHat will be the linear
    combination of first nNew PCs with y as the coefficients. Therefore, the
    dynamics of y are actually the dynamics of x restricted to the subspace
    spanned by the columns of A.

    2. If nNew > nOld, xHat will be the projection of y onto the subspace
    spanned by the columns of A. Therefore, the dynamics of y are the dynamics
    of x when projected onto this subspace, and the dynamics of y projected
    onto the orthogonal complement of this subspace is always zero. Namely, the
    dynamics of y are restricted to the subspace spanned by the columns of A.
    """
    def __init__(self, f: nn.Module, A: Tensor, bias: Tensor | None = None):
        super().__init__()
        self.f = f
        self.A = nn.Parameter(A, requires_grad=False)
        self.bias = bias
        self.nNew, self.nOld = A.shape
        # Check if the projection is full-rank
        assert torch.linalg.matrix_rank(A) == min(self.nNew, self.nOld), 'A must be full-rank!'
    def forward(self, x: Tensor):
        return self.f(torch.linalg.solve(self.A.T, x.T).T) @ self.A.T
    def get_dim(self):
        return self.nNew


class cGRU(nn.Module):
    """GRU as a continuous-time dynamical system.

    See https://www.frontiersin.org/articles/10.3389/fncom.2021.678158
    for details. Here we eliminate the terms that only influence
    the magnitude (but not direction) of speed, i.e., the z term.
    """
    def __init__(self, Uh, Ur, bh, br):
        super().__init__()
        self.Uh = nn.Parameter(Uh, requires_grad=False)
        self.Ur = nn.Parameter(Ur, requires_grad=False)
        self.bh = nn.Parameter(bh, requires_grad=False)
        self.br = nn.Parameter(br, requires_grad=False)
        self.n = Uh.shape[0]
    def forward(self, h):
        r = torch.sigmoid(h @ self.Ur.T + self.br)
        return torch.tanh((r * h) @ self.Uh.T + self.bh) - h
    def get_dim(self):
        return self.n


class MINDy(nn.Module):
    """Mesoscale Individualized NeuroDynamic model.

    See https://doi.org/10.1016/j.neuroimage.2020.117046 for details.
    """
    def __init__(self, W: Tensor, alpha: Tensor, D: Tensor, b: float | Tensor = 20/3):
        super().__init__()
        self.W = nn.Parameter(W, requires_grad=False)
        self.alpha = nn.Parameter(alpha.flatten(), requires_grad=False)
        self.D = nn.Parameter(D.flatten(), requires_grad=False)
        self.b = nn.Parameter(torch.tensor(b), requires_grad=False)
        self.n = W.shape[0]
    def forward(self, x):
        psix = (torch.sqrt(self.alpha ** 2 + (self.b * x + 0.5) ** 2) -
                torch.sqrt(self.alpha ** 2 + (self.b * x - 0.5) ** 2))
        return psix @ self.W.T - self.D * x
    def get_dim(self):
        return self.n


# %% Functions to generate test linear systems

def eig2real(eig_real: Tensor, eig_imag: Tensor | None = None) -> Tensor:
    """Convert complex conjugate eigenvalues to a real matrix.
    
    For simplicity, we assume the complex eigenvalues are in position 0, 2, 4, ...
    and their conjugates in position 1, 3, 5, ...
    """
    if eig_imag is None:
        return torch.diag(eig_real)
    
    assert eig_real.shape == eig_imag.shape, 'Real and imaginary parts must have the same shape!'
    nComplex = len(torch.where(eig_imag != 0)[0])
    assert (
        nComplex % 2 == 0 and
        torch.allclose(eig_imag[:nComplex:2], -eig_imag[1:nComplex:2]) and
        torch.allclose(eig_real[:nComplex:2], eig_real[1:nComplex:2])
    ), 'Complex eigenvalues must be conjugate pairs and listed first!'

    A = torch.diag(eig_real)
    for i in range(0, nComplex, 2):
        A[i, i + 1] = eig_imag[i]
        A[i + 1, i] = eig_imag[i + 1]
    return A

def get_good_cond_matrix(n: int, ortho: bool = False, orient: bool = False,
                         volume: bool = False, dvc: str|torch.device = 'cpu') -> Tensor:
    """Generate a `n`-dimensional random matrix with good condition number.
    
    Additionally:
        - `ortho`: whether to make it orthogonal.
        - `orient`: whether to make it orientation-preserving (i.e., det > 0).
        - `volume`: whether to make it volume-preserving (i.e., |det| = 1).
        - `dvc`: device to put the matrix on.
    """
    thres = n * 3
    for _ in range(100):
        A = torch.randn(n, n, device=dvc)
        if torch.linalg.cond(A) < thres:
            if ortho:
                A = torch.linalg.qr(A)[0]
            detA = torch.linalg.det(A)
            if orient:
                A[-1, :] *= torch.sign(detA)
            if volume and not ortho:
                A[-1, :] /= torch.abs(detA)
            return A
    raise RuntimeError('Cannot find a matrix with good condition number!')

def get_matrix_sgnvec(A: Tensor) -> tuple[Sequence[int], Sequence[int]]:
    """Get the sign vectors of the eigenvalues of a matrix."""
    eps = 1e-6
    eigs = torch.linalg.eigvals(A)
    is_real = torch.abs(eigs.imag) < eps
    is_complex = torch.abs(eigs.imag) >= eps
    is_positive = eigs.real > eps
    is_negative = eigs.real < -eps
    is_zero = torch.abs(eigs.real) <= eps
    sgn_real = [
        torch.sum(torch.logical_and(is_real, is_positive)).item(),
        torch.sum(torch.logical_and(is_real, is_negative)).item(),
        torch.sum(torch.logical_and(is_real, is_zero)).item()
    ]
    sgn_complex = [
        torch.sum(torch.logical_and(is_complex, is_positive)).item(),
        torch.sum(torch.logical_and(is_complex, is_negative)).item(),
        torch.sum(torch.logical_and(is_complex, is_zero)).item()
    ]
    return sgn_real, sgn_complex

def get_sgnvec_matrix(n: int = 0, sgn_real: Sequence[int] = [0, 0, 0],
        sgn_complex: Sequence[int] = [0, 0, 0], dvc: str|torch.device = 'cpu'
        ) -> Tensor:
    """Generate a square matrix with specified eigenvalue signs.

    Args:
        n: Dimension of the state space.
        sgn_real: Three-element vector, number of **REAL** eigenvalues
            being positive, negative, and zeros, respectively.
        sgn_complex: Three-element vector, number of **COMPLEX** eigenvalues
            having positive, negative, and zero **real parts**, respectively.
            All should be even numbers.
        dvc: Device to put the matrix on.
    
    Returns:
        A1: A matrix with the specified eigenvalue signs.
    
    Examples:
        - n*n matrix without requirements on the eigenvalues:
            A1 = get_similar_LTIs(n)
        - 6*6 matrix with one eigenvalue being real positive,
        one negative real, two being zeros, and two on left half plane:
            A1 = get_similar_LTIs(6, [1, 1, 2], [0, 2, 0])
    """
    if isinstance(sgn_real, torch.Tensor):
        sgn_real = [int(curr) for curr in sgn_real.tolist()]
    if isinstance(sgn_complex, torch.Tensor):
        sgn_complex = [int(curr) for curr in sgn_complex.tolist()]
    assert len(sgn_real) == 3 and len(sgn_complex) == 3, 'Must provide 3-element sign vectors!'
    n_real, n_complex = sum(sgn_real), sum(sgn_complex)
    if n_real + n_complex == 0:
        if n == 0:
            raise ValueError('Must provide either n or sign vectors!')
        else:
            A1 = get_good_cond_matrix(n)
    else:
        if n != 0:
            assert n == n_real + n_complex
        else:
            n = n_real + n_complex
        # Real eigenvalues
        eig_real = torch.cat([
            torch.rand(sgn_real[0]),
            -torch.rand(sgn_real[1]),
            torch.zeros(sgn_real[2])
        ])
        # Complex eigenvalues
        eig_complex_real = torch.cat([
            torch.rand(sgn_complex[0]),
            -torch.rand(sgn_complex[1]),
            torch.zeros(sgn_complex[2])
        ])
        eig_complex_imag = torch.rand(n_complex)
        # Enforce conjugacy
        eig_complex_real[1::2] = eig_complex_real[::2]
        eig_complex_imag[1::2] = -eig_complex_imag[::2]
        # Combine
        eig_all_real = torch.cat([eig_complex_real, eig_real])
        eig_all_imag = torch.cat([eig_complex_imag, torch.zeros_like(eig_real)])
        A1 = eig2real(eig_all_real, eig_all_imag)

    # Do an orthogonal transformation on A1
    H = get_good_cond_matrix(n, ortho=True)
    A1 = H @ torch.linalg.solve(H.T, A1.T).T
    A1 = A1.to(dvc)
    return A1

def get_similar_LTIs(n: int = 0, sgn_real: Sequence[int] = [0, 0, 0],
        sgn_complex: Sequence[int] = [0, 0, 0], dvc: str|torch.device = 'cpu',
        **kwargs) -> tuple[LinearAutonomous, LinearAutonomous, Tensor]:
    """Generate two similar linear time-invariant systems.

    Args:
        n, sgn_real, sgn_complex, dvc: see `get_sgnvec_matrix`.
        **kwargs: passed to `get_good_cond_matrix` for the transformation
            (ortho, orient, volume)
    
    Returns:
        A1, A2: Two similar linear autonomous systems.
        H: The similarity transformation matrix. A2 = H @ A1 @ inv(H).
    """
    A1 = get_sgnvec_matrix(n, sgn_real, sgn_complex, dvc=dvc)
    H = get_good_cond_matrix(n, dvc=dvc, **kwargs)
    A2 = H @ torch.linalg.solve(H.T, A1.T).T
    return LinearAutonomous(A1), LinearAutonomous(A2), H


# %% Functions to generate test RNNs

def get_similar_RNNs(N : int = 16, K : int = 2, dvc : str|torch.device = 'cpu',
        **kwargs) -> tuple[RNN, LinearTransformed, Tensor]:
    """Generate an RNN and its diffeomorphic version.

    Args:
        N: Dimension of the state space.
        K: Rank of the low-rank component of the connectivity.
        dvc: Device to put the matrices on.
        **kwargs: passed to `get_good_cond_matrix` for the transformation
            (ortho, orient, volume)
    
    Returns:
        f1: an RNN with random plus low-rank connectivity J + mn^T.
        f2: f1 after a linear coordinate transformation.
        H: an invertible matrix. f2(x) = H @ f1(H^{-1} @ x).
    """
    J = torch.randn(N, N) / torch.sqrt(torch.Tensor([N])) * 0.9
    m = torch.randn(N, K)
    n = torch.randn(N, K) / N
    W = J + m @ n.T
    f1 = RNN(W.to(dvc))
    H = get_good_cond_matrix(N, dvc=dvc, **kwargs)
    f2 = LinearTransformed(f1, H)
    return f1, f2, H


# %% Functions to generate test GRUs

def get_all_GRUs(f : str = 'GRU2D.csv') -> list[cGRU]:
    """load GRU parameters from a csv file
    
    Note: in the supplementary figures of the paper, the system ix
    and x were plotted in the wrong order. Also, we cannot replicate
    system xxxiv. We doubt that the first four parameters should be 
    (2 0 0 2) instead of (1 0 0 1) accroding to its similarity with
    system xxxvi, so we change it. Note that system xxxiv is undergoing
    bifurcation and will be excluded from our further analysis anyway.
    """
    import pandas as pd
    df = pd.read_csv(f)
    Uh = torch.Tensor(df[['Uh11', 'Uh12', 'Uh21', 'Uh22']].values).reshape(36, 2, 2)
    Ur = torch.Tensor(df[['Ur11', 'Ur12', 'Ur21', 'Ur22']].values).reshape(36, 2, 2)
    bh = torch.Tensor(df[['bh1', 'bh2']].values)
    br = torch.Tensor(df[['br1', 'br2']].values)
    return [cGRU(Uh[i], Ur[i], bh[i], br[i]) for i in range(len(Uh))]


# %% Functions to generate test MINDy models

def get_all_MINDys(f : str = 'data/MINDy100.mat', n : int = 0) -> list[MINDy]:
    """load MINDy parameters from a mat file

    The models came from the original MINDy paper but for 100 instead of 400 nodes.
    The data file is a (53 subjects, 2 sessions) cell array, each containing a
    structure with fields 'W', 'alpha', 'D'. We will return a 2D numpy array of
    MINDy models.
    """
    allMdl = loadmat(f)['allMdl']
    sz = allMdl.shape
    allMdl = allMdl.flatten()
    allMdl = [MINDy(W=torch.tensor(mdl['W'][0, 0], dtype=torch.float32),
                    alpha=torch.tensor(mdl['alpha'][0, 0], dtype=torch.float32),
                    D=torch.tensor(mdl['D'][0, 0], dtype=torch.float32)) for mdl in allMdl]
    allMdl = np.array(allMdl).reshape(sz)
    if n > 0:
        allMdl = allMdl[:n]
    return allMdl


# %% Some tests

if __name__ == '__main__':
    for _ in range(10):
        get_good_cond_matrix(5)
        get_good_cond_matrix(20)
        get_good_cond_matrix(200)
    for _ in range(10):
        eig_real = torch.randn(15)
        eig_imag = torch.cat([torch.randn(14), torch.zeros(1)])
        eig_real[1:-1:2], eig_imag[1:-1:2] = eig_real[:-1:2], -eig_imag[:-1:2]
        res = torch.linalg.eigvals(eig2real(eig_real, eig_imag))
        assert torch.allclose(torch.real(res).sort()[0], eig_real.sort()[0]) and \
            torch.allclose(torch.imag(res).sort()[0], eig_imag.sort()[0])
    for _ in range(10):
        A1, A2, H = get_similar_LTIs(6, [1, 1, 2], [0, 2, 0])
        print('Expecting one positive, one negative, two zeros, and two on left half plane')
        print(A1.A)
        print(torch.linalg.eigvals(A1.A))
        print(A2.A)
        print(torch.linalg.eigvals(A2.A))
    