import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from DFORM import get_topo_sim
from example_systems import get_good_cond_matrix, get_matrix_sgnvec, get_sgnvec_matrix, LinearAutonomous

def test_sgn_diff(N=16, nSgnVec=5, sys_per_sgn=1, only_real=True, non_zero=True, dvc='cpu', **kwargs):
    """Calculate the similarity between some N-dimensional systems.
    
    Inputs:
        N: dimension of the systems
        nSgnVec: use this many groups of systems, each with a different set of
            signs for the eigenvalues. (nSgnVec - 1) should divide N.
        sys_per_sgn: number of systems per group of systems
    
    Ouput:
        sims: a (nSgnVec, nSgnVec, sys_per_sgn) Tensor. The first two
            dimensions are the indices of the groups of systems. The third
            dimension is the index of the pair of systems being compared.
    
    Note: for systems from different groups, we compare system k from group i
    with system k from group j. For systems from the same group, we compare
    system 0 with system 1 to sys_per_sgn - 1, and then system 1 with system 2.
    """
    assert N % (nSgnVec - 1) == 0, 'nSgnVec - 1 should divide N.'
    assert non_zero, 'Have not implemented zero eigenvalues yet.'
    sgn_total = torch.stack([
        torch.linspace(0, N, nSgnVec, dtype=int),
        torch.linspace(N, 0, nSgnVec, dtype=int),
        torch.zeros(nSgnVec, dtype=int)
        ], dim=1)
    sims = torch.full((nSgnVec, nSgnVec, sys_per_sgn), float('nan'))
    for i in range(nSgnVec):
        for j in range(nSgnVec):
            if i > j:
                sims[i, j, :] = sims[j, i, :]
            else:
                for k in range(sys_per_sgn):
                    sgn_complex = torch.zeros((2, 3))
                    if not only_real:
                        for l in range(3):
                            sgn_complex[0, l] = torch.randint(sgn_total[i, l].item() // 2 + 1, (1,)) * 2
                            sgn_complex[1, l] = torch.randint(sgn_total[j, l].item() // 2 + 1, (1,)) * 2
                    sgn_real = sgn_total[[i, j], :] - sgn_complex
                    for l in range(2):
                        print(f'Group {i} vs {j}, comparison {k}. Sign vector for f{l + 1} (real +/-/0, complex +/-/0):')
                        print(torch.cat([sgn_real[l], sgn_complex[l]], dim=0))
                    f1 = LinearAutonomous(get_sgnvec_matrix(N, sgn_real[0], sgn_complex[0], dvc=dvc))
                    f2 = LinearAutonomous(get_sgnvec_matrix(N, sgn_real[1], sgn_complex[1], dvc=dvc))
                    sims[i, j, k] = get_topo_sim(f1, f2, N, **kwargs)[0]
    return sims

def test_equiv_linear(N=16, dvc='cpu', **kwargs):
    """Test the similarity between several types of topologically equivalent systems.
    
    We will compare a random matrix A with the following matrices:
        - HAH^{-1}, where H is an orthogonal matrix
        - HAH^{-1}, where H is an invertible matrix (not necessarily orthogonal)
        - a matrix with the same number of eigenvalues as A on the positive real axis,
            negative real axis, zero, and right/left half of the complex plane.
        - a matrix with the same number of eigenvalues as A on the right/left half of
            the complex plane (regardless of real or complex), and on the imaginary axis.
    
    The return value is a (4,) Tensor corresponding to the four comparisons above.
    """
    A = get_good_cond_matrix(N)
    fA = LinearAutonomous(A)

    H0 = get_good_cond_matrix(N, ortho=True)
    f0 = LinearAutonomous(H0 @ torch.linalg.solve(H0.T, A.T).T)

    H1 = get_good_cond_matrix(N)
    f1 = LinearAutonomous(H1 @ torch.linalg.solve(H1.T, A.T).T)

    sgn_real, sgn_complex = get_matrix_sgnvec(A)
    print('sgn_real:', sgn_real)
    print('sgn_complex:', sgn_complex)
    f2 = LinearAutonomous(get_sgnvec_matrix(N, sgn_real=sgn_real, sgn_complex=sgn_complex))

    sgn_total = [a + b for a, b in zip(sgn_real, sgn_complex)]
    conj_pairs = [torch.randint(n // 2 + 1, (1,)).item() for n in sgn_total]
    new_sgn_complex = [2 * a for a in conj_pairs]
    new_sgn_real = [a - b for a, b in zip(sgn_total, new_sgn_complex)]
    print('new_sgn_real:', new_sgn_real)
    print('new_sgn_complex:', new_sgn_complex)
    f3 = LinearAutonomous(get_sgnvec_matrix(N, sgn_real=new_sgn_real, sgn_complex=new_sgn_complex))

    # Move to device
    fA.to(dvc)
    f0.to(dvc)
    f1.to(dvc)
    f2.to(dvc)
    f3.to(dvc)

    return torch.tensor([get_topo_sim(fA, f, N, **kwargs)[0] for f in (f0, f1, f2, f3)])