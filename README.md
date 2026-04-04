# DFORM: Diffeomorphic vector field alignment network

**Note: This repo is NOT actively maintained!**

The DFORM method has been updated. Please refer to the repo [DFORM_stable](https://github.com/rq-Chen/DFORM_stable) for a more modern implementation of DFORM. The new method is described in:

Chen, R., Vedovati, G., Braver, T., & Ching, S. (2025). Comparing Dynamical Models Through Diffeomorphic Vector Field Alignment (arXiv:2512.18566). arXiv. https://doi.org/10.48550/arXiv.2512.18566

---

This repository contains the implementation of DFORM, a neural network architecture to learn diffeomorphic transformations between two dynamical systems. The method is described in the paper:

Chen, R., Vedovati, G., Braver, T., & Ching, S. (2024). DFORM: Diffeomorphic vector field alignment for assessing dynamics across learned models (No. arXiv:2402.09735). arXiv. http://arxiv.org/abs/2402.09735


## Outline

The model architecture is defined in `DFORM.py`. Usually one can import the `Training` and `Testing` functions from it to train the DFORM between two systems.

`example_systems.py` defines some example dynamical systems. `visualizations.py` defines some functions to visualize vector fields: `PlotField`, `PlotVec`, `PlotTraj` and `PlotDFORM`.

## DFORM architecture

This architecture is based on [invertible residual network](https://proceedings.mlr.press/v97/behrmann19a.html). Simply speaking, the residual ("bottleneck") blocks of this network is constrained to have a Lipschitz constant smaller than one, such that the network will be a bijective function.

Here we use a small ResNet with fully connected instead of convolutional layers ("iResNet"). The residual layer structure is similar to that used in [EDSR](https://arxiv.org/abs/1707.02921v1):

ResNet: x_i -> FC -> BatchNorm -> ReLU -> FC -> BatchNorm -> Adding x_i -> ReLU -> x_{i + 1}

iResNet: x_i -> FC -> ReLU (-> FC -> ReLU) -> FC -> Adding x_i -> x_{i + 1}

We cannot use ReLU either directly before or after addition. If we use it before it will only add non-negative values and if used after it will destroy bijectivity. Also, the input and output has to have the same dimension for the fixed point theorem to work.

**Numerical inverse:** Starting from $x^0 = y$, we iterate $x^{i + 1} = y - \text{residual}(x^i)$ until $x^i$ converges. Here $\text{residual}$ refer to the residual/bottleneck block, i.e., FC-ReLU-FC without adding back the input. Note that this method is valid only after controling the Lipschitz constant of the residual function.

## Training

Denote the data as $x$, the iResNet as a function $h$, the two dynamic systems as $f$ and $g$, then the training goal is to minimize $||\frac{\partial h}{\partial x}f(x) - g(h(x))||^2$, optionally after normalizing the length of the first and second term (`warpTime=True`).

### Ensuring Lipschitz continuity

We use the same method as [this paper](https://link.springer.com/article/10.1007/s10994-020-05929-w), scaling the p-norm of the weight matrices. However, we found that in many cases the network was already Lipschitz even without this step (the numerical inverse worked), and the network trained more easily without this step. Therefore, by default this scaling step is not included.

### Training a Bidirectional DFORM transformation

The idea is to train a diffeomorphism and its inverse together, each approximated by a bijective residual network. Denoting the original systems as $x' = f(x)$ and $y' = g(y)$, we want to find a diffeomorphism $\phi$ and its inverse $\psi$. The pseudo code is as follows:

```matlab
function [phi, psi] = Training(f, g, n_batch)
    phi = iResNet()
    psi = iResNet()
    for i = 1:n_batch
        % Sample from f(x)'s phase space
        x = sample(f)
        % Lie derivative loss
        phix = phi(x)
        JphiFx = Jacobian(phi, x) * f(x)
        Jloss = MSE(JphiFx, g(phix))
        % Inverse approximation loss
        InvLoss = MSE(psi(phix), x)
        % Update
        loss = Jloss + InvLoss
        Update(phi, psi, loss)

        % Sample from g(x)'s phase space
        y = sample(g)
        % Lie derivative loss
        psiy = psi(y)
        JpsiGy = Jacobian(psi, y) * g(y)
        Jloss = MSE(JpsiGy, f(psiy))
        % Inverse approximation loss
        InvLoss = MSE(phi(psiy), y)
        % Update
        loss = Jloss + InvLoss
        Update(phi, psi, loss)
    end
end
```
