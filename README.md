# Deep Kinetic JKO Schemes for Vlasov-Fokker-Planck Equations

This repository contains the official PyTorch implementation of the algorithms presented in the paper **"Deep Kinetic JKO schemes for Vlasov-Fokker-Planck Equations"** by Wonjun Lee, Li Wang, and Wuchen Li.

## Overview

This repository introduces a deep neural network-based numerical method for solving kinetic Fokker-Planck equations, covering both linear and nonlinear cases. Exploiting the conservative-dissipative structure of Vlasov-type equations, the method formulates a class of generalized minimizing movement schemes as iterative constrained minimization problems. This yields a kinetic analog of the classical Jordan-Kinderlehrer-Otto (JKO) scheme for Wasserstein gradient flows. 

Each step of the kinetic JKO iteration is computed using a particle-based approximation where the velocity field is parameterized by deep neural networks. The algorithm functions as a kinetic-oriented neural ordinary differential equation (Neural ODE), effectively representing high-dimensional kinetic dynamics while strictly preserving the underlying PDE's variational and structural properties.

## Repository Structure

The code is divided into two main algorithms solving different physical systems across various dimensions:

### Algorithm 1: Linear Vlasov-Fokker-Planck Equation
Focuses on the linear case with an external confining potential. Computes JKO steps using neural network-parameterized velocity fields, tracking KL divergence and MMD^2 to stationary targets.
* **`alg1_1d.py`**: 1D-in-x, 1D-in-v phase space. Unbounded spatial domain.
* **`alg1_3d.py`**: 3D-in-x, 3D-in-v phase space. Unbounded spatial domain.

### Algorithm 2: Nonlinear Vlasov-Poisson-Fokker-Planck (VAFP) System
Implements a Particle-in-Cell (PIC) approach to handle the nonlinear Vlasov-Poisson/Ampère-Fokker-Planck system. Tracks kinetic, field, and total energies, utilizing spectral Poisson solvers.
* **`alg2_1d.py`**: 1D-in-x, 1D-in-v phase space. Periodic spatial domain.
* **`alg2_3d.py`**: 1D-in-x, 3D-in-v phase space. Periodic spatial domain. Note: The Poisson solve remains 1D in $x$, so the electric field primarily acts on $v_1$.

## Dependencies

The scripts are written in Python and rely on PyTorch for tensor operations, neural networks, and automatic differentiation.

* Python 3.8+
* PyTorch (with CUDA support recommended for performance)
* NumPy
* Matplotlib

You can install the required packages via pip:
```bash
pip install torch numpy matplotlib
```

## Usage

Each script is designed to be standalone. You can run them directly from your terminal. Output plots (such as phase-space scatter plots, energy evolution, and KL divergence convergence) will be automatically generated and saved into respective output directories (e.g., `jko_plots`, `jko_plots_3d3v`).

```bash
# Run Algorithm 1 in 1D
python alg1_1d.py

# Run Algorithm 1 in 3D
python alg1_3d.py

# Run Algorithm 2 in 1D
python alg2_1d.py

# Run Algorithm 2 in 3D
python alg2_3d.py
```

## Outputs

Depending on the script executed, the code will output:
* **Convergence metrics:** KL divergence of marginals vs. time.
* **Phase-space dynamics:** Scatter plots showing the evolution of the particle distribution $f(t, x, v)$.
* **Energy tracking:** Line plots showing kinetic, field, and total energy conservation/dissipation over time.
