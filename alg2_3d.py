# vafp_jko_pic_1d3v.py
# Particle-in-cell JKO step for VAFP in 1D x, 3D v with periodic x in [XL, XR).
#
# Changes from 1D1V version:
#   - Velocity is v = (v1, v2, v3) in R^3
#   - x-update uses v1 only: x^{n+1} = x^n + v1^n dt
#   - Poisson is still 1D in x, so E acts only on v1
#   - Neural control u_theta outputs a 3-vector u in R^3
#   - log|det ∇_v T| approximated by dt * div_v u = dt * sum_i ∂u_i/∂v_i
#   - Initial condition is bimodal in v1 around ±1.5 with std 0.1,
#     and Gaussian in v2,v3 with std 0.1; spatial marginal rho0(x) as specified
#   - Phase-space plots show (x, v1)

import math, os
import numpy as np
import torch
import torch.nn as nn
import torch.fft as tfft
import matplotlib.pyplot as plt

# ----------------------------
# Plot styling
# ----------------------------
plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "figure.titlesize": 20,
})

# ----------------------------
# Global dtype + device
# ----------------------------
torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Simulation parameters
# ----------------------------
L = 2.0 * math.pi
XL = 0.0
XR = 4.0 * L  # equals 8π
T0 = 1.0

betas = [10.0, 0.005]
# betas = [10.0]

Nx = 128
dx = (XR - XL) / Nx
x_grid = torch.linspace(XL + 0.5 * dx, XR - 0.5 * dx, Nx, device=device)

# Fourier frequencies for Poisson in 1D x
k_ang = 2.0 * math.pi * torch.fft.fftfreq(Nx, d=dx).to(device)
k2 = k_ang * k_ang
mask_k = k2 != 0.0

# Time stepping
dt = 0.02
nsteps = int(4.0 / dt)

# Particles
Np = 50000
omega = 1.0 / Np  # with deposit_rho normalization, mean(rho)=1 if particles fill domain uniformly
v_clip = 6.0

# Phase-space plotting (x, v1)
Nv_hist = 1024
Vmax = 1.0

# Optimization
opt_steps_per_dt = 50
lr = 1e-3

# Penalty weights (kept from your script)
pen_det = 10.0
pen_push = 10.0

# Velocity std for all components
sigma_v = 0.1

# ----------------------------
# Periodic wrap for x to [XL, XR)
# ----------------------------
def wrap_x(x):
    Lbox = XR - XL
    return XL + (x - XL) % Lbox

# ----------------------------
# Initial distribution
# rho0(x) = sqrt(2π) (2 + 0.01 cos(2π x))
# v1: mixture of N(±1.5, sigma_v^2), v2,v3: N(0, sigma_v^2)
# f0(x,v) normalized so that ∫ f0(x,v) dv = rho0(x)
# ----------------------------
def rho0(x):
    return math.sqrt(2.0 * math.pi) * (2.0 + 0.01 * torch.cos(2.0 * math.pi * x))

def f0(x, v):
    """
    x: (Np,)
    v: (Np, 3)
    """
    sigma = sigma_v
    v1 = v[:, 0]
    v2 = v[:, 1]
    v3 = v[:, 2]

    term1 = torch.exp(- (v1 - 1.5) ** 2 / (2.0 * sigma ** 2))
    term2 = torch.exp(- (v1 + 1.5) ** 2 / (2.0 * sigma ** 2))
    transverse = torch.exp(- (v2 ** 2 + v3 ** 2) / (2.0 * sigma ** 2))

    # C = 2 * (sqrt(2π) sigma)^3 so that integral over v equals rho0(x)
    C = 2.0 * (math.sqrt(2.0 * math.pi) * sigma) ** 3
    return rho0(x) * (term1 + term2) * transverse / C

# ----------------------------
# Sample initial particles (x, v in R^3)
# Positions: categorical over grid with probs ∝ rho0(x_i), then uniform jitter in cell
# Velocities: v1 from mixture N(±1.5, sigma^2), v2,v3 from N(0, sigma^2)
# ----------------------------
def sample_initial_particles(Np, *, use_velocity_mixture=True):
    with torch.no_grad():
        rho_vals = rho0(x_grid)
        probs = torch.clamp(rho_vals, min=0.0)
        s = probs.sum()
        if s <= 0:
            raise ValueError("rho0 returned nonpositive mass on the grid.")
        probs = probs / s

        idx = torch.multinomial(probs, Np, replacement=True)
        jitter = (torch.rand(Np, device=device) - 0.5) * dx
        xpart = wrap_x(x_grid[idx] + jitter)

        vpart = sigma_v * torch.randn(Np, 3, device=device)
        if use_velocity_mixture:
            signs = torch.where(
                torch.rand(Np, device=device) < 0.5,
                torch.tensor(0.3, device=device, dtype=torch.get_default_dtype()),
                torch.tensor(-0.3, device=device, dtype=torch.get_default_dtype()),
            )
            vpart[:, 0] = sigma_v * torch.randn(Np, device=device) + signs

        return xpart, vpart

# ----------------------------
# CIC deposit and interpolation in x
# ----------------------------
def deposit_rho(xp):
    # rho_h = (1/dx) sum_p omega S(x_h - x_p)
    xi = (xp - (XL + 0.5 * dx)) / dx
    i0 = torch.floor(xi).to(torch.long)
    frac = xi - i0
    i0_mod = i0 % Nx
    i1_mod = (i0 + 1) % Nx
    w0 = (1.0 - frac).clamp(0.0, 1.0)
    w1 = 1.0 - w0

    rho = torch.zeros(Nx, device=device)
    rho.index_add_(0, i0_mod, omega * w0)
    rho.index_add_(0, i1_mod, omega * w1)
    rho = rho / dx
    return rho

def interp_to_particles(xp, grid_vals):
    xi = (xp - (XL + 0.5 * dx)) / dx
    i0 = torch.floor(xi).to(torch.long)
    frac = xi - i0
    i0_mod = i0 % Nx
    i1_mod = (i0 + 1) % Nx
    w0 = (1.0 - frac).clamp(0.0, 1.0)
    w1 = 1.0 - w0
    return w0 * grid_vals[i0_mod] + w1 * grid_vals[i1_mod]

# ----------------------------
# Solve Poisson: -phi_xx = rho - 1 (periodic), E = -phi_x
# Fourier:
#   k^2 phi_hat = rho_hat  (k != 0), E_hat = -i k phi_hat
# ----------------------------
def solve_field_periodic(rho):
    rhs = rho - 1.0
    rho_hat = tfft.fft(rhs)
    phi_hat = torch.zeros_like(rho_hat)
    phi_hat[mask_k] = rho_hat[mask_k] / k2[mask_k]
    E_hat = -1j * k_ang * phi_hat
    phi = torch.real(tfft.ifft(phi_hat))
    E = torch.real(tfft.ifft(E_hat))
    return phi, E

# ----------------------------
# Neural field u_theta(x, v) in R^3
# Input features: [cos(·), sin(·), v1, v2, v3]
# ----------------------------
class UTheta(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 3)
        )

    def forward(self, x, v):
        z = torch.stack(
            [torch.cos(L * x / XR), torch.sin(L * x / XR), v[:, 0], v[:, 1], v[:, 2]],
            dim=-1
        )
        return self.net(z)

# ----------------------------
# log|det ∇_v T| approximation via divergence
# logdet ≈ dt * div_v u = dt * sum_i ∂u_i/∂v_i
# ----------------------------
def logdet_from_divergence(u_vals, v_in):
    """
    u_vals: (Np, 3), v_in: (Np, 3) with requires_grad_(True)
    returns: (Np,)
    """
    div = 0.0
    for i in range(3):
        gi = torch.autograd.grad(
            outputs=u_vals[:, i].sum(),
            inputs=v_in,
            create_graph=True,
            retain_graph=True,
            allow_unused=False
        )[0]  # (Np, 3)
        div = div + gi[:, i]
    return dt * div

# ----------------------------
# Phase-space histogram for plotting (x, v1)
# ----------------------------
def phase_space_hist(xp, v1p):
    v_edges = torch.linspace(-Vmax, Vmax, Nv_hist + 1, device=device)
    v_idx = torch.bucketize(v1p.clamp(-Vmax, Vmax - 1e-12), v_edges) - 1
    v_idx = v_idx.clamp(0, Nv_hist - 1)

    xi = (xp - (XL + 0.5 * dx)) / dx
    i0 = torch.floor(xi).to(torch.long) % Nx

    H = torch.zeros((Nx, Nv_hist), device=device)
    lin_idx = i0 * Nv_hist + v_idx
    H.view(-1).index_add_(0, lin_idx, omega * torch.ones_like(xp))
    dv = (2.0 * Vmax) / Nv_hist
    H = H / (dx * dv)
    return H

# ----------------------------
# Energies
# ----------------------------
def field_energy(E):
    return torch.sum(E * E) * dx

def kinetic_energy(v, weights=None):
    v2 = (v * v).sum(dim=1)  # |v|^2
    if weights is None:
        return 0.5 * v2.mean()
    return 0.5 * (v2 * weights).sum()

# ----------------------------
# One JKO step optimizer at fixed beta
# ----------------------------
def jko_step(u_model, opt, x_n, v_n, f_n, beta):
    x_n = x_n.detach()
    v_n = v_n.detach()

    x_in = x_n.clone().detach().requires_grad_(False)
    v_in = v_n.clone().detach().requires_grad_(True)  # for div_v u

    # 1) x^{n+1} = x^n + v1^n dt (only v1 advects x)
    x_np1 = wrap_x(x_n + v_in[:, 0] * dt)

    # 2) rho^{n+1} from x^{n+1}, then Poisson, then E on particles
    rho_np1 = deposit_rho(x_np1.detach())
    _, E_np1_grid = solve_field_periodic(rho_np1)
    E_p_np1 = interp_to_particles(x_np1.detach(), E_np1_grid)  # (Np,)

    # 3) u_theta and v-update: v^{n+1} = v^n + dt u + dt (E,0,0)
    u_vals = u_model(x_in, v_in)  # (Np, 3)
    v_np1 = v_in + u_vals * dt
    v_np1[:, 0] = v_np1[:, 0] + E_p_np1 * dt

    # 4) det and pushforward
    logdet = logdet_from_divergence(u_vals, v_in)  # (Np,)
    det_abs = torch.exp(logdet)
    f_np1 = f_n / det_abs.clamp(min=1e-8)

    # 5) objective terms
    J_control = 0.5 * dt * torch.mean((u_vals * u_vals).sum(dim=1))

    # particle part uses |v|^2
    J_part = beta * torch.mean(0.5 * (v_np1 * v_np1).sum(dim=1) + T0 * torch.log(f_np1.clamp(min=1e-12)))

    J_field = field_energy(E_np1_grid)

    # stabilizers (kept as in your code)
    det_residual = logdet - logdet.detach()
    P_det = pen_det * torch.mean(det_residual * det_residual)

    push_res = det_abs * f_np1 - f_n
    P_push = pen_push * torch.mean(push_res * push_res)

    J = J_control + J_part + J_field + P_det + P_push

    opt.zero_grad(set_to_none=True)
    J.backward()
    opt.step()

    # Commit step with current u_theta
    x_np1 = wrap_x(x_n + v_n[:, 0] * dt)
    rho_np1 = deposit_rho(x_np1)
    _, E_np1_grid = solve_field_periodic(rho_np1)
    E_p_np1 = interp_to_particles(x_np1, E_np1_grid)

    u_vals_final = u_model(x_n, v_n)
    v_np1 = v_n + u_vals_final * dt
    v_np1[:, 0] = v_np1[:, 0] + E_p_np1 * dt

    # update f with current logdet (recompute with grad)
    v_in2 = v_n.clone().detach().requires_grad_(True)
    u_vals2 = u_model(x_n, v_in2)
    logdet2 = logdet_from_divergence(u_vals2, v_in2).detach()
    f_np1 = f_n / torch.exp(logdet2).clamp(min=1e-8)

    return x_np1.detach(), v_np1.detach(), f_np1.detach(), E_np1_grid.detach(), float(J.item())

# ----------------------------
# Run a full simulation for a given beta
# ----------------------------
def run_case(beta, outdir):
    os.makedirs(outdir, exist_ok=True)

    # 0) sample initial particles
    x, v = sample_initial_particles(Np, use_velocity_mixture=True)
    x = x.to(device)
    v = v.to(device)

    # 1) plot initial spatial density: empirical vs target rho0 (scaled for overlay)
    with torch.no_grad():
        rho0_grid = rho0(x_grid).to(device)
        rho_emp = deposit_rho(x)
        s_emp = rho_emp.sum()
        s_tar = rho0_grid.sum().clamp_min(1e-16)
        rho0_scaled = rho0_grid * (s_emp / s_tar)

    plt.figure(figsize=(7, 3.5))
    plt.plot(x_grid.detach().cpu().numpy(), rho0_scaled.detach().cpu().numpy(), lw=2, label=r"target $\rho_0$ (scaled)")
    plt.plot(x_grid.detach().cpu().numpy(), rho_emp.detach().cpu().numpy(), lw=1.5, linestyle="--", label=r"empirical from particles")
    plt.xlabel("x")
    plt.ylabel(r"$\rho(x)$")
    plt.title("Initial spatial density at t=0")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "rho_init_t00000.png"), dpi=200)
    plt.close()

    # 2) save t=0 phase-space scatter in (x, v1)
    plt.figure(figsize=(6, 6))
    plt.scatter(x.detach().cpu().numpy(), v[:, 0].detach().cpu().numpy(), marker='.', alpha=1, s=0.3)
    plt.ylim([-Vmax, Vmax])
    plt.xlabel("x")
    plt.ylabel("v1")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "f_phase_t00000.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # 3) initialize particle density values
    with torch.no_grad():
        f_n = f0(x, v)

    # 4) model and optimizer
    u_model = UTheta(hidden=32).to(device)
    opt = torch.optim.Adam(u_model.parameters(), lr=lr)

    times = []
    field_energies = []
    kinetic_energies = []
    total_energies = []

    # 5) time stepping
    for n in range(nsteps):
        for _ in range(opt_steps_per_dt):
            x, v, f_n, E_grid, Jval = jko_step(u_model, opt, x, v, f_n, beta)

        # diagnostics
        rho_now = deposit_rho(x)
        _, E_grid = solve_field_periodic(rho_now)

        fe = field_energy(E_grid).item()
        ke = kinetic_energy(v).item()
        te = ke + fe

        field_energies.append(fe)
        kinetic_energies.append(ke)
        total_energies.append(te)
        times.append(n * dt)

        print(
            f"[beta={beta:.3f}] step {n}/{nsteps-1}  "
            f"J≈{Jval:.6e}  Field≈{fe:.6e}  KE≈{ke:.6e}  TE≈{te:.6e}"
        )

        # save phase-space scatter (x, v1)
        plt.figure(figsize=(6, 6))
        plt.scatter(x.detach().cpu().numpy(), v[:, 0].detach().cpu().numpy(), marker='.', alpha=1, s=0.3)
        plt.ylim([-Vmax, Vmax])
        plt.xlabel("x")
        plt.ylabel("v1")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"f_phase_t{n+1:05d}.png"), dpi=200, bbox_inches='tight')
        plt.close()

    # field energy figure
    plt.figure()
    plt.plot(times, field_energies, lw=2)
    plt.xlabel("time")
    plt.ylabel(r"$\int |E|^2\,dx$")
    plt.yscale("log")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"field_energy_beta_{beta:.3f}.png"), dpi=200)
    plt.close()

    # energies together
    plt.figure()
    plt.plot(times, kinetic_energies, label="kinetic", lw=2, alpha=0.7)
    plt.plot(times, field_energies, label="field", lw=2, alpha=0.7)
    plt.plot(times, total_energies, label="total", lw=2, alpha=0.7)
    plt.xlabel("time")
    plt.ylabel("energy")
    plt.yscale("log")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"energies_all_beta_{beta:.3f}.png"), dpi=200)
    plt.close()

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    print(f"Using device: {device}")
    for beta in betas:
        outdir = f"out_3d_beta_{beta:.3f}".replace(".", "p")
        run_case(beta, outdir)
    print("Done.")
