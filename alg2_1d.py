# vafp_jko_pic_1d1v.py  (fixed Poisson + normalization)
# Particle-in-cell JKO step for VAFP in 1D x, 1D v with periodic x in [0, 2L].
# Fixes:
#   - Spectral Poisson solve: phi_hat = rho_hat / k^2, E_hat = -i k phi_hat
#   - Density normalization: omega = (XR - XL) / Np so mean(rho) = 1
#   - Neutrality check printed each step

import math, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.fft as tfft
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 15,            # base font size
    "axes.labelsize": 15,       # x/y labels
    "axes.titlesize": 15,       # plot titles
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
XR = 4.0 * L  # equals 4π
T0 = 1.0                        # temperature coefficient in entropy term
betas = [10.0, 0.005]             # two cases to run
Nx = 128                        # grid cells in x
Nv_hist = 1024                   # histogram bins in v (for f plotting)
Vmax = 1.5                      # v histogram window [-Vmax, Vmax]
dx = (XR - XL) / Nx
x_grid = torch.linspace(XL + 0.5*dx, XR - 0.5*dx, Nx, device=device)  # cell centers

# Precompute Fourier frequencies for Poisson
k_ang = 2.0 * math.pi * torch.fft.fftfreq(Nx, d=dx).to(device)  # angular frequencies
k2 = k_ang * k_ang
mask_k = k2 != 0.0

# Time stepping
dt = 0.02
nsteps = int(4/0.02)

# Particles
Np = 50000                    # number of particles
omega = 1.0 / Np            # particle weight so that mean(rho)=1
v_clip = 6.0                 # optional safety clip on velocities for histogram stability

# Optimization of u_theta per step
opt_steps_per_dt = 100
lr = 1e-3

# Penalty weights for constraints
pen_det = 10.0                  # penalty on log det vs du/dv * dt
pen_push = 10.0                 # penalty that enforces f^{n+1} = f^n / |det ∇T|

# ----------------------------
# Periodic wrap for x to [XL, XR)
# ----------------------------
def wrap_x(x):
    Lbox = XR - XL
    return XL + (x - XL) % Lbox

# ----------------------------
# Initial distribution f^0(x, v)
# ----------------------------
# ----------------------------
# Initial distribution f^0(x, v) = (1 + α cos(k x)) * (1/√(2π)) e^{-v^2/2}
# with α = 0.01, k = 0.5, and T0 = 1 so the Maxwellian is standard normal
# ----------------------------
alpha = 0.1
k_spatial = 0.2  # this is the k in cos(k x) requested
def rho0(x):
    # mean over x is 1 since average of cos is 0 on a full period
    return 1.0 + alpha * torch.cos(k_spatial * (x-XR/2-10))  # center the cosine
    # return torch.ones_like(x, device=device)  # uniform density for testing

def maxwellian(v, temp=1.0):
    # temperature temp = 1 gives (1/√(2π)) e^{-v^2/2}
    return (1.0 / math.sqrt(2.0 * math.pi * temp)) * torch.exp(-0.5 * (v**2) / temp)

def shifted_maxwellian(v, shift):
    """
    (1/sqrt(2*pi)) * exp(-(v-shift)^2 / 2)
    """
    return (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(
        -0.5 * (v - shift) ** 2
    )


def f0(x, v):
    # T0 already defined above as 1.0 in your script
    return rho0(x) * maxwellian(v, temp=T0)

# def f0(x, v):
#     """
#     Initial distribution f^0(x,v)
#     """
#     m1 = shifted_maxwellian(v, -4)
#     # m2 = shifted_maxwellian(v,  4)

#     return 0.5 * rho0(x) * (m1 + m2)

# ----------------------------
# Sample initial particles (x, v)
# ----------------------------
def sample_initial_particles(Np, *, use_velocity_mixture=True, T0=1.0):
    """
    Draw (x,v) ~ rho0(x) × g(v), on a periodic [XL, XR] grid with centers x_grid.
    - Positions: categorical over cells with probs ∝ rho0(x_i), then uniform jitter within each cell.
    - Velocities: either N(0, T0) or a 50/50 mixture of N(+1.5, 1) and N(-1.5, 1).
    """
    with torch.no_grad():
        # 1) Discrete probabilities over cells (safe normalization)
        rho_vals = rho0(x_grid)                     # shape (Nx,)
        probs = torch.clamp(rho_vals, min=0)        # guard against tiny negatives
        s = probs.sum()
        if s <= 0:
            raise ValueError("rho0 returned nonpositive mass on the grid.")
        probs = probs / s

        # 2) Sample cell indices without CDF drift
        idx = torch.multinomial(probs, Np, replacement=True)

        # 3) Continuous x via within-cell jitter, then wrap to the torus
        jitter = (torch.rand(Np, device=device) - 0.5) * dx
        xpart = wrap_x(x_grid[idx] + jitter)

        # 4) Velocities
        if use_velocity_mixture:
            # Mixture: 0.5*N(+1.5, 1) + 0.5*N(-1.5, 1)
            # signs = torch.where(torch.rand(Np, device=device) < 0.5, 1.5, -1.5)
            signs = torch.where(torch.rand(Np, device=device) < 0.5, 0.3, -0.3)
            vpart = 0.1*torch.randn(Np, device=device) + signs
        else:
            # Single Gaussian with variance T0
            vpart = 0.1 * torch.randn(Np, device=device)

        return xpart, vpart



# ----------------------------
# CIC deposit and interpolation with tent S(z)=max(0,1-|z|/dx)
# ----------------------------
def deposit_rho(xp):
    # ρ_h = (1/Δx) Σ_p ω S(x_h - x_p)
    xi = (xp - (XL + 0.5*dx)) / dx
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
    xi = (xp - (XL + 0.5*dx)) / dx
    i0 = torch.floor(xi).to(torch.long)
    frac = xi - i0
    i0_mod = i0 % Nx
    i1_mod = (i0 + 1) % Nx
    w0 = (1.0 - frac).clamp(0.0, 1.0)
    w1 = 1.0 - w0
    return w0 * grid_vals[i0_mod] + w1 * grid_vals[i1_mod]

# ----------------------------
# Solve Poisson: -φ_xx = ρ - 1, periodic. E = -φ_x.
# Correct Fourier relations:
#   k^2 φ̂ = ρ̂  ->  φ̂ = ρ̂ / k^2  for k ≠ 0
#   Ê = -i k φ̂
# ----------------------------
def solve_field_periodic(rho):
    rhs = rho - 1.0                        # exact mean subtraction
    rho_hat = tfft.fft(rhs)
    phi_hat = torch.zeros_like(rho_hat)
    phi_hat[mask_k] = rho_hat[mask_k] / k2[mask_k]
    E_hat = -1j * k_ang * phi_hat
    phi = torch.real(tfft.ifft(phi_hat))
    E = torch.real(tfft.ifft(E_hat))
    return phi, E

# ----------------------------
# Neural field u_theta(x, v)
# ----------------------------
class UTheta(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1)
        )
    def forward(self, x, v):
        z = torch.stack([torch.cos(L*x/XR), torch.sin(L*x/XR), v], dim=-1)
        return self.net(z).squeeze(-1)

# ----------------------------
# log|det ∇T| from du/dv at (x^n, v^n) in 1D
# ----------------------------
def logdet_from_du_dv(u_vals, v_in):
    grad = torch.autograd.grad(
        outputs=u_vals.sum(),
        inputs=v_in,
        create_graph=True,
        retain_graph=True,
        allow_unused=False
    )[0]
    return grad * dt

# ----------------------------
# Phase-space histogram f(t,x,v) estimate
# ----------------------------
def phase_space_hist(xp, vp):
    v_edges = torch.linspace(-Vmax, Vmax, Nv_hist+1, device=device)
    v_idx = torch.bucketize(vp.clamp(-Vmax, Vmax-1e-12), v_edges) - 1
    v_idx = v_idx.clamp(0, Nv_hist-1)

    xi = (xp - (XL + 0.5*dx)) / dx
    i0 = torch.floor(xi).to(torch.long) % Nx

    H = torch.zeros((Nx, Nv_hist), device=device)
    lin_idx = i0 * Nv_hist + v_idx
    H.view(-1).index_add_(0, lin_idx, omega * torch.ones_like(xp))
    dv = (2.0 * Vmax) / Nv_hist
    H = H / (dx * dv)
    return H

# ----------------------------
# Field energy: ∫ E^2 dx ≈ Σ E_i^2 dx
# ----------------------------
def field_energy(E):
    return torch.sum(E*E) * dx

# ----------------------------
# One JKO step optimizer at fixed β
# ----------------------------
def jko_step(u_model, opt, x_n, v_n, f_n, beta):
    x_n = x_n.detach()
    v_n = v_n.detach()
    x_in = x_n.clone().detach().requires_grad_(False)
    v_in = v_n.clone().detach().requires_grad_(True)  # for du/dv

    # 1) x^{n+1} = x^n + v^n Δt
    x_np1 = wrap_x(x_n + v_in * dt)

    # 2) ρ^{n+1}(x) from x^{n+1} and Poisson
    rho_np1 = deposit_rho(x_np1.detach())
    phi_np1, E_np1_grid = solve_field_periodic(rho_np1)
    E_p_np1 = interp_to_particles(x_np1.detach(), E_np1_grid)

    # 3) uθ and velocity update
    u_vals = u_model(x_in, v_in)
    v_np1 = v_in + E_p_np1 * dt + u_vals * dt

    # 4) det and pushforward
    logdet = logdet_from_du_dv(u_vals, v_in)    # per particle
    det_abs = torch.exp(logdet)
    f_np1 = f_n / det_abs.clamp(min=1e-8)

    # 5) objective terms
    J_control = 0.5 * dt * torch.mean(u_vals*u_vals)
    J_part    = beta * torch.mean(0.5 * v_np1*v_np1 + T0 * torch.log(f_np1.clamp(min=1e-12)))
    J_field   = field_energy(E_np1_grid)

    # small stabilizers (keep for future modifications)
    det_residual = logdet - (logdet.detach())
    P_det  = pen_det  * torch.mean(det_residual*det_residual)
    push_res = det_abs * f_np1 - f_n
    P_push = pen_push * torch.mean(push_res*push_res)

    J = J_control + J_part + J_field + P_det + P_push

    opt.zero_grad(set_to_none=True)
    J.backward()
    opt.step()

    # Commit step with current uθ
    x_np1 = wrap_x(x_n + v_n * dt)
    rho_np1 = deposit_rho(x_np1)
    _, E_np1_grid = solve_field_periodic(rho_np1)
    E_p_np1 = interp_to_particles(x_np1, E_np1_grid)
    u_vals_final = u_model(x_n, v_n)
    v_np1 = v_n + E_p_np1 * dt + u_vals_final * dt

    # update f with current logdet
    v_in2 = v_n.clone().detach().requires_grad_(True)
    u_vals2 = u_model(x_n, v_in2)
    logdet2 = logdet_from_du_dv(u_vals2, v_in2).detach()
    f_np1 = f_n / torch.exp(logdet2).clamp(min=1e-8)

    return x_np1.detach(), v_np1.detach(), f_np1.detach(), E_np1_grid.detach(), J.item()

def kinetic_energy(v, weights=None):
    """
    Compute discrete kinetic energy  (1/2) ∑_p ω_p |v_p|^2.
    If weights is None, use uniform weights 1/N_p.
    """
    if weights is None:
        # v shape: (N_p, d) or (N_p,)
        return 0.5 * (v**2).mean()
    else:
        # weights shape: (N_p,)
        return 0.5 * ((v**2) * weights).sum()



# ----------------------------
# Run a full simulation for a given β
# ----------------------------
def run_case(beta, outdir):
    os.makedirs(outdir, exist_ok=True)

    # 0) sample initial particles
    x, v = sample_initial_particles(Np)
    x = x.to(device); v = v.to(device)

    # 1) plot initial spatial density: empirical vs target rho0 on the grid
    with torch.no_grad():
        # target shape on grid
        rho0_grid = rho0(x_grid).to(device)

        # empirical from particles deposited to grid
        rho_emp = deposit_rho(x)                      # same shape as x_grid
        # scale the target so integrals match for a fair overlay
        s_emp = rho_emp.sum()
        s_tar = rho0_grid.sum().clamp_min(1e-16)
        rho0_scaled = rho0_grid * (s_emp / s_tar)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3.5))
    plt.plot(x_grid.detach().cpu().numpy(),
             rho0_scaled.detach().cpu().numpy(),
             lw=2, label=r"target $\rho_0$ (scaled)")
    plt.plot(x_grid.detach().cpu().numpy(),
             rho_emp.detach().cpu().numpy(),
             lw=1.5, linestyle="--", label=r"empirical from particles")
    plt.xlabel("x")
    plt.ylabel(r"$\rho(x)$")
    plt.title("Initial spatial density at t=0")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "rho_init_t00000.png"), dpi=200)
    plt.close()

    # 2) also save a t=0 phase-space histogram for consistency with later frames
    with torch.no_grad():
        H0 = phase_space_hist(x, v.clamp(-Vmax, Vmax))
    plt.figure(figsize=(6, 6))
    # plt.imshow(H0.T.detach().cpu().numpy(), origin='lower', extent=[XL, XR, -Vmax, Vmax], aspect='auto')
    plt.xlabel('x'); plt.ylabel('v')
    plt.scatter(x.detach().cpu().numpy(), v.detach().cpu().numpy(), marker='.', alpha=1, s=0.3)
    plt.ylim([-1.5,1.5])
    # plt.title(f'f(t,x,v) at t=0.00, β={beta}')

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "f_phase_t00000.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # 3) initialize distribution weights on particles (if your code uses it)
    with torch.no_grad():
        f_n = f0(x, v)

    # 4) model and optimizer
    u_model = UTheta(hidden=32).to(device)
    opt = torch.optim.Adam(u_model.parameters(), lr=lr)

    energies = []
    times = []
    field_energies = []
    kinetic_energies = []
    total_energies = []


    # 5) time stepping

    for n in range(nsteps):
        for _ in range(opt_steps_per_dt):
            x, v, f_n, E_grid, Jval = jko_step(u_model, opt, x, v, f_n, beta)

        # neutrality check and diagnostics
        rho_now = deposit_rho(x)
        phi, E_grid = solve_field_periodic(rho_now)

        # field energy
        fe = field_energy(E_grid).item()

        # kinetic energy (uniform weights)
        ke = kinetic_energy(v).item()

        # total energy
        te = ke + fe

        field_energies.append(fe)
        kinetic_energies.append(ke)
        total_energies.append(te)
        times.append(n * dt)

        # if (n < 21) or (n >= 21 and (n % 10 == 0 or n == nsteps - 1)):
        if True:
            print(
                f"[β={beta:.2f}] step {n}/{nsteps-1}"
                f"J≈{Jval:.6e}  ∫E^2 dx≈{fe:.6e}  KE≈{ke:.6e}  TE≈{te:.6e}"
            )

            with torch.no_grad():
                H = phase_space_hist(x, v.clamp(-v_clip, v_clip))
            plt.figure(figsize=(6, 6))
            # plt.imshow(
            #     H.T.detach().cpu().numpy(),
            #     origin='lower',
            #     extent=[XL, XR, -Vmax, Vmax],
            #     aspect='auto'
            # )
            plt.scatter(x.detach().cpu().numpy(), v.detach().cpu().numpy(), marker='.', alpha=1, s=0.3)
            plt.ylim([-1.5,1.5])
            plt.xlabel('x')
            plt.ylabel('v')
            
            plt.tight_layout()
            plt.savefig(
                os.path.join(outdir, f"f_phase_t{n+1:05d}.png"),
                dpi=200,
                bbox_inches='tight'
            )
            plt.close()

    # existing field energy figure
    plt.figure()
    plt.plot(times, field_energies, lw=2)
    plt.xlabel('time')
    plt.ylabel(r'$\int |E|^2\,dx$')
    plt.yscale('log')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"field_energy_beta_{beta:.2f}.png"), dpi=200)
    plt.close()

    # new figure: kinetic, field, total energies together
    plt.figure()
    plt.plot(times, kinetic_energies, label='kinetic', lw=2, alpha=0.6)
    plt.plot(times, field_energies, label='field', lw=2, alpha=0.6)
    plt.plot(times, total_energies, label='total', lw=2, alpha=0.6)
    plt.xlabel('time')
    plt.ylabel('energy')
    plt.yscale('log')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"energies_all_beta_{beta:.2f}.png"), dpi=200)
    plt.close()



# ----------------------------
# Main: run both β cases
# ----------------------------
if __name__ == "__main__":
    print(f"Using device: {device}")
    for beta in betas:
        outdir = f"out_beta_{beta:.3f}".replace('.', 'p')
        run_case(beta, outdir)
    print(f"Done. Saved in {outdir}")
