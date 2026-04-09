# Full PyTorch script for 3D-in-x (unbounded), 3D-in-v JKO steps with dt=0.1
# Potential: phi(x) = 0.5*|x|^2 + sum_i cos(2π x_i)   (confining + small periodic bumps per coordinate)
# Adds:
#   - MMD^2 to stationary target in 6D
#   - Convergence plots: joint KL, per-coordinate KL (v-marginals), per-coordinate KL (x-marginals)
#   - Per-step marginal comparison plots vs stationary targets for each coordinate
#
# x in R^3 (no boundary), v in R^3

import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os

# ----- Global precision and device -----
torch.set_default_dtype(torch.float)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Plot windows for 1D histograms and comparisons (per coordinate)
XMIN, XMAX = -5.0, 5.0
VMIN, VMAX = -5.0, 5.0
XBINS, VBINS = 160, 160

# Directory to save figures
PLOT_DIR = "jko_plots_3d3v"
os.makedirs(PLOT_DIR, exist_ok=True)

two_pi = 2.0 * math.pi

# ============================================================
# External potential and derivatives (no boundary in x, separable over coords)
# ============================================================

def phi(x: torch.Tensor) -> torch.Tensor:
    """
    x: [N,3] or [*,3]
    φ(x) = 0.5 * |x|^2 + sum_i cos(2π x_i)
    Returns: [N] elementwise potential values
    """
    return 0.5 * (x**2).sum(dim=-1) + torch.cos(two_pi * x).sum(dim=-1)


def grad_phi(x: torch.Tensor) -> torch.Tensor:
    """
    ∇φ(x) = x - 2π sin(2π x)  (applied elementwise per coordinate)
    Returns: same shape as x
    """
    return x - two_pi * torch.sin(two_pi * x)

# ============================================================
# Initial density log f^0(x,v) on R^3 x R^3
# ============================================================

def log_f0(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Choose ρ^0(x) = N(0,I_3) and v as a symmetric 2-Gaussian mixture in 3D:
    0.5 N(μ_-, I_3) + 0.5 N(μ_+, I_3), with μ_± = (±1.5, 0, 0).
    log f^0(x,v) = log N(0,I)(x) + log(0.5 N(μ_-,I)(v) + 0.5 N(μ_+,I)(v)).
    """
    # log N(0,I)(x)
    log_rho0 = -0.5 * (x**2).sum(dim=-1) - 0.5 * 3.0 * math.log(2.0 * math.pi)
    mu_minus = torch.tensor([-1.5, 0.0, 0.0], dtype=x.dtype, device=x.device)
    mu_plus  = torch.tensor([ 1.5, 0.0, 0.0], dtype=x.dtype, device=x.device)
    a = -0.5 * ((v - mu_minus)**2).sum(dim=-1) - 0.5 * 3.0 * math.log(2.0 * math.pi)
    b = -0.5 * ((v - mu_plus )**2).sum(dim=-1) - 0.5 * 3.0 * math.log(2.0 * math.pi)
    log_mix = torch.logsumexp(torch.stack([a, b], dim=-1), dim=-1) - math.log(2.0)
    return log_rho0 + log_mix

# ============================================================
# Sampling from f^0
# ============================================================
@torch.no_grad()
def sample_x_from_initial(num: int) -> torch.Tensor:
    # x ~ N(0, I_3)
    return torch.randn(num, 3, device=device, dtype=torch.get_default_dtype())

@torch.no_grad()
def sample_v_mixture(num: int) -> torch.Tensor:
    # 50-50 mixture of N(μ_-, I_3) and N(μ_+, I_3)
    comp = torch.rand(num, device=device) < 0.5
    z = torch.randn(num, 3, device=device)
    mu_minus = torch.tensor([-1.5, 0.0, 0.0], dtype=z.dtype, device=z.device)
    mu_plus  = torch.tensor([ 1.5, 0.0, 0.0], dtype=z.dtype, device=z.device)
    v = torch.where(comp[:, None], mu_minus + z, mu_plus + z)
    return v

@torch.no_grad()
def sample_particles_from_f0(N: int):
    x = sample_x_from_initial(N)
    v = sample_v_mixture(N)
    lf = log_f0(x, v)
    return x, v, lf

# ============================================================
# Control network u_theta(x,v) in R^3 -> R^3
# ============================================================
class ControlNet(nn.Module):
    """
    Small MLP for u_theta(x,v). We include periodic features on x to help with the cos bumps.
    Input features per sample: [x(3), v(3), sin(2πx)(3), cos(2πx)(3)] -> R^3
    """
    def __init__(self, hidden=128, depth=4):
        super().__init__()
        in_dim = 12
        layers = []
        for k in range(depth):
            layers += [nn.Linear(in_dim if k == 0 else hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 3)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([x, v, torch.sin(two_pi * x), torch.cos(two_pi * x)], dim=-1)
        return self.net(feats)

# ============================================================
# Differential operators wrt v
# ============================================================

def divergence_wrt_v(u: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
    """
    Compute div_v u for each sample using autograd.
    u: [N,3], v_in: [N,3] with requires_grad=True
    returns: [N] with div_v u = sum_k ∂u_k/∂v_k
    """
    assert u.shape == v_in.shape
    div = 0.0
    for k in range(3):
        g = torch.autograd.grad(u[:, k].sum(), v_in, create_graph=True, retain_graph=True)[0]  # [N,3]
        div = div + g[:, k]
    return div

# ============================================================
# One JKO step loss (3D-3D)
# ============================================================

def jko_step_loss(model, x_n, v_n, logf_n, dt, beta, lambda_div=0.0):
    with torch.enable_grad():
        v_in = v_n.detach().clone().requires_grad_(True)
        x_in = x_n

        u = model(x_in, v_in)                 # [N,3]
        if u.grad_fn is None:
            raise RuntimeError("u has no grad_fn; check for no_grad/inference_mode.")

        # divergence wrt v
        div_u = divergence_wrt_v(u, v_in)      # [N]

        # Push particles (underdamped-like Euler step)
        v_next = v_n + (-grad_phi(x_n) + u) * dt
        x_next = x_n + v_next * dt

        # Density update: linearized log-determinant using div_v u
        logf_next = logf_n - dt * div_u

        term_control = 0.5 * dt * (u.pow(2).sum(dim=-1).mean())
        term_energy  = beta * (0.5 * (v_next.pow(2).sum(dim=-1)) + phi(x_next) + logf_next).mean()
        term_reg = lambda_div * (div_u.pow(2).mean()) if lambda_div > 0.0 else u.new_tensor(0.0)

        loss = term_control + term_energy + term_reg
        return loss, x_next, v_next, logf_next

# ============================================================
# Inner minimization for one JKO step
# ============================================================

def minimize_for_step(x_n, v_n, logf_n, dt, beta, iters=1500, lr=1e-3,
                      hidden=128, depth=4, verbose=True, lambda_div=0.0):
    torch.set_grad_enabled(True)
    model = ControlNet(hidden=hidden, depth=depth).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for t in range(iters):
        opt.zero_grad(set_to_none=True)
        loss, _, _, _ = jko_step_loss(
            model, x_n, v_n, logf_n, dt, beta, lambda_div=lambda_div
        )
        loss.backward()
        opt.step()
        if verbose and (t + 1) % 100 == 0:
            print(f"[inner {t+1:4d}] step_loss = {loss.item():.6e}")

    with torch.no_grad():
        _, x_next, v_next, logf_next = jko_step_loss(
            model, x_n, v_n, logf_n, dt, beta, lambda_div=lambda_div
        )

    return model, x_next.detach(), v_next.detach(), logf_next.detach()

# ============================================================
# Driver for multiple JKO steps
# ============================================================

def run_jko_trajectory(
    N=40000,
    dt=0.1,
    steps=25,
    beta=1.0,
    iters=800,
    lr=5e-4,
    hidden=128,
    depth=3,
    seed=0,
    verbose=True
):
    torch.manual_seed(seed)
    x_n, v_n, logf_n = sample_particles_from_f0(N)
    x_n, v_n, logf_n = x_n.to(device).detach(), v_n.to(device).detach(), logf_n.to(device).detach()

    traj = {
        "t": [0.0],
        "x": [x_n.clone()],
        "v": [v_n.clone()],
        "logf": [logf_n.clone()],
        "models_sd": []
    }

    tnow = 0.0
    for n in range(steps):
        if verbose:
            print(f"\n=== JKO step {n+1}/{steps} at t = {tnow:.3f} -> {tnow+dt:.3f} ===")

        # quick health check: finite divergence
        if verbose:
            test_model = ControlNet(hidden=hidden, depth=depth).to(device).train()
            v_chk = torch.randn(32, 3, device=device, dtype=torch.get_default_dtype()).detach().clone().requires_grad_(True)
            x_chk = torch.randn(32, 3, device=device, dtype=torch.get_default_dtype())
            with torch.enable_grad():
                u_chk = test_model(x_chk, v_chk)
                div_chk = divergence_wrt_v(u_chk, v_chk)
            print("  div_v u pre-check mean:", div_chk.mean().item())
            del test_model

        model, x_np1, v_np1, logf_np1 = minimize_for_step(
            x_n, v_n, logf_n,
            dt=dt, beta=beta,
            iters=iters, lr=lr, hidden=hidden, depth=depth, verbose=verbose,
            lambda_div=5e-2
        )

        tnow += dt
        x_n, v_n, logf_n = x_np1.detach(), v_np1.detach(), logf_np1.detach()

        traj["t"].append(tnow)
        traj["x"].append(x_n.clone())
        traj["v"].append(v_n.clone())
        traj["logf"].append(logf_n.clone())
        traj["models_sd"].append({k: v.cpu() for k, v in model.state_dict().items()})

        if verbose:
            with torch.no_grad():
                mean_kin = 0.5 * (v_n.pow(2).sum(dim=-1)).mean().item()
                mean_phi = phi(x_n).mean().item()
                mean_logf = logf_n.mean().item()
                print(f"  diagnostics: <0.5|v|^2>={mean_kin:.4e}, <phi>={mean_phi:.4e}, <log f>={mean_logf:.4e}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return traj

# ============================================================
# Stationary log-density and KL estimator (dimension-free)
# ============================================================

def log_f_inf_unnorm(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # log f_inf^unnorm(x,v) = -0.5 |v|^2 - phi(x)
    return -0.5 * (v.pow(2).sum(dim=-1)) - phi(x)

@torch.no_grad()
def estimate_logZ_from_particles(x: torch.Tensor, v: torch.Tensor, logf: torch.Tensor) -> float:
    s = log_f_inf_unnorm(x, v) - logf
    m = torch.max(s)
    logmean = m + torch.log(torch.mean(torch.exp(s - m)))
    return logmean.item()

@torch.no_grad()
def estimate_forward_KL(x: torch.Tensor, v: torch.Tensor, logf: torch.Tensor):
    # KL(P_t || f_inf) = E_{P_t}[ log f_t - log f_inf ]
    logZ = estimate_logZ_from_particles(x, v, logf)
    lfinf = log_f_inf_unnorm(x, v) - logZ
    kl = torch.mean(logf - lfinf).item()
    return kl, logZ

# ============================================================
# MMD utilities and stationary sampler (R^3 x R^3)
# ============================================================

def gaussian_kernel(z1: torch.Tensor, z2: torch.Tensor, sigma: float) -> torch.Tensor:
    diff = z1[:, None, :] - z2[None, :, :]
    sqdist = (diff**2).sum(dim=-1)
    return torch.exp(-sqdist / (2.0 * sigma**2))


def mmd2_unbiased(zp: torch.Tensor, zq: torch.Tensor, sigma: float) -> torch.Tensor:
    n = zp.shape[0]
    m = zq.shape[0]
    Kpp = gaussian_kernel(zp, zp, sigma)
    Kqq = gaussian_kernel(zq, zq, sigma)
    Kpq = gaussian_kernel(zp, zq, sigma)
    # zero-out diagonals
    Kpp = Kpp - torch.diag(torch.diag(Kpp))
    Kqq = Kqq - torch.diag(torch.diag(Kqq))
    term_pp = Kpp.sum() / (n * (n - 1)) if n > 1 else torch.tensor(0.0, dtype=zp.dtype, device=zp.device)
    term_qq = Kqq.sum() / (m * (m - 1)) if m > 1 else torch.tensor(0.0, dtype=zq.dtype, device=zq.device)
    term_pq = 2.0 * Kpq.mean()
    return term_pp + term_qq - term_pq

@torch.no_grad()
def median_heuristic_sigma(z: torch.Tensor, max_pairs: int = 5000) -> float:
    n = z.shape[0]
    if n <= 2:
        return 1.0
    idx = torch.randperm(n, device=z.device)[:min(n, int(math.sqrt(max_pairs)))]
    Z = z[idx]
    D = torch.cdist(Z, Z, p=2)
    tri = D[torch.triu(torch.ones_like(D, dtype=torch.bool), diagonal=1)]
    med = torch.median(tri[tri > 0]).item() if (tri > 0).any() else 1.0
    return med

@torch.no_grad()
def sample_x_stationary_mh_R3(n_samples: int, step: float = 0.6, burn_in: int = 400, x0=None):
    """
    Random-walk MH on R^3 for target ∝ exp(-phi(x)). Proposal: x' = x + step * N(0,I_3).
    """
    if x0 is None:
        x = torch.zeros(1, 3, dtype=torch.get_default_dtype(), device=device)
    else:
        x = torch.as_tensor(x0, dtype=torch.get_default_dtype(), device=device).reshape(1, 3)
    xs = []
    for _ in range(burn_in):
        x_prop = x + step * torch.randn_like(x)
        log_acc = -phi(x_prop) + phi(x)
        accept = torch.log(torch.rand_like(log_acc)) < log_acc
        x = torch.where(accept[:, None], x_prop, x)
    for _ in range(n_samples):
        x_prop = x + step * torch.randn_like(x)
        log_acc = -phi(x_prop) + phi(x)
        accept = torch.log(torch.rand_like(log_acc)) < log_acc
        x = torch.where(accept[:, None], x_prop, x)
        xs.append(x.clone())
    return torch.cat(xs, dim=0)

@torch.no_grad()
def sample_stationary(n_ref: int):
    """
    Draw n_ref samples from the stationary target f_inf in R^3 x R^3.
    v ~ N(0,I_3), x via MH in R^3 with target density ∝ exp(-phi(x)).
    """
    x_ref = sample_x_stationary_mh_R3(n_ref, step=0.6, burn_in=400, x0=[0.0, 0.0, 0.0])
    v_ref = torch.randn(n_ref, 3, dtype=torch.get_default_dtype(), device=device)
    return x_ref, v_ref

@torch.no_grad()
def estimate_mmd2_to_stationary(x_particles: torch.Tensor, v_particles: torch.Tensor,
                                n_ref: int = 4000, sigma: float = None):
    x_ref, v_ref = sample_stationary(n_ref)
    zp = torch.cat([x_particles, v_particles], dim=1)  # [N,6]
    zq = torch.cat([x_ref, v_ref], dim=1)
    if sigma is None:
        sigma = median_heuristic_sigma(torch.cat([zp, zq], dim=0))
        if sigma <= 0 or not np.isfinite(sigma):
            sigma = 1.0
    return mmd2_unbiased(zp, zq, float(sigma)).item(), float(sigma)

# ============================================================
# Marginal densities and KL helpers (per coordinate)
# ============================================================

def standard_normal_pdf_np(vc: np.ndarray) -> np.ndarray:
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * vc**2)


def stationary_x1d_pdf_np(xc: np.ndarray) -> np.ndarray:
    """
    Stationary 1D marginal for each coordinate (separable potential):
    q(x) ∝ exp(-0.5 x^2 - cos(2π x))
    """
    q = np.exp(-0.5 * xc**2 - np.cos(two_pi * xc))
    q = np.maximum(q, 1e-300)
    Z = np.trapz(q, xc)
    if Z <= 0:
        Z = 1.0
    return q / Z

@torch.no_grad()
def estimate_kl_1d_from_hist(sample: torch.Tensor,
                             xmin: float, xmax: float, nbins: int,
                             target_pdf_np) -> float:
    s_np = sample.detach().cpu().numpy()
    H, edges = np.histogram(s_np, bins=nbins, range=(xmin, xmax), density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    dx = float(centers[1] - centers[0]) if len(centers) > 1 else (xmax - xmin) / max(1, nbins)
    p = np.maximum(H, 1e-300)
    p = p / (p.sum() * dx)
    q = np.maximum(target_pdf_np(centers), 1e-300)
    Z_q = np.trapz(q, centers)
    if Z_q <= 0:
        Z_q = 1.0
    q /= Z_q
    return float(np.sum(p * (np.log(p) - np.log(q))) * dx)

@torch.no_grad()
def estimate_kl_v_marginals(x: torch.Tensor, v: torch.Tensor,
                            vmin=VMIN, vmax=VMAX, vbins=VBINS):
    # v-target per coordinate is N(0,1)
    pdf = lambda grid: standard_normal_pdf_np(grid)
    kls = []
    for j in range(3):
        kls.append(estimate_kl_1d_from_hist(v[:, j], vmin, vmax, vbins, pdf))
    return kls  # list of 3 floats

@torch.no_grad()
def estimate_kl_x_marginals(x: torch.Tensor, v: torch.Tensor,
                            xmin=XMIN, xmax=XMAX, xbins=XBINS):
    # x-target per coordinate is stationary_x1d_pdf_np
    pdf = lambda grid: stationary_x1d_pdf_np(grid)
    kls = []
    for j in range(3):
        kls.append(estimate_kl_1d_from_hist(x[:, j], xmin, xmax, xbins, pdf))
    return kls

# ============================================================
# Plotting: per-step per-coordinate marginals
# ============================================================

def plot_step_marginals(x, v, logf, step_idx, tval,
                        xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS):
    # Joint KL (dimension-free)
    kl_joint, _ = estimate_forward_KL(x, v, logf)

    # Build marginal densities for each coord and compare to targets
    x_np = x.detach().cpu().numpy()
    v_np = v.detach().cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.0), constrained_layout=True)

    # x-marginals (top row)
    grid_x = np.linspace(xmin, xmax, xbins)
    qx = stationary_x1d_pdf_np(grid_x)
    for j in range(3):
        ax = axes[0, j]
        Hx, edges = np.histogram(x_np[:, j], bins=xbins, range=(xmin, xmax), density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        ax.plot(centers, Hx, label=fr"empirical$", linewidth=1.8)
        ax.plot(grid_x, qx, linestyle="--", label=fr"stationary", linewidth=1.8)
        ax.set_xlabel(fr"x{j+1}")
        ax.set_ylabel("density")
        # ax.set_title(f"x{j+1}-marginal at step {step_idx}, t={tval:.2f}")
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(frameon=False)

    # v-marginals (bottom row)
    grid_v = np.linspace(vmin, vmax, vbins)
    qv = standard_normal_pdf_np(grid_v)
    for j in range(3):
        ax = axes[1, j]
        Hv, edges = np.histogram(v_np[:, j], bins=vbins, range=(vmin, vmax), density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        ax.plot(centers, Hv, label=fr"empirical $p_t^{{v_{j+1}}}$", linewidth=1.8)
        ax.plot(grid_v, qv, linestyle="--", label=r"N(0,1)", linewidth=1.8)
        ax.set_xlabel(fr"v{j+1}")
        ax.set_ylabel("density")
        ax.set_title(f"v{j+1}-marginal at step {step_idx}, t={tval:.2f}")
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(frameon=False)

    fname = os.path.join(PLOT_DIR, f"marginals3d_step_{step_idx:03d}_t_{tval:.2f}.png")
    plt.savefig(fname, dpi=160)
    plt.close(fig)

    # Per-coordinate KL diagnostics
    kl_v_list = estimate_kl_v_marginals(x, v, vmin=vmin, vmax=vmax, vbins=vbins)
    kl_x_list = estimate_kl_x_marginals(x, v, xmin=xmin, xmax=xmax, xbins=xbins)
    print(
        f"  saved: {fname}   |   KL_joint ≈ {kl_joint:.6e}   |   KL_v ≈ {[float(k) for k in kl_v_list]}   |   KL_x ≈ {[float(k) for k in kl_x_list]}"
    )


def plot_trajectory(traj, xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS):
    for k, tval in enumerate(traj["t"]):
        x_k = traj["x"][k]
        v_k = traj["v"][k]
        logf_k = traj["logf"][k]
        plot_step_marginals(x_k, v_k, logf_k, step_idx=k, tval=tval,
                            xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax, xbins=xbins, vbins=vbins)

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # Example run (reduce N/iters if GPU memory is limited)
    traj = run_jko_trajectory(
        N=3000,
        dt=0.1,
        steps=40,
        beta=1.0,
        iters=600,
        lr=2e-4,
        hidden=30,
        depth=2,
        seed=123,
        verbose=True
    )

    x_T = traj["x"][-1]
    v_T = traj["v"][-1]
    logf_T = traj["logf"][-1]
    print("\nFinal step shapes:", x_T.shape, v_T.shape, logf_T.shape)

    # Per-step marginal comparison snapshots over time
    plot_trajectory(traj, xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS)

    # Convergence plot: KL vs time (joint)
    kl_vals = []
    times = []
    with torch.no_grad():
        for k, tval in enumerate(traj["t"]):
            x_k = traj["x"][k]
            v_k = traj["v"][k]
            logf_k = traj["logf"][k]
            kl_k, _ = estimate_forward_KL(x_k, v_k, logf_k)
            kl_vals.append(kl_k)
            times.append(tval)

    plt.figure(figsize=(6,4))
    plt.plot(times, kl_vals, marker='o')
    plt.xlabel("time t")
    plt.ylabel("KL(P_t || f_inf)")
    plt.title("Convergence to stationary (KL vs time)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "kl_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'kl_vs_time.png')}")

    # Convergence plot: MMD^2 vs time (6D)
    mmd_vals = []
    times_mmd = []
    sigmas_used = []
    with torch.no_grad():
        for k, tval in enumerate(traj["t"]):
            x_k = traj["x"][k]
            v_k = traj["v"][k]
            # example: fixed sigma=0.3 in 6D; set sigma=None to use median heuristic per step
            mmd2_k, sigma_k = estimate_mmd2_to_stationary(x_k, v_k, n_ref=4000, sigma=0.3)
            mmd_vals.append(mmd2_k)
            sigmas_used.append(sigma_k)
            times_mmd.append(tval)
            print(f"  t={tval:.2f}  MMD^2≈{mmd2_k:.4e}  sigma_used≈{sigma_k:.3f}")

    plt.figure(figsize=(5,4))
    plt.plot(times_mmd, mmd_vals, marker='s')
    plt.xlabel("time t")
    plt.ylabel("MMD$^2$(P_t, f$_\\infty$) in 6D")
    plt.title("Convergence to stationary (MMD$^2$ vs time)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "mmd_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'mmd_vs_time.png')}")

    # Convergence plots: per-coordinate KLs for v and x marginals
    kl_v_lists = []
    kl_x_lists = []
    times_kls = []
    with torch.no_grad():
        for k, tval in enumerate(traj["t"]):
            x_k = traj["x"][k]
            v_k = traj["v"][k]
            kl_v_k = estimate_kl_v_marginals(x_k, v_k, vmin=VMIN, vmax=VMAX, vbins=VBINS)
            kl_x_k = estimate_kl_x_marginals(x_k, v_k, xmin=XMIN, xmax=XMAX, xbins=XBINS)
            kl_v_lists.append(kl_v_k)
            kl_x_lists.append(kl_x_k)
            times_kls.append(tval)
            print(f"  t={tval:.2f}  KL_v per coord≈{[float(a) for a in kl_v_k]} | KL_x per coord≈{[float(a) for a in kl_x_k]}")

    kl_v_arr = np.array(kl_v_lists)  # shape [T,3]
    kl_x_arr = np.array(kl_x_lists)  # shape [T,3]

    plt.figure(figsize=(7,4))
    for j in range(3):
        plt.plot(times_kls, kl_v_arr[:, j], marker='^', label=f"KL_v{j+1}")
    plt.xlabel("time t")
    plt.ylabel("KL(P_t^{v_j} || N(0,1))")
    plt.title("Convergence of v-marginals (per coordinate)")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "kl_v_marginals_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'kl_v_marginals_vs_time.png')}")

    plt.figure(figsize=(7,4))
    for j in range(3):
        plt.plot(times_kls, kl_x_arr[:, j], marker='d', label=f"KL_x{j+1}")
    plt.xlabel("time t")
    plt.ylabel(r"KL($P_t^{x_j}$ || $\pi_{x_j}$)")
    plt.title("Convergence of x-marginals (per coordinate)")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "kl_x_marginals_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'kl_x_marginals_vs_time.png')}")
