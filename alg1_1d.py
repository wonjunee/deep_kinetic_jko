# Full PyTorch script for 1D-in-x (unbounded), 1D-in-v JKO steps with dt=0.1
# Potential: phi(x) = 0.5*x^2 + 0.1*cos(x)   (confining + small periodic bump)
# Adds:
#   - MMD^2 to stationary target
#   - Convergence plots: joint KL, KL (v-marginal), KL (x-marginal)
#   - Per-step marginal comparison plots vs stationary targets
#
# x in R (no boundary), v in R

import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os

# ----- Global precision and device -----
torch.set_default_dtype(torch.float)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Plot windows for histograms and comparisons
XMIN, XMAX = -5.0, 5.0
VMIN, VMAX = -5.0, 5.0
XBINS, VBINS = 160, 160

# Directory to save figures
PLOT_DIR = "jko_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

two_pi = 2.0 * math.pi

# ============================================================
# External potential and derivatives (no boundary in x)
# ============================================================
def phi(x: torch.Tensor) -> torch.Tensor:
    # φ(x) = 0.5 x^2 + 0.1 cos x
    return 0.5 * x**2 + 1.0 * torch.cos(two_pi * x)

def grad_phi(x: torch.Tensor) -> torch.Tensor:
    # ∇φ(x) = x - 0.1 sin x
    return x - 1.0 * two_pi * torch.sin(two_pi * x)

# ============================================================
# Initial density log f^0(x,v)
# ============================================================
def log_f0(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Choose ρ^0(x) = N(0,1) and v as a symmetric 2-Gaussian mixture (same as before)
    # log f^0(x,v) = log N(0,1)(x) + log( 0.5 N(-1.5,1)(v) + 0.5 N(1.5,1)(v) )
    log_rho0 = -0.5 * x**2 - 0.5 * math.log(2.0 * math.pi)
    a = -0.5 * (v + 1.5) ** 2
    b = -0.5 * (v - 1.5) ** 2
    log_mix = torch.logsumexp(torch.stack([a, b], dim=-1), dim=-1) - math.log(2.0)
    return log_rho0 + log_mix - 0.5 * math.log(2.0 * math.pi)  # subtract log sqrt(2π) for v's pdf normalization

# ============================================================
# Sampling from f^0
# ============================================================
@torch.no_grad()
def sample_x_from_initial(num: int) -> torch.Tensor:
    # x ~ N(0,1)
    return torch.randn(num, device=device, dtype=torch.get_default_dtype())

@torch.no_grad()
def sample_v_mixture(num: int) -> torch.Tensor:
    # 50-50 mixture of N(-1.5,1) and N(1.5,1)
    comp = torch.rand(num, device=device) < 0.5
    z = torch.randn(num, device=device)
    v = torch.where(comp, -1.5 + z, 1.5 + z)
    return v

@torch.no_grad()
def sample_particles_from_f0(N: int):
    x = sample_x_from_initial(N)
    v = sample_v_mixture(N)
    lf = log_f0(x, v)
    return x, v, lf

# ============================================================
# Control network u_theta(x,v)
# ============================================================
class ControlNet(nn.Module):
    """
    Small MLP for u_theta(x,v). No periodic encoding needed on x,
    but we optionally include sin(x), cos(x) features to help with the 0.1 cos(x) bump.
    Input features: [x, v, sin(x), cos(x)] -> scalar u.
    """
    def __init__(self, hidden=64, depth=3):
        super().__init__()
        in_dim = 4
        layers = []
        for k in range(depth):
            layers += [nn.Linear(in_dim if k == 0 else hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        feats = torch.stack([x, v, torch.sin(x), torch.cos(x)], dim=-1)
        return self.net(feats).squeeze(-1)

# ============================================================
# One JKO step loss
# ============================================================
def jko_step_loss(model, x_n, v_n, logf_n, dt, beta, lambda_dudv=0.0):
    with torch.enable_grad():
        v_in = v_n.detach().clone().requires_grad_(True)
        x_in = x_n

        u = model(x_in, v_in)
        if u.grad_fn is None:
            raise RuntimeError("u has no grad_fn; check for no_grad/inference_mode.")

        du_dv = torch.autograd.grad(
            outputs=u,
            inputs=v_in,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
            allow_unused=False
        )[0]

        # Push particles
        v_next = v_n + (-grad_phi(x_n) + u) * dt
        x_next = x_n + v_next * dt

        # Density update: linearized log-determinant
        logf_next = logf_n - dt * du_dv

        term_control = 0.5 * dt * (u.pow(2).mean())
        term_energy  = beta * (0.5 * v_next.pow(2) + phi(x_next) + logf_next).mean()
        term_reg = lambda_dudv * (du_dv.pow(2).mean()) if lambda_dudv > 0.0 else u.new_tensor(0.0)

        loss = term_control + term_energy + term_reg
        return loss, x_next, v_next, logf_next

# ============================================================
# Inner minimization for one JKO step
# ============================================================
def minimize_for_step(x_n, v_n, logf_n, dt, beta, iters=1500, lr=1e-3,
                      hidden=64, depth=3, verbose=True, lambda_dudv=0.0):
    torch.set_grad_enabled(True)
    model = ControlNet(hidden=hidden, depth=depth).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for t in range(iters):
        opt.zero_grad(set_to_none=True)
        loss, _, _, _ = jko_step_loss(
            model, x_n, v_n, logf_n, dt, beta, lambda_dudv=lambda_dudv
        )
        loss.backward()
        opt.step()
        if verbose and (t + 1) % 100 == 0:
            print(f"[inner {t+1:4d}] step_loss = {loss.item():.6e}")

    with torch.no_grad():
        _, x_next, v_next, logf_next = jko_step_loss(
            model, x_n, v_n, logf_n, dt, beta, lambda_dudv=lambda_dudv
        )

    return model, x_next.detach(), v_next.detach(), logf_next.detach()

# ============================================================
# Driver for multiple JKO steps
# ============================================================
def run_jko_trajectory(
    N=20000,
    dt=0.1,
    steps=5,
    beta=1.0,
    iters=1000,
    lr=1e-5,
    hidden=64,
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

        # quick health check
        if verbose:
            test_model = ControlNet(hidden=hidden, depth=depth).to(device).train()
            v_chk = torch.randn(16, device=device, dtype=torch.get_default_dtype()).detach().clone().requires_grad_(True)
            x_chk = torch.randn(16, device=device, dtype=torch.get_default_dtype())
            with torch.enable_grad():
                u_chk = test_model(x_chk, v_chk)
                du_dv_chk = torch.autograd.grad(u_chk, v_chk, torch.ones_like(u_chk), create_graph=True)[0]
            print("  du/dv pre-check mean:", du_dv_chk.mean().item())
            del test_model

        model, x_np1, v_np1, logf_np1 = minimize_for_step(
            x_n, v_n, logf_n,
            dt=dt, beta=beta,
            iters=iters, lr=lr, hidden=hidden, depth=depth, verbose=verbose,
            lambda_dudv=5e-2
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
                mean_kin = 0.5 * (v_n.pow(2)).mean().item()
                mean_phi = phi(x_n).mean().item()
                mean_logf = logf_n.mean().item()
                print(f"  diagnostics: <0.5|v|^2>={mean_kin:.4e}, <phi>={mean_phi:.4e}, <log f>={mean_logf:.4e}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return traj

# ============================================================
# Stationary log-density and KL estimator
# ============================================================
def log_f_inf_unnorm(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # log f_inf^unnorm(x,v) = -0.5 v^2 - phi(x)
    return -0.5 * v**2 - phi(x)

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
# MMD utilities and stationary sampler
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
def sample_x_stationary_mh_R(n_samples: int, step: float = 0.6, burn_in: int = 300, x0: float = 0.0):
    """
    Random-walk MH on R for target ∝ exp(-phi(x)). Proposal: x' = x + step * N(0,1).
    """
    x = torch.full((1,), float(x0), dtype=torch.get_default_dtype(), device=device)
    xs = []
    for _ in range(burn_in):
        x_prop = x + step * torch.randn_like(x)
        log_acc = -phi(x_prop) + phi(x)
        accept = torch.log(torch.rand_like(x)) < log_acc
        x = torch.where(accept, x_prop, x)
    for _ in range(n_samples):
        x_prop = x + step * torch.randn_like(x)
        log_acc = -phi(x_prop) + phi(x)
        accept = torch.log(torch.rand_like(x)) < log_acc
        x = torch.where(accept, x_prop, x)
        xs.append(x.item())
    return torch.tensor(xs, dtype=torch.get_default_dtype(), device=device)

@torch.no_grad()
def sample_stationary(n_ref: int):
    """
    Draw n_ref samples from the stationary target f_inf.
    v ~ N(0,1), x via MH on R with target density ∝ exp(-phi(x)).
    """
    x_ref = sample_x_stationary_mh_R(n_ref, step=0.6, burn_in=300, x0=0.0)
    v_ref = torch.randn(n_ref, dtype=torch.get_default_dtype(), device=device)
    return x_ref, v_ref

@torch.no_grad()
def estimate_mmd2_to_stationary(x_particles: torch.Tensor, v_particles: torch.Tensor,
                                n_ref: int = 2000, sigma: float = None):
    x_ref, v_ref = sample_stationary(n_ref)
    zp = torch.stack([x_particles, v_particles], dim=1)
    zq = torch.stack([x_ref, v_ref], dim=1)
    if sigma is None:
        sigma = median_heuristic_sigma(torch.cat([zp, zq], dim=0))
        if sigma <= 0 or not np.isfinite(sigma):
            sigma = 1.0
    return mmd2_unbiased(zp, zq, float(sigma)).item(), float(sigma)

# ============================================================
# Utilities to build 2D histograms and stationary grids
# ============================================================
def hist2d_density_R(x_np, v_np, xbins=XBINS, vbins=VBINS, xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX):
    H, xedges, vedges = np.histogram2d(
        x_np, v_np, bins=[xbins, vbins],
        range=[[xmin, xmax], [vmin, vmax]],
        density=True
    )
    xc = 0.5 * (xedges[1:] + xedges[:-1])
    vc = 0.5 * (vedges[1:] + vedges[:-1])
    return H.T, xc, vc  # transpose to have shape [vbins, xbins]

def stationary_grid_truncated(xc, vc):
    X, V = np.meshgrid(xc, vc)
    X_t = torch.from_numpy(X).to(device=device, dtype=torch.get_default_dtype())
    V_t = torch.from_numpy(V).to(device=device, dtype=torch.get_default_dtype())
    with torch.no_grad():
        log_unn = log_f_inf_unnorm(X_t, V_t)
        F_unn = torch.exp(log_unn).cpu().numpy()
    return F_unn

# ============================================================
# Marginal densities and KL helpers (with truncation on plot window)
# ============================================================
def standard_normal_pdf_np(vc: np.ndarray) -> np.ndarray:
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * vc**2)

@torch.no_grad()
def estimate_kl_v_marginal_from_hist(x: torch.Tensor,
                                     v: torch.Tensor,
                                     xmin: float = XMIN, xmax: float = XMAX,
                                     vmin: float = VMIN, vmax: float = VMAX,
                                     xbins: int = XBINS, vbins: int = VBINS) -> float:
    x_np = x.detach().cpu().numpy()
    v_np = v.detach().cpu().numpy()
    H, xc, vc = hist2d_density_R(x_np, v_np, xbins=xbins, vbins=vbins, xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax)
    dx = float(xc[1] - xc[0]) if len(xc) > 1 else (xmax - xmin) / max(1, xbins)
    dv = float(vc[1] - vc[0]) if len(vc) > 1 else (vmax - vmin) / max(1, vbins)
    p_v = H.sum(axis=1) * dx
    p_v = np.maximum(p_v, 1e-300)
    p_v = p_v / (p_v.sum() * dv)
    q_v = standard_normal_pdf_np(vc)
    q_v = np.maximum(q_v, 1e-300)
    Z_q = np.trapz(q_v, vc)
    if Z_q <= 0:
        Z_q = 1.0
    q_v /= Z_q
    kl_v = float(np.sum(p_v * (np.log(p_v) - np.log(q_v))) * dv)
    return kl_v

def stationary_x_pdf_np(xc: np.ndarray) -> np.ndarray:
    X_t = torch.from_numpy(xc).to(device=device, dtype=torch.get_default_dtype())
    with torch.no_grad():
        q = torch.exp(-phi(X_t)).cpu().numpy()
    q = np.maximum(q, 1e-300)
    Z = np.trapz(q, xc)
    if Z <= 0:
        Z = 1.0
    return q / Z

@torch.no_grad()
def estimate_kl_x_marginal_from_hist(x: torch.Tensor,
                                     v: torch.Tensor,
                                     xmin: float = XMIN, xmax: float = XMAX,
                                     vmin: float = VMIN, vmax: float = VMAX,
                                     xbins: int = XBINS, vbins: int = VBINS) -> float:
    x_np = x.detach().cpu().numpy()
    v_np = v.detach().cpu().numpy()
    H, xc, vc = hist2d_density_R(x_np, v_np, xbins=xbins, vbins=vbins, xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax)
    dx = float(xc[1] - xc[0]) if len(xc) > 1 else (xmax - xmin) / max(1, xbins)
    dv = float(vc[1] - vc[0]) if len(vc) > 1 else (vmax - vmin) / max(1, vbins)
    p_x = H.sum(axis=0) * dv
    p_x = np.maximum(p_x, 1e-300)
    p_x = p_x / (p_x.sum() * dx)
    q_x = stationary_x_pdf_np(xc)
    q_x = np.maximum(q_x, 1e-300)
    kl_x = float(np.sum(p_x * (np.log(p_x) - np.log(q_x))) * dx)
    return kl_x

# ============================================================
# Plotting: per-step joint and per-step marginals
# ============================================================
def plot_step_density(x, v, logf, step_idx, tval,
                      xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS):
    x_np = x.detach().cpu().numpy()
    v_np = v.detach().cpu().numpy()

    H, xc, vc = hist2d_density_R(x_np, v_np, xbins=xbins, vbins=vbins, xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax)
    F_unn = stationary_grid_truncated(xc, vc)
    dx = (xc[1]-xc[0])
    dv = (vc[1]-vc[0])
    F_norm = F_unn / (F_unn.sum() * dx * dv + 1e-16)

    kl, _ = estimate_forward_KL(x, v, logf)

    # Joint density snapshot with stationary contours
    fig, ax = plt.subplots(1, 1, figsize=(4.4, 4.0), constrained_layout=True)
    ax.imshow(H, extent=[xmin, xmax, vmin, vmax], aspect='auto', origin='lower')
    levels = np.quantile(F_norm[F_norm > 0], [0.6, 0.8, 0.9, 0.97])
    CS = ax.contour(xc, vc, F_norm, levels=levels, linewidths=1.0)
    ax.clabel(CS, inline=True, fontsize=8, fmt="%.3f")
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    fname = os.path.join(PLOT_DIR, f"jko_step_{step_idx:03d}_t_{tval:.2f}.png")
    plt.savefig(fname, dpi=160)
    plt.close(fig)

    # Per-step marginal KL diagnostics
    kl_v = estimate_kl_v_marginal_from_hist(x, v, xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax, xbins=xbins, vbins=vbins)
    kl_x = estimate_kl_x_marginal_from_hist(x, v, xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax, xbins=xbins, vbins=vbins)
    print(f"  saved: {fname}   |   KL ≈ {kl:.6e}   |   KL_v ≈ {kl_v:.6e}   |   KL_x ≈ {kl_x:.6e}")

    # Build marginal densities for comparison plots
    p_v = H.sum(axis=1) * dx
    p_v = np.maximum(p_v, 1e-300)
    p_v = p_v / (p_v.sum() * dv)

    p_x = H.sum(axis=0) * dv
    p_x = np.maximum(p_x, 1e-300)
    p_x = p_x / (p_x.sum() * dx)

    q_v = standard_normal_pdf_np(vc)
    q_v = np.maximum(q_v, 1e-300)
    Z_qv = np.trapz(q_v, vc)
    if Z_qv <= 0:
        Z_qv = 1.0
    q_v /= Z_qv

    q_x = stationary_x_pdf_np(xc)

    # Per-step marginal comparison plots
    fig2, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)

    axx = axes[0]
    axx.plot(xc, p_x, label=r"empirical $p_t^x$", linewidth=1.8)
    axx.plot(xc, q_x, linestyle="--", label=r"stationary $\pi_x$", linewidth=1.8)
    axx.set_xlabel("x")
    axx.set_ylabel("density")
    axx.set_title(f"x-marginal at step {step_idx}, t={tval:.2f}")
    axx.grid(True, alpha=0.3)
    axx.legend(frameon=False)

    axv = axes[1]
    axv.plot(vc, p_v, label=r"empirical $p_t^v$", linewidth=1.8)
    axv.plot(vc, q_v, linestyle="--", label=r"truncated N(0,1)", linewidth=1.8)
    axv.set_xlabel("v")
    axv.set_ylabel("density")
    axv.set_title(f"v-marginal at step {step_idx}, t={tval:.2f}")
    axv.grid(True, alpha=0.3)
    axv.legend(frameon=False)

    fname2 = os.path.join(PLOT_DIR, f"marginals_step_{step_idx:03d}_t_{tval:.2f}.png")
    plt.savefig(fname2, dpi=160)
    plt.close(fig2)
    print(f"  saved: {fname2}")

def plot_trajectory(traj, xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS):
    for k, tval in enumerate(traj["t"]):
        x_k = traj["x"][k]
        v_k = traj["v"][k]
        logf_k = traj["logf"][k]
        plot_step_density(x_k, v_k, logf_k, step_idx=k, tval=tval,
                          xmin=xmin, xmax=xmax, vmin=vmin, vmax=vmax, xbins=xbins, vbins=vbins)

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # Example run
    traj = run_jko_trajectory(
        N=20000,
        dt=0.1,
        steps=100,
        beta=1.0,
        iters=1000,
        lr=1e-4,
        hidden=32,
        depth=2,
        seed=123,
        verbose=True
    )

    x_T = traj["x"][-1]
    v_T = traj["v"][-1]
    logf_T = traj["logf"][-1]
    print("\nFinal step shapes:", x_T.shape, v_T.shape, logf_T.shape)

    # Density and marginal comparison snapshots over time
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

    # Convergence plot: MMD^2 vs time
    mmd_vals = []
    times_mmd = []
    sigmas_used = []
    with torch.no_grad():
        for k, tval in enumerate(traj["t"]):
            x_k = traj["x"][k]
            v_k = traj["v"][k]
            # set sigma=None to use median heuristic per step; here, fixed example sigma=0.05
            mmd2_k, sigma_k = estimate_mmd2_to_stationary(x_k, v_k, n_ref=2000, sigma=0.05)
            mmd_vals.append(mmd2_k)
            sigmas_used.append(sigma_k)
            times_mmd.append(tval)
            print(f"  t={tval:.2f}  MMD^2≈{mmd2_k:.4e}  sigma_used≈{sigma_k:.3f}")

    plt.figure(figsize=(4,4))
    plt.plot(times_mmd, mmd_vals, marker='s')
    plt.xlabel("time t")
    plt.ylabel("MMD$^2$(P_t, f$_\\infty$)")
    plt.title("Convergence to stationary (MMD$^2$ vs time)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "mmd_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'mmd_vs_time.png')}")

    # Convergence plot: KL of v-marginal vs time
    kl_v_vals = []
    times_klv = []
    with torch.no_grad():
        for k, tval in enumerate(traj["t"]):
            x_k = traj["x"][k]
            v_k = traj["v"][k]
            kl_v_k = estimate_kl_v_marginal_from_hist(
                x_k, v_k, xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS
            )
            kl_v_vals.append(kl_v_k)
            times_klv.append(tval)
            print(f"  t={tval:.2f}  KL_v≈{kl_v_k:.4e}")

    plt.figure(figsize=(6,4))
    plt.plot(times_klv, kl_v_vals, marker='^')
    plt.xlabel("time t")
    plt.ylabel("KL(P_t^v || N(0,1))")
    plt.title("Convergence of v-marginal (KL vs time)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "kl_v_marginal_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'kl_v_marginal_vs_time.png')}")

    # Convergence plot: KL of x-marginal vs time
    kl_x_vals = []
    times_klx = []
    with torch.no_grad():
        for k, tval in enumerate(traj["t"]):
            x_k = traj["x"][k]
            v_k = traj["v"][k]
            kl_x_k = estimate_kl_x_marginal_from_hist(
                x_k, v_k, xmin=XMIN, xmax=XMAX, vmin=VMIN, vmax=VMAX, xbins=XBINS, vbins=VBINS
            )
            kl_x_vals.append(kl_x_k)
            times_klx.append(tval)
            print(f"  t={tval:.2f}  KL_x≈{kl_x_k:.4e}")

    plt.figure(figsize=(6,4))
    plt.plot(times_klx, kl_x_vals, marker='d')
    plt.xlabel("time t")
    plt.ylabel(r"KL($P_t^x$ || $\pi_x$)")
    plt.title("Convergence of x-marginal (KL vs time)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "kl_x_marginal_vs_time.png"), dpi=160)
    plt.close()
    print(f"  saved: {os.path.join(PLOT_DIR, 'kl_x_marginal_vs_time.png')}")
