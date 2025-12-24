import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from numpy.fft import fft2, ifft2, fftfreq, fftshift
import datetime
import os

def ensure_dir(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)


def save_snapshot(
    c: np.ndarray,
    step: int,
    folder: str,
    dynamic: bool = False,
    cmap: str = "viridis",
) -> None:
    """Save real-space field snapshot.

    If `dynamic` is True, compute `vmin`/`vmax` from robust percentiles
    of `c` (to reveal small early-age variations). Otherwise use a
    symmetric fixed scale of [-1, 1].
    """
    ensure_dir(folder)
    plt.figure()

    if dynamic:
        # robust dynamic range: use percentiles to avoid extreme outliers
        p_low, p_high = np.percentile(c, [0.5, 99.5])
        vmin, vmax = float(p_low), float(p_high)
        # if vmin ~= vmax (very small noise), fall back to mean +/- 1e-6
        if np.isclose(vmin, vmax):
            mu = float(np.mean(c))
            s = float(np.std(c))
            if s > 0:
                vmin, vmax = mu - 3 * s, mu + 3 * s
            else:
                vmin, vmax = mu - 1e-6, mu + 1e-6
    else:
        vmin, vmax = -1.0, 1.0

    plt.imshow(c, origin="lower", vmin=vmin, vmax=vmax, cmap=cmap)
    plt.colorbar()
    plt.title(f"$c(x,y), step={step}$")
    plt.tight_layout()
    plt.savefig(f"./{folder}/snap_{step:04d}.png", dpi=150)
    plt.close()


def save_spectrum2d_naxes(c, step, folder, N, nc=None, zoom=True, dynamic_range=0):
    """
    2D spectrum: main plot (n_x, n_y) + upper-left zoom inset (around the critical circle).
    Also draws nc (unstable boundary) and nm=nc/sqrt(2) (fastest growth).
    """
    ensure_dir(folder)

    c0 = c - np.mean(c)
    chat = fft2(c0)
    S2 = (np.abs(chat)) / c.size
    S2 = fftshift(S2)
    img = np.log10(S2 + 1e-30)

    # n axis: [-N/2, ..., N/2-1]
    n = np.arange(-N//2, N//2)
    extent = [n[0], n[-1], n[0], n[-1]]

    if dynamic_range > 0:
        vmax = np.max(img)
        vmin = vmax - dynamic_range
        img = np.clip(img, vmin, vmax)
    else:
        # fixed color scale to [-12, -1] for easier comparison between time steps
        vmin = -12.0
        vmax = -1.0

    def draw_circles(ax):
        if nc is None or (not np.isfinite(nc)):
            return
        th = np.linspace(0, 2*np.pi, 600)
        nm = nc / np.sqrt(2)

        ax.plot(nc*np.cos(th), nc*np.sin(th), "r-", linewidth=0.5, label=f"$n_c={nc:.2f}$")
        ax.plot(nm*np.cos(th), nm*np.sin(th), "b-",  linewidth=0.5, label=f"$n_m={nm:.2f}$")

    # ===== Main plot =====
    fig, ax = plt.subplots()
    im = ax.imshow(img, origin="lower", extent=extent, aspect="equal",
                   vmin=vmin, vmax=vmax, cmap="magma")
    fig.colorbar(im, ax=ax, label="$log_{10}(|\\hat{c}(n_x,n_y)|^2)$")
    ax.set_xlabel("$n_x$")
    ax.set_ylabel("$n_y$")
    ax.set_title(f"2D spectrum (n-axes) + zoom inset, step={step}")
    draw_circles(ax)

    # Only show legend on main plot (avoid crowding the inset)
    if nc is not None and np.isfinite(nc):
        ax.legend(loc="upper right", frameon=True)

    if zoom and (nc is not None) and np.isfinite(nc):
        nlim = int(max(20, np.ceil(3*nc)))   # zoom range: ±max(20, 3*nc)

        axins = inset_axes(ax, width="38%", height="38%", loc="upper left",
                           borderpad=1.2)
        axins.imshow(img, origin="lower", extent=extent, aspect="equal",
                     vmin=vmin, vmax=vmax, cmap="magma")
        axins.set_xlim(-nlim, nlim)
        axins.set_ylim(-nlim, nlim)
        axins.set_xticks([])
        axins.set_yticks([])
        axins.set_title(f"zoom ±{nlim}", fontsize=9)

        draw_circles(axins)

        mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="white", lw=1)

    plt.tight_layout()
    plt.savefig(f"./{folder}/spec_naxes_inset_{step:04d}.png", dpi=150)
    plt.close()

# -------------------------
# Main simulation
# -------------------------
def ch_simulate(
    N: int = 256,
    L: float = 8 * np.pi,
    dt: float = 1e-2,
    nsteps: int = 8000,
    early_stage: int = 0,
    c0: float = 0.0,
    noise: float = 1e-5,
    save_every: int = 1000,
    sample_every: int = 20,
    track_modes: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """
    2D Cahn–Hilliard simulation (periodic BC) using semi-implicit spectral method:
        c_hat_new = (c_hat - dt * k^2 * FFT(c^3 - c)) / (1 + dt * k^4)
    Also outputs:
      - real-space snapshots
      - 2D spectrum on (n_x,n_y) axes
      - amplitude vs time for selected Fourier modes
    """
    if track_modes is None:
        track_modes = [(3, 0), (5, 0)]

    dx = L / N

    # Initial field: uniform c0 + small noise
    c = c0 + noise * (2 * np.random.rand(N, N) - 1)

    # k-grid
    kx = 2 * np.pi * fftfreq(N, d=dx)
    ky = 2 * np.pi * fftfreq(N, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k2 = KX**2 + KY**2
    k4 = k2**2

    # ---- linear theory: f''(c0), kc, km, lambda_c, lambda_m, and nc ----
    fpp = 3 * (c0**2) - 1.0
    kc = np.nan
    km = np.nan
    lambda_c = np.nan
    lambda_m = np.nan
    nc = None  # critical radius in n-space

    if fpp < 0:
        kc = np.sqrt(-fpp)
        km = np.sqrt(-fpp / 2.0)
        lambda_c = 2 * np.pi / kc
        lambda_m = 2 * np.pi / km
        nc = float(kc * L / (2 * np.pi))  # nc = L/lambda_c

        print("=== Linear theory (spinodal) ===")
        print(f"c0 = {c0}")
        print(f"f''(c0) = {fpp:.6f} < 0  -> unstable band: 0 < k < kc")
        print(f"kc = {kc:.6f} -> lambda_c = {lambda_c:.6f}")
        print(f"km = {km:.6f} -> lambda_m = {lambda_m:.6f} (fastest growth)")
        print(f"nc = kc*L/(2π) = {nc:.3f}, nm = nc/√2 = {nc/np.sqrt(2):.3f}")
    else:
        print("=== Linear theory ===")
        print(f"c0 = {c0}")
        print(f"f''(c0) = {fpp:.6f} >= 0 -> linearly stable (no spinodal)")

    # ---- output folder ----
    folder = datetime.datetime.now().strftime("snap_%Y%m%d_%H%M%S")
    ensure_dir(folder)
    
    # ---- save simulation parameters ----
    with open(f"./{folder}/sim_params.txt", "w") as f:
        f.write("Cahn–Hilliard 2D simulation parameters:\n")
        f.write(f"N = {N}\n")
        f.write(f"L = {L}\n")
        f.write(f"dx = {dx}\n")
        f.write(f"dt = {dt}\n")
        f.write(f"nsteps = {nsteps}\n")
        f.write(f"early_stage = {early_stage}\n")
        f.write(f"c0 = {c0}\n")
        f.write(f"noise = {noise}\n")
        f.write(f"f''(c0) = {fpp}\n")
        if fpp < 0:
            f.write(f"kc = {kc}, lambda_c = {lambda_c}\n")
            f.write(f"km = {km}, lambda_m = {lambda_m}\n")
            f.write(f"nc = {nc}, nm = {nc/np.sqrt(2)}\n")

    # ---- track mode amplitudes ----
    amp_hist = {m: [] for m in track_modes}
    t_hist = []

    # ---- initial outputs ----
    # dynamic snapshots enabled for early ages (if early_stage>0)
    save_snapshot(c, 0, folder, dynamic=(early_stage > 0))
    #save_spectrum2d_naxes(c, 0, folder, N, nc=nc, zoom=True, dynamic_range=8.0)
    save_spectrum2d_naxes(c, 0, folder, N, nc=nc, zoom=True, dynamic_range=0)

    # ---- time stepping ----
    for step in range(1, nsteps + 1):
        c_hat = fft2(c)
        nonlin_hat = fft2(c**3 - c)

        # semi-implicit update
        c_hat_next = (c_hat - dt * k2 * nonlin_hat) / (1.0 + dt * k4)
        c = np.real(ifft2(c_hat_next))

        # sample selected Fourier modes
        if step % sample_every == 0:
            chat = fft2(c - np.mean(c))
            chat = fftshift(chat)
            t_hist.append(step * dt)
            for (nx, ny) in track_modes:
                ix = nx + N // 2
                iy = ny + N // 2
                amp = np.abs(chat[ix, iy]) / (N * N)
                amp_hist[(nx, ny)].append(amp)

        # save snapshots/spectra
        if step % save_every == 0:
            print(f"step={step:04d}, t={step*dt:.3f}, mean(c)={np.mean(c):+.6e}, std={c.std():.3e}")
            # For early_stage steps use dynamic vmin/vmax so small fluctuations are visible
            use_dynamic = (early_stage > 0) and (step <= early_stage)
            save_snapshot(c, step, folder, dynamic=use_dynamic)
            #save_spectrum2d_naxes(c, step, folder, N, nc=nc, zoom=True, dynamic_range=8.0)
            save_spectrum2d_naxes(c, step, folder, N, nc=nc, zoom=True, dynamic_range=0)

    # ---- plot mode amplitude vs time ----
    t_hist = np.array(t_hist)

    plt.figure()
    for (nx, ny) in track_modes:
        k_mag = (2 * np.pi / L) * np.sqrt(nx * nx + ny * ny)
        lam = 2 * np.pi / k_mag
        label = f"mode=({nx},{ny}), k={k_mag:.3f}, λ={lam:.3f}"
        plt.semilogy(t_hist, np.array(amp_hist[(nx, ny)]), label=label)

        if fpp < 0:
            sigma = (-fpp) * (k_mag**2) - (k_mag**4)
            trend = "GROW" if sigma > 0 else "DECAY"
            print(f"[check] {label}: sigma={sigma:+.4e} -> {trend}")

    plt.xlabel("t")
    plt.ylabel("Amplitude $|\\hat{c}(nx,ny)|$ (normalized)")
    plt.title(f"Critical wavelength demo (λc={lambda_c:.3f} if spinodal)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"./{folder}/mode_amplitude_vs_time.png", dpi=150)
    plt.close()

    return c


# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    ch_simulate(
        N=256, # grid size: number of grid points (2D domain will be N x N)
        L=8*np.pi, # physical size: domain side length (8π by default)
        dt=1e-2, # time step: time increment per simulation step
        nsteps=16000, # number of time steps to run
        early_stage=50, # number of early-stage steps to use dynamic snapshots (0 to disable)
        c0=0.0, # initial average concentration
        noise=1e-5, # initial noise amplitude (small random perturbation)
        save_every=1000, # snapshot save interval (save every `save_every` steps)
        sample_every=20, # mode sampling interval (sample tracked Fourier modes every `sample_every` steps)
        track_modes=[(3, 0),(3, 3), (5, 0), (5, 5)], # modes to track: list of (nx, ny) Fourier mode indices to record
    )
