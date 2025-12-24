import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftfreq, fftshift
import datetime

def ch_simulate(N=128, L=2*np.pi, dt=1e-2, nsteps=800, c0=0.0, noise=0.02, save_every=200):
    dx = L / N

    # 初始场 avg c0 + noise
    c = c0 + noise * (2*np.random.rand(N, N) - 1)

    # 波数网格周期边界FFT
    kx = 2*np.pi * fftfreq(N, d=dx)
    ky = 2*np.pi * fftfreq(N, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    
    kx_shift = np.fft.fftshift(kx)
    ky_shift = np.fft.fftshift(ky)
    
    print(np.shape(KX), np.shape(KY))
    
    k2 = KX**2 + KY**2
    k4 = k2**2
    
    # calculate critical wave length
    
    fpp = 3*(c0**2) - 1  # second derivative of free energy density
    
    kc=np.nan
    km=np.nan
    
    if fpp < 0:
        kc = np.sqrt(-fpp)
        km = np.sqrt(-fpp / 2.0)
        lambda_c = 2*np.pi / kc
        lambda_m = 2*np.pi / km

        print("=== Linear theory (spinodal) ===")
        print(f"c0 = {c0}")
        print(f"f''(c0) = {fpp:.6f} < 0 -> unstable band: 0 < k < kc")
        print(f"kc = {kc:.6f}  -> critical wavelength lambda_c = {lambda_c:.6f}")
        print(f"km = {km:.6f}  -> fastest-growing wavelength lambda_m = {lambda_m:.6f}")
    else:
        print("=== Linear theory ===")
        print(f"c0 = {c0}")
        print(f"f''(c0) = {fpp:.6f} >= 0 -> linearly stable (no spontaneous spinodal decomposition)")
    
    #folder_name = f"snap_N{N}_L{L:.1f}_dt{dt:.1e}_nsteps{nsteps}_c0{c0:.2f}_noise{noise:.2f}"
    folder_name = datetime.datetime.now().strftime("snap_%Y%m%d_%H%M%S")
    
    # ===== track two specific Fourier modes to show λ<λc decays and λ>λc grows =====
    track_modes = [(3, 0), (5, 0)]   # (nx, ny)
    amp_hist = {m: [] for m in track_modes}
    t_hist = []

    # 每隔多少步采样一次幅度（不要太稀，否则曲线不清楚）
    sample_every = 20

    save_snapshot(c, 0, folder_name)
    nc = kc * L / (2*np.pi) 
    save_spectrum2d_naxes(c, 0, folder_name,  N, nc=nc)

    for step in range(1, nsteps + 1):

        # 标准更新: c_new = c + dt * (∇^2(c^3 - c) - ∇^4 c)
        '''
        # RHS在k空间（显式）
        rhs_hat = -k2 * nonlin_hat - k4 * c_hat

        # 显式更新
        c_hat_new = c_hat + dt * rhs_hat
        c = np.real(ifft2(c_hat_new))
        '''
        # 这种方法是不可取的，因为时间步长受限于稳定性条件，必须要非常小，1会导致计算量大增，2会导致数值不稳定。例如k4项会导致高频振荡不稳定。
        # 正确的方法是使用半隐式方法，如下所示：
        # 半隐式更新：c_t = ∇^2(c^3-c) - ∇^4 c
        # 缘由：如果我们不分离线性和非线性项，直接显式更新，会导致数值不稳定，尤其是高频成分。
        # 做法：将线性部分（-∇^4 c）隐式处理，非线性部分（∇^2(c^3 - c)）显式处理。
        
        c_hat = fft2(c)
        nonlin_hat = fft2(c**3 - c)
        
        c_hat_new = (c_hat - dt * k2 * nonlin_hat) / (1.0 + dt * k4)
        c = np.real(ifft2(c_hat_new)) # 理论上是real的，但是由于浮点数误差，可能会有微小的虚部，取实部，防止误差累积
        
        # ===== sample amplitude of chosen modes =====
        if step % sample_every == 0:
            chat = fft2(c - np.mean(c))  # 去掉均值，避免k=0影响
            t_hist.append(step * dt)
            for (nx, ny) in track_modes:
                amp = np.abs(chat[nx, ny]) / (N*N)  # 相对幅度，比较增长/衰减足够
                amp_hist[(nx, ny)].append(amp)
                
        if step % save_every == 0:
            print(f"step={step:04d}, t={step*dt:.3f}, mean(c)={np.mean(c):+.6e}")
            print(c.min(), c.max(), c.std())
            save_snapshot(c, step, folder_name)
            save_spectrum2d_naxes(c, step, folder_name,  N, nc=nc)
    # ===== plot mode amplitude vs time =====
    t_hist_arr = np.array(t_hist)

    plt.figure()
    for (nx, ny) in track_modes:
        k_mag = (2*np.pi / L) * np.sqrt(nx*nx + ny*ny)
        lam = 2*np.pi / k_mag
        label = f"mode=({nx},{ny}), k={k_mag:.3f}, λ={lam:.3f}"
        plt.semilogy(t_hist_arr, np.array(amp_hist[(nx, ny)]), label=label)

        # 顺便打印它在理论上应该增长还是衰减
        if fpp < 0:
            sigma = (-fpp)*(k_mag**2) - (k_mag**4)  # sigma(k) = -f'' k^2 - k^4
            trend = "GROW" if sigma > 0 else "DECAY"
            print(f"[check] {label}: sigma={sigma:+.4e} -> {trend} (kc={kc:.3f}, λc={lambda_c:.3f})")

    plt.xlabel("t")
    plt.ylabel("Amplitude of Fourier mode |c_hat(nx,ny)|")
    plt.title(f"Critical wavelength demo (λc={lambda_c:.3f} if spinodal)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"./{folder_name}/mode_amplitude_vs_time.png", dpi=150)
    plt.close()

    return c


import os
def save_snapshot(c, step, folder):
    if not os.path.exists(folder):
        os.makedirs(folder)
    plt.figure()
    plt.imshow(c, origin="lower", vmin=-1, vmax=1, cmap="viridis")
    plt.colorbar()
    plt.title(f"relative c(x,y), step={step}")
    plt.tight_layout()
    plt.savefig(f"./{folder}/snap_{step:04d}.png", dpi=150)
    plt.close()
def save_spectrum2d_naxes(c, step, folder, N, nc=None, zoom=True):
    c0 = c - np.mean(c)
    chat = fft2(c0)
    S2 = np.abs(chat)**2 / c.size
    S2 = fftshift(S2)
    img = np.log10(S2 + 1e-30)

    # n 轴：[-N/2, ..., N/2-1]
    n = np.arange(-N//2, N//2)
    extent = [n[0], n[-1], n[0], n[-1]]

    # 让对比度更清楚：用分位数裁剪（不然亮点很容易“淹没”）
    vmin = np.percentile(img, 5)
    vmax = np.percentile(img, 99.5)

    def draw_circle_and_label():
        if nc is not None and np.isfinite(nc):
            th = np.linspace(0, 2*np.pi, 500)
            plt.plot(nc*np.cos(th), nc*np.sin(th), '--', linewidth=2)  # 线画粗一点
            plt.text(0.02, 0.98, f"nc={nc:.2f}", transform=plt.gca().transAxes,
                     va='top')

    # ===== 全局图 =====
    plt.figure()
    plt.imshow(img, origin="lower", extent=extent, aspect="equal",
               vmin=vmin, vmax=vmax, cmap="magma")
    plt.colorbar(label="log10(|c_hat|^2)")
    plt.xlabel("n_x")
    plt.ylabel("n_y")
    plt.title(f"2D spectrum (n-axes), step={step}")
    draw_circle_and_label()
    plt.tight_layout()
    plt.savefig(f"./{folder}/spec_naxes_{step:04d}.png", dpi=150)
    plt.close()

    # ===== 放大图：只看临界圆附近 =====
    if zoom and (nc is not None) and np.isfinite(nc):
        # 放大范围：建议看 3*nc（或最少给个下限避免太小）
        nlim = int(max(20, np.ceil(3*nc)))  # 例如 nc=16 -> nlim=48
        plt.figure()
        plt.imshow(img, origin="lower", extent=extent, aspect="equal",
                   vmin=vmin, vmax=vmax, cmap="magma")
        plt.xlim(-nlim, nlim)
        plt.ylim(-nlim, nlim)
        plt.colorbar(label="log10(|c_hat|^2)")
        plt.xlabel("n_x")
        plt.ylabel("n_y")
        plt.title(f"2D spectrum ZOOM (±{nlim}), step={step}")
        draw_circle_and_label()
        plt.tight_layout()
        plt.savefig(f"./{folder}/spec_naxes_zoom_{step:04d}.png", dpi=150)
        plt.close()

# thanks to semi-implicit method, we can use larger time step rather than ~dt=1e-6
# ch_simulate(N=256, L=8*np.pi, dt=1e-2, nsteps=16000,c0=-0.4, noise=0.02, save_every=1000)
ch_simulate(N=256, L=8*np.pi, dt=1e-2, nsteps=8000,c0=-0, noise=1e-5, save_every=1000)
