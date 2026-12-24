import numpy as np
# ==============================================================================
# 解析反投影重建：DAS / UBP
# ------------------------------------------------------------------------------
# 两个函数都是纯 numpy 实现，不依赖 k-Wave，不读写文件、不画图、不归一化。
# 输入 sinogram 形状固定为 [N, T]：第 k 行 = 第 k 个探头的时间序列（与
# TrianglePATSimulator2D.forward 的输出、MATLAB 的 sensor_data 逐行逐列对应），
# 行序就是 k-Wave makeCartCircle 的点序；第 n 列对应时刻 t = n*dt。
# 输出为 [H, W] 的浮点图，第 i 行对应 x 坐标、第 j 列对应 y 坐标（与 k-Wave
# 网格的第 1、2 维一致），绝对幅度没有定量意义，使用前请自行归一化。
#
# 默认参数与 sensor_data_generation_50Mhz.m / once_kwave_forward_50HZ.m 一致：
#   c = 1500 m/s, fs = 20 MHz, R = 19 mm, 512 个探头, dx = 40 mm / 506, 256x256
# 所以同一套参数正演得到的 sinogram 可以直接喂进来；换了正演参数时，要么把
# fs / sensor_radius / dx 等改成一样的，要么直接传 sim=pat 让函数自动读取。
#
# 两个算法：
#   DAS  p0(r) = (1/2pi) * sum_k p_k( |r - r_k| / c )                 延迟求和
#   UBP  p0(r) = (1/2pi) * sum_k Omega_k(r) * [ 2 p_k(t_k) - t_k * dp_k/dt(t_k) ]
#        t_k = |r - r_k| / c，Omega_k(r) 是第 k 个探头元在 r 点张开的平面角
#        Omega_k = dtheta * (R^2 - r_k·r) / |r - r_k|^2（在圆心处所有探头之和为 2pi）。
# 这是 Xu & Wang (PRE 2005) / Dean-Ben 等 (PMB 2012) 的通用反投影公式。
# 它在三维（平面 / 球面 / 柱面探测）下是精确的；对 k-Wave 2D 仿真得到的
# 真二维数据只是近似（二维的精确反演需要非局部滤波），导数项会放大高频，
# 实测在 2D 数据上图像反而比 DAS 差，这是公式本身的性质，不是实现错误。
# ==============================================================================


def _make_cart_circle(radius, num_points, center=(0.0, 0.0), arc_angle=2 * np.pi):
    """复刻 k-Wave makeCartCircle 的点序与角步长。
    angles = (0:N-1)*arc/N + pi/2（完整圆）；坐标 [R*cos(angles); R*sin(-angles)]。
    返回 xs, ys（形状 [N]）和相邻探头的角间隔 dtheta [rad]。
    """
    num_points = int(num_points)
    if num_points < 2:
        raise ValueError("探头数至少为 2")
    if abs(float(arc_angle) - 2 * np.pi) < 1e-12:
        angles = np.arange(num_points, dtype=np.float64) * (2 * np.pi / num_points)
        dtheta = 2 * np.pi / num_points
    else:
        angles = np.arange(num_points, dtype=np.float64) * (float(arc_angle) / (num_points - 1))
        dtheta = float(arc_angle) / (num_points - 1)
    angles = angles + np.pi / 2
    xs = float(center[0]) + float(radius) * np.cos(angles)
    ys = float(center[1]) - float(radius) * np.sin(angles)
    return xs, ys, dtheta


def _resolve_geometry(sinogram, *, sim, sound_speed, fs, dt, sensor_radius, sensor_angle,
                      center, sensor_xy, dx, dy, recon_size, time_offset, interp):
    """把关键字参数整理成几何字典；给了 sim 就以 sim 为准。"""
    S = np.asarray(sinogram, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"sinogram 应为二维 [N, T]，实际维度 {S.ndim}")
    n, T = S.shape
    if n < 2 or T < 2:
        raise ValueError(f"sinogram 尺寸异常 {S.shape}，应为 [探头数, 时间步]")
    S = np.ascontiguousarray(S)

    if sim is not None:
        c = float(sim.sound_speed)
        dt = float(sim.dt)
        fs = 1.0 / dt
        dx = float(sim.dx)
        dy = float(sim.dy)
        H, W = int(sim.image_size_x), int(sim.image_size_y)
        expected = (int(sim.num_sensor_points), int(sim.timestep))
        if S.shape != expected:
            raise ValueError(f"sim 期望 sinogram 形状 {expected}，实际 {S.shape}；"
                             f"数据来自别处时请不要传 sim，直接给物理参数")
        if sensor_xy is None:
            cart = np.asarray(sim.cart_sensor_mask, dtype=np.float64)
            if cart.shape != (2, n):
                raise ValueError(f"sim.cart_sensor_mask 形状应为 (2, {n})，实际 {cart.shape}")
            sensor_xy = (cart[0], cart[1])
        sensor_radius = float(sim.sensor_radius)
        sensor_angle = float(sim.sensor_angle)
    else:
        c = float(sound_speed)
        if dt is not None:
            dt = float(dt)
            fs = 1.0 / dt
        else:
            fs = float(fs)
            dt = 1.0 / fs
        dx = float(dx)
        dy = dx if dy is None else float(dy)
        if isinstance(recon_size, (int, np.integer)):
            H = W = int(recon_size)
        else:
            H, W = int(recon_size[0]), int(recon_size[1])
        if H < 1 or W < 1:
            raise ValueError("recon_size 必须为正整数或 (H, W)")
        if not (c > 0 and fs > 0 and dx > 0 and dy > 0 and sensor_radius > 0):
            raise ValueError("sound_speed / fs / sensor_radius / dx / dy 必须为正")

    if interp not in ("nearest", "linear"):
        raise ValueError("interp 只能是 'nearest'（复刻 MATLAB 的 round 取整）/ 'linear'")

    if sensor_xy is not None:
        xy = np.asarray(sensor_xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[0] != 2 or xy.shape[1] != n:
            raise ValueError(f"sensor_xy 形状应为 (2, {n})，实际 {xy.shape}")
        xs, ys = np.ascontiguousarray(xy[0]), np.ascontiguousarray(xy[1])
        if abs(float(sensor_angle) - 2 * np.pi) < 1e-12:
            dtheta = 2 * np.pi / n
        else:
            dtheta = float(sensor_angle) / (n - 1)
    else:
        xs, ys, dtheta = _make_cart_circle(sensor_radius, n, center, sensor_angle)

    return S, dict(c=c, fs=fs, dt=dt, dx=dx, dy=dy, H=H, W=W, n=n, T=T,
                   xs=xs, ys=ys, R=float(sensor_radius),
                   center=(float(center[0]), float(center[1])),
                   dtheta=float(dtheta), time_offset=float(time_offset))


def _sample_time(sig, tau, interp):
    """按（可为小数的）采样序号 tau 取一维信号 sig 的值。"""
    T = sig.shape[-1]
    if interp == "nearest":
        idx = np.floor(tau + 0.5).astype(np.intp)       # MATLAB round(x) = floor(x+0.5)
        return sig[np.clip(idx, 0, T - 1)]
    i0 = np.floor(tau).astype(np.intp)
    w = tau - i0
    i0 = np.clip(i0, 0, T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    w = np.clip(w, 0.0, 1.0)
    return (1.0 - w) * sig[i0] + w * sig[i1]


def _pixel_axis(count, spacing):
    """与 once_DAS.m 的 coord = (-N/2 : N/2-1)*dx 一致。"""
    return (np.arange(count, dtype=np.float64) - count // 2) * spacing


def _time_derivative(p, dt, method="fft"):
    """沿时间轴（第 2 维）求 dp/dt。

    'fft'      频域求导，末尾补零到不小于 2T 的 2 的幂，减少周期延拓的卷绕误差；
    'gradient' np.gradient 中心差分，边界为单边差分。
    """
    T = p.shape[1]
    if method == "fft":
        n = 1 << int(2 * T - 1).bit_length()
        f = np.fft.rfftfreq(n, d=dt)
        return np.fft.irfft(2j * np.pi * f * np.fft.rfft(p, n=n, axis=1), n=n, axis=1)[:, :T]
    if method == "gradient":
        return np.gradient(p, dt, axis=1)
    raise ValueError("derivative 只能是 'fft' / 'gradient'")


def das_backward(
        sinogram,
        *,
        sound_speed=1500.0,
        fs=46e6,
        dt=None,
        sensor_radius=32.5e-3,
        sensor_angle=2 * np.pi,
        center=(0.0, 0.0),
        sensor_xy=None,
        dx=72e-3 / 600,
        dy=None,
        recon_size=256,
        time_offset=0.0,
        interp="linear",
        sim=None,
):
    """延时求和（Delay-And-Sum）反投影：sinogram [N, T] -> 图像 [H, W]。

    p0(r) = (1/2pi) * sum_k p_k( |r - r_k| / c )

    参数（全部是关键字参数，默认值与课题组的 2D 正演脚本一致）
    ------------------------------------------------------------
    sound_speed   声速 [m/s]，默认 1500
    fs            采样率 [Hz]，默认 20e6；给了 dt 则以 dt 为准
    sensor_radius 环形探头半径 [m]，默认 19e-3
    sensor_angle  探头张角 [rad]，默认 2*pi（完整圆环）；非完整圆弧时两端点都包含
    center        探头圆心相对重建网格中心的偏移 [m]，默认 (0, 0)
    sensor_xy     直接给出 (2, N) 的探头物理坐标 [m]；给了就忽略上面的圆弧参数
    dx, dy        重建像素间距 [m]，默认 40e-3/506（= 正演网格间距，与 p0 像素一一对应）
    recon_size    重建图边长或 (H, W)，默认 256
    time_offset   采样序号偏移（单位：采样点，可为小数），默认 0。
                  取样序号 = |r - r_k| / (c*dt) + time_offset。
                  k-Wave 的数值色散会让波前略微提前或滞后，需要时可以微调（例如 -1）。
    interp        'linear'（默认，在飞行时间上线性插值）或 'nearest'（复刻 once_DAS.m
                  的 round 取整）。interp='nearest' 且 time_offset=0 时与 once_DAS.m 逐元素一致。
    sim           可选：传 TrianglePATSimulator2D / NearestPATSimulator2D 实例，
                  自动采用它的 c、dt、dx、dy、图像尺寸和探头坐标，避免手填出错

    返回
    ----
    np.ndarray, shape [H, W]，未归一化。除以 2*pi 只是为了和 MATLAB 脚本保持同一比例。
    """
    S, g = _resolve_geometry(
        sinogram, sim=sim, sound_speed=sound_speed, fs=fs, dt=dt,
        sensor_radius=sensor_radius, sensor_angle=sensor_angle, center=center,
        sensor_xy=sensor_xy, dx=dx, dy=dy, recon_size=recon_size,
        time_offset=time_offset, interp=interp,
    )
    x = _pixel_axis(g["H"], g["dx"])[:, None]
    y = _pixel_axis(g["W"], g["dy"])[None, :]
    rec = np.zeros((g["H"], g["W"]), dtype=np.float64)
    for k in range(g["n"]):
        dist = np.sqrt((x - g["xs"][k]) ** 2 + (y - g["ys"][k]) ** 2)
        rec += _sample_time(S[k], dist / (g["c"] * g["dt"]) + g["time_offset"], interp)
    return rec / (2 * np.pi)


def ubp_backward(
        sinogram,
        *,
        sound_speed=1500.0,
        fs=46e6,
        dt=None,
        sensor_radius=32.5e-3,
        sensor_angle=2 * np.pi,
        center=(0.0, 0.0),
        sensor_xy=None,
        dx=72e-3 / 600,
        dy=None,
        recon_size=256,
        time_offset=0.0,
        interp="linear",
        derivative="fft",
        apply_weight=True,
        sim=None,
):
    """通用反投影（Universal Back-Projection）：sinogram [N, T] -> 图像 [H, W]。

    p0(r) = (1/2pi) * sum_k Omega_k(r) * [ 2 p_k(t_k) - t_k * dp_k/dt(t_k) ],   t_k = |r - r_k| / c
    Omega_k(r) = dtheta * (R^2 - r_k·r) / |r - r_k|^2   （第 k 个探头元在 r 点张开的平面角）

    物理参数与 das_backward 完全相同，另外多三个开关：
    derivative     'fft'（默认，频域求导）或 'gradient'（时域中心差分）
    apply_weight   True（默认）乘上 Omega_k 立体角权重；False 则所有探头等权。
                   UBPxiantu_tuxiang.m 算出了这个权重却没有用上，等价于 False。
    time_offset    只影响取样序号；公式里的 t_k 始终是几何飞行时间 |r - r_k| / c。

    注意：该公式在三维是精确的，对 k-Wave 2D 仿真得到的真二维数据只是近似，
    导数项会放大高频，实际效果通常不如 das_backward，适合用来做对比实验。
    """
    if derivative not in ("fft", "gradient"):
        raise ValueError("derivative 只能是 'fft' / 'gradient'")
    S, g = _resolve_geometry(
        sinogram, sim=sim, sound_speed=sound_speed, fs=fs, dt=dt,
        sensor_radius=sensor_radius, sensor_angle=sensor_angle, center=center,
        sensor_xy=sensor_xy, dx=dx, dy=dy, recon_size=recon_size,
        time_offset=time_offset, interp=interp,
    )
    dp = _time_derivative(S, g["dt"], derivative)
    R = g["R"]
    cx, cy = g["center"]
    # 像素坐标相对于探头圆心
    px = _pixel_axis(g["H"], g["dx"])[:, None] - cx
    py = _pixel_axis(g["W"], g["dy"])[None, :] - cy
    rec = np.zeros((g["H"], g["W"]), dtype=np.float64)
    for k in range(g["n"]):
        rx = g["xs"][k] - cx          # 探头相对圆心的向量，模长为 R
        ry = g["ys"][k] - cy
        dist = np.sqrt((px - rx) ** 2 + (py - ry) ** 2)
        t_k = dist / g["c"]                                   # 几何飞行时间 [s]
        tau = t_k / g["dt"] + g["time_offset"]                # 取样序号
        bp = 2.0 * _sample_time(S[k], tau, interp) - t_k * _sample_time(dp[k], tau, interp)
        if apply_weight:
            with np.errstate(divide="ignore", invalid="ignore"):
                omega = g["dtheta"] * (R * R - (rx * px + ry * py)) / dist ** 2
            omega[~np.isfinite(omega)] = g["dtheta"]         # 像元正好落在探头上时的极限值
            rec += omega * bp
        else:
            rec += bp
    return rec / (2 * np.pi)


if __name__ == "__main__":
    from PIL import Image
    from .KwavePAT2DTools import *
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from matplotlib import pyplot as plt
    image = Image.open(r"E:\PAT_Datasets\MyDataSet\DRIVE\image\01_manual1.png")
    image = image.resize((256, 256))
    image = np.asarray(image)
    image = (image - image.min()) / (image.max() - image.min())
    pat = TrianglePATSimulator2D(device="gpu", timestep=1100, smooth_p0=False, p0_restore_max=False, pml_inside=False,
                                 apply_frequency_response=False, strict_adjoint=True, fs=80e6)
    sinogram = pat.forward(image)
    # sinogram = (sinogram - sinogram.min()) / (sinogram.max() - sinogram.min())
    back1 = pat.time_reverse(sinogram)
    back2 = pat.adjoint(sinogram=sinogram)
    # 解析反投影：c、dt、dx、图像尺寸、探头坐标都直接从 pat 读取
    das = das_backward(sinogram, sim=pat)
    ubp = ubp_backward(sinogram, sim=pat)
    das = (das - das.min()) / (das.max() - das.min())
    ubp = (ubp - ubp.min()) / (ubp.max() - ubp.min())
    for name, back in zip(["时间反转", "伴随矩阵", "DAS", "UBP"], [back1, back2, das, ubp]):
        psnr = peak_signal_noise_ratio(back, image, data_range=1.)
        ssim = structural_similarity(back, image, data_range=1.)
        print(f"{name}： PSNR:{psnr:.2f}dB, SSIM:{ssim:.4f}")
    fig, axis = plt.subplots(1, 5)
    for ax_, title, img in zip(axis, ["GT", "time_reverse", "adjoint", "DAS", "UBP"],
                               [image, back1, back2, das, ubp]):
        ax_.imshow(img, cmap="gray")
        ax_.set_title(title)
        ax_.axis("off")
    plt.show()
