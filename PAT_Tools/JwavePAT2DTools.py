# -*- coding: utf-8 -*-
"""基于 j-Wave / JAX 的纯 PAT 仿真算子平台（2D）。

这个类只负责数值仿真，**不读写任何文件、不画图**。输入 numpy 数组，输出 numpy 数组。
所有物理计算都交给 j-Wave 的官方封装：

    正演        jwave.acoustics.time_varying.simulate_wave_propagation
                （PSTD / k-space 伪谱法，等价于 kspaceFirstOrderND）
    探头记录    jwave.geometry.bli_function —— 带限插值（Band-Limited Interpolant），
                伪谱法波场本身就是带限的，这是最自然的离网格采样方式
    初始压平滑  jwave.signal_processing.smooth（Blackman 窗谱滤波，求解器内置）
    逆时传播    复用 jwave 的 momentum_conservation_rhs / mass_conservation_rhs /
                pressure_from_density 以及 jwave 的 PML（td_pml_on_grid）和 k-space 算子；
                仅因为官方 simulate_wave_propagation 不返回末状态（否则要记录全程 p 场），
                这里用一个很薄的 lax.scan 把官方更新公式串起来。
    精确伴随    可选 exact=True：jax.vjp，机器精度级别的离散伴随（含 PML 的精确转置）。
                vjp 的对象是与官方求解器格式完全相同的正演（见 _forward_single_tr 的说明）。

三个开放接口（唯一对外 API，支持 batch）
----------------------------------------
    forward(gt)                  gt  [H, W] / [B, H, W]    ->  sinogram  [N, T] / [B, N, T]
    adjoint(sinogram)           sino [N, T] / [B, N, T]    ->  image     [H, W] / [B, H, W]
    time_reverse(sinogram)      sino [N, T] / [B, N, T]    ->  image     [H, W] / [B, H, W]

N = num_sensor_points（默认 512），T = timestep（默认 512），[H, W] = image_size_x × image_size_y。
forward 的输出可以直接传给另外两个算子，三者共用同一套通道顺序：第 k 行是第 k 个探头点
（与 k-Wave make_cart_circle 相同：从正上方起顺时针均匀分布）。

算子定义
--------
    forward      A = B · M · G · S · P
                 P  把 [H, W] 图像零填充到完整网格（并平移到中心）
                 S  Blackman 谱平滑（jwave.smooth，smooth_p0=True 时）
                 G  j-Wave 时间推进（初始声压 p0，t=0 速度为 0）
                 M  带限插值记录，p(r_k, t_n)，n = 1..T（每个时间步之后记录）
                 B  探头高斯带通（apply_frequency_response=True 时，沿时间轴）
    adjoint      Aᵀ = Pᵀ · Sᵀ · Gᵀ · Mᵀ · Bᵀ
                 B、S 都是实对称算子（Bᵀ=B，Sᵀ=S），Pᵀ 就是中心裁剪。
                 Gᵀ 用「逆时注入」实现：把 sinogram 时间翻转后，以「加性声压增量」
                 Δp(r,t) = Σ_k s_k(t)·w_k(r) 注入（w_k 为记录插值核，即 Mᵀ），
                 再用 jwave 的更新公式逆时传播 T+1 步，取第 T、T+1 步压力场的平均。
                 这是对 jwave 离散格式逐项推导并用 jax.vjp 数值验证过的精确转置
                 （无 PML 时 <Ax,y> == <x,Aᵀy> 残差 ~1e-14；有 PML 时残差见
                 check_adjoint）。比 exact=True 快约 3 倍。
    time_reverse 时间反转重建：同样注入时间翻转的 sinogram，取逆时传播第 T 步的声压场。
                 TR 不是伴随算子，但记录/注入几何与 forward 完全一致。

与 PAT_Tools/KwavePAT2DTools.py 的参数对应
------------------------------------------
    相同含义、直接沿用：image_size_x/y, grid_size_x/y, x, y, sound_speed, density,
        sensor_radius, num_sensor_points, sensor_angle, center_freq, bandwidth, fs,
        timestep, device, dtype, smooth_p0, apply_frequency_response, crop_output, verbose
    pml_size_x / pml_size_y : jwave 的 PML 四边等厚，两个值必须相等（或只给一个）
    pml_alpha               : 映射为 jwave td_pml_on_grid 的 alpha_max（吸收强度）
    pml_inside              : 删除。jwave 的 PML 永远在计算网格内部（等价于 True），
                              整个 grid_size 就是含 PML 的总网格。
    p0_restore_max          : 删除。按峰值重归一化是非线性操作，没有伴随可言。
    strict_adjoint          : 删除，改用 adjoint(sinogram, exact=True) 得到机器精度伴随。
    新增 checkpoint         : jwave 的 TimeWavePropagationSettings.checkpoint（反向传播省内存）

坐标约定：全程 Python 行优先，网格坐标 (arange(N) - N//2)·d，没有任何转置/重排参数。

device
------
    device="auto"  使用 JAX 默认设备
    device="cpu" / "gpu" / "gpu:1"  指定设备；内部用 jax.device_put 把输入放到该设备，
    JIT 编译后的算子直接在该设备上执行（生产服务器装好 jax[cuda] 后无需改代码）。
    指定的设备不存在时给出警告并回退到 auto。

dtype
----
    dtype=np.float64（默认）会在构造时打开 jax_enable_x64；np.float32 则保持 JAX 默认。

用法示例
--------
    sim = JwavePATSimulator2D(device="gpu")
    gt = ...                                        # (256, 256) 或 (B, 256, 256)
    sino = sim.forward(gt)                          # [N, T] / [B, N, T]
    rec_tr = sim.time_reverse(sino)                 # [H, W] / [B, H, W]
    rec_adj = sim.adjoint(sino)                     # [H, W] / [B, H, W]
    rec_exact = sim.adjoint(sino, exact=True)       # 精确离散伴随（jax.vjp）

注意：默认几何（40 mm 域 / 512 点 r=19 mm 环 / PML=20 格）下探头环落在 PML 吸收层内，
这是沿用原 MATLAB 脚本的参数；此时逆时注入伴随仍有小残差，需要严格伴随时请用
exact=True，或把 sensor_radius 缩小 / x 增大让探头环离开 PML。
"""

from __future__ import annotations
import os
import time
import warnings

import numpy as np

import jax
import jax.numpy as jnp
from jaxdf import Domain, FourierSeries

from jwave.geometry import Medium, TimeAxis, bli_function
from jwave.acoustics.time_varying import (
    simulate_wave_propagation,
    TimeWavePropagationSettings,
    momentum_conservation_rhs,
    mass_conservation_rhs,
    pressure_from_density,
)
from jwave.acoustics.pml import td_pml_on_grid
from jwave.signal_processing import smooth
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
__all__ = ["JwavePATSimulator2D"]


def _gaussian_bandpass(sino, fs, center_freq, bandwidth):
    """探头频率响应：沿时间轴的高斯带通（与 k-Wave gaussian_filter 定义相同）。

    滤波核是实偶对称的，所以这个算子自伴：Bᵀ = B，forward 和 adjoint 共用同一个函数。
    """
    n = sino.shape[-1]
    f = jnp.fft.fftfreq(n, d=1.0 / fs)
    sigma2 = (bandwidth / 100.0 * center_freq / (2.0 * np.sqrt(2.0 * np.log(2.0)))) ** 2
    g = jnp.maximum(
        jnp.exp(-((f - center_freq) ** 2) / (2.0 * sigma2)),
        jnp.exp(-((f + center_freq) ** 2) / (2.0 * sigma2)),
    )
    return jnp.real(jnp.fft.ifft(jnp.fft.fft(sino, axis=-1) * g, axis=-1))


class JwavePATSimulator2D:
    """三个 PAT 算子（forward / adjoint / time_reverse），基于 j-Wave 求解器，支持 batch。

    记录用 jwave 的带限插值 M，注入用它的精确转置 Mᵀ；adjoint 是 forward 的离散转置。
    """

    interpolation = "band_limited"
    def __init__(
            self,
            image_size_x=256,
            grid_size_x=600,
            x=72e-3,
            pml_size_x=20,
            image_size_y=None,
            grid_size_y=None,
            y=None,
            pml_size_y=None,
            sound_speed=1500,
            density=1000,
            sensor_radius=32.5e-3,
            num_sensor_points=512,
            sensor_angle=2 * np.pi,
            center_freq=3.3e6,
            bandwidth=120,
            fs=46e6,
            timestep=2000,
            device="auto",
            dtype=np.float32,
            pml_alpha=2.0,
            smooth_p0=False,
            apply_frequency_response=True,
            crop_output=True,
            checkpoint=True,
            verbose=False,
    ):
        # ---- 精度：float64 需要打开 JAX 的 x64（必须在创建任何 jax 数组之前） ----
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError(f"dtype 只支持 np.float32 / np.float64，实际为 {dtype}")
        if self.dtype == np.float64 and not jax.config.read("jax_enable_x64"):
            jax.config.update("jax_enable_x64", True)
        self._jnp_dtype = jnp.float64 if self.dtype == np.float64 else jnp.float32

        # ---- 几何 ----
        self.image_size_x = int(image_size_x)
        self.grid_size_x = int(grid_size_x)
        self.dx = x / self.grid_size_x
        self.image_size_y = int(image_size_y) if image_size_y is not None else self.image_size_x
        self.grid_size_y = int(grid_size_y) if grid_size_y is not None else self.grid_size_x
        y = x if y is None else y
        self.dy = y / self.grid_size_y
        self.pml_size_x = int(pml_size_x)
        self.pml_size_y = int(pml_size_y) if pml_size_y is not None else self.pml_size_x
        self.x, self.y = x, y

        if (self.grid_size_x - self.image_size_x) % 2 or (self.grid_size_y - self.image_size_y) % 2:
            raise ValueError("grid_size 与 image_size 的差必须为偶数")
        self.half_extra_grid_x = (self.grid_size_x - self.image_size_x) // 2
        self.half_extra_grid_y = (self.grid_size_y - self.image_size_y) // 2
        if min(self.half_extra_grid_x, self.half_extra_grid_y) < max(self.pml_size_x, self.pml_size_y):
            raise ValueError("PML 必须位于样品之外：请增大 grid_size 或减小 pml_size")
        if x < sensor_radius * 2 or y < sensor_radius * 2:
            raise ValueError("计算域小于探头直径，请增大 x/y 或减小 sensor_radius")
        if self.pml_size_x != self.pml_size_y:
            raise NotImplementedError("jwave 的 PML 四边等厚，pml_size_x 与 pml_size_y 必须相等")
        self.pml_size = self.pml_size_x

        # ---- 物理参数 ----
        self.sound_speed = sound_speed
        self.density = density
        self.sensor_radius = sensor_radius
        self.num_sensor_points = int(num_sensor_points)
        self.sensor_angle = sensor_angle
        self.center_freq = center_freq
        self.bandwidth = bandwidth
        self.fs = fs
        self.dt = 1.0 / fs
        self.timestep = int(timestep)

        self.smooth_p0 = bool(smooth_p0)
        self.apply_frequency_response = bool(apply_frequency_response)
        self.crop_output = bool(crop_output)
        self.checkpoint = bool(checkpoint)
        self.verbose = bool(verbose)
        self.pml_alpha = float(pml_alpha)

        self.device = self._resolve_device(device)

        if np.ndim(sound_speed) == 0:
            c_max = float(sound_speed)
        else:
            c_max = float(np.max(sound_speed))
        self.cfl = self.dt * c_max / min(self.dx, self.dy)
        if self.cfl > 2.0 / (np.pi * np.sqrt(2)):
            warnings.warn(
                f"CFL={self.cfl:.3f} 偏高。k-space 色散会给离散伴随留下残差；"
                f"可以增大fs， 减小grid_sizex/y, 增大x/y"
                f"若追求严格数学伴随，建议 fs=80e6 且 timestep=2048（保持总时长）。",
                RuntimeWarning,
            )
        pml_edge_x = self.x / 2 - self.pml_size * self.dx
        pml_edge_y = self.y / 2 - self.pml_size * self.dy
        if sensor_radius >= min(pml_edge_x, pml_edge_y):
            warnings.warn(
                f"探头环 r={sensor_radius * 1e3:.2f} mm 落在 PML 吸收层内（PML 内边界 "
                f"{min(pml_edge_x, pml_edge_y) * 1e3:.2f} mm）。逆时注入伴随会有小残差；"
                f"需要严格伴随请用 adjoint(..., exact=True)，或缩小 sensor_radius / 增大 x。",
                RuntimeWarning,
            )

        # ---- jwave 对象：网格、介质、时间轴、求解器参数 ----
        self.domain = Domain((self.grid_size_x, self.grid_size_y), (self.dx, self.dy))
        if np.ndim(sound_speed) == 0:
            c0 = float(sound_speed)
        else:
            c0 = jnp.asarray(np.asarray(sound_speed, dtype=np.float64), dtype=self._jnp_dtype)
            if c0.shape != (self.grid_size_x, self.grid_size_y):
                raise ValueError("sound_speed 数组形状必须为 (grid_size_x, grid_size_y)")
        self.medium = Medium(
            domain=self.domain,
            sound_speed=c0,
            density=density,
            attenuation=0.0,
            pml_size=self.pml_size,
        )
        # t_end 取 (T-0.5)·dt，保证 ceil(t_end/dt) == T，不受浮点误差影响
        self.time_axis = TimeAxis(dt=self.dt, t_end=(self.timestep - 0.5) * self.dt)
        if int(self.time_axis.Nt) != self.timestep:
            raise ValueError(f"timestep 必须是正整数，实际为 {timestep}")
        self.settings = TimeWavePropagationSettings(
            checkpoint=self.checkpoint, smooth_initial=self.smooth_p0)
        self._params = simulate_wave_propagation.default_params(
            self.medium, self.time_axis, settings=self.settings)
        # 用 jwave 的 td_pml_on_grid 重建 PML，以便暴露 pml_alpha（吸收强度）；
        # 统一转成用户 dtype，避免 float32 的场被 float64 的常量提升
        c_ref = self._params["c_ref"]
        self._params["pml_rho"] = FourierSeries(jnp.asarray(td_pml_on_grid(
            self.medium, self.dt, c0=c_ref, dx=self.dx, coord_shift=0.0,
            alpha_max=self.pml_alpha), dtype=self._jnp_dtype), self.domain)
        self._params["pml_u"] = FourierSeries(jnp.asarray(td_pml_on_grid(
            self.medium, self.dt, c0=c_ref, dx=self.dx, coord_shift=0.5,
            alpha_max=self.pml_alpha), dtype=self._jnp_dtype), self.domain)

        self._build_sensor()
        self._fn_cache = {}

        if self.verbose:
            dev = self.device if self.device is not None else jax.default_backend()
            print(f"[JwavePAT] grid={self.domain.N} dx={self.dx:.3e} m  T={self.timestep}  "
                  f"dt={self.dt:.3e} s  CFL={self.cfl:.3f}  dtype={self.dtype.name}  device={dev}")

    # ------------------------------------------------------------------ #
    # 内部：几何 / 设备
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_device(device):
        if device is None or device == "auto":
            return None
        name = str(device).lower()
        platform, _, idx = name.partition(":")
        if platform == "cuda":
            platform = "gpu"
        if platform not in ("cpu", "gpu"):
            raise ValueError(f"device 只能是 'auto' / 'cpu' / 'gpu' / 'gpu:<idx>'，实际为 {device!r}")
        devs = [d for d in jax.devices() if d.platform == platform]
        if not devs:
            warnings.warn(f"未检测到 {platform} 设备，device 回退到 'auto'。", RuntimeWarning)
            return None
        i = int(idx) if idx else 0
        if i >= len(devs):
            warnings.warn(f"没有编号为 {i} 的 {platform} 设备，device 回退到 {devs[0]}。", RuntimeWarning)
            i = 0
        return devs[i]

    def _build_sensor(self):
        """探头坐标（与 k-Wave make_cart_circle 相同的点序）及其带限插值权重。

        网格坐标 (arange(N) - N//2)·d，索引坐标 = 物理坐标/d + N//2。
        ``self._bx[k, i]``、``self._by[k, j]`` 是第 k 个探头在 x/y 方向的带限插值核：
            M p  :  p(r_k) = Σ_i Σ_j bx[k,i]·by[k,j]·p[i,j]
            Mᵀ s :  q[i,j] = Σ_k s[k]·bx[k,i]·by[k,j]
        两者都用矩阵乘实现，没有 (N, Nx, Ny) 的中间量。
        """
        n = self.num_sensor_points
        n_steps = n if np.isclose(self.sensor_angle, 2 * np.pi) else n - 1
        angles = np.arange(n) * self.sensor_angle / n_steps + np.pi / 2
        xs = self.sensor_radius * np.cos(angles)
        ys = -self.sensor_radius * np.sin(angles)
        self.cart_sensor_mask = np.stack([xs, ys]).astype(np.float64)  # (2, N) [m]

        ux = xs / self.dx + self.grid_size_x // 2
        uy = ys / self.dy + self.grid_size_y // 2
        self.sensor_pos_grid = np.stack([ux, uy])  # (2, N) [index]
        if (ux.min() < 0 or ux.max() > self.grid_size_x - 1
                or uy.min() < 0 or uy.max() > self.grid_size_y - 1):
            raise ValueError("探头点落在计算网格外，请增大 x/y 或减小 sensor_radius")

        grid_x = np.arange(self.grid_size_x, dtype=np.float64)[None, :]
        grid_y = np.arange(self.grid_size_y, dtype=np.float64)[None, :]
        bx = np.asarray(bli_function(jnp.asarray(ux), jnp.asarray(grid_x), self.grid_size_x))
        by = np.asarray(bli_function(jnp.asarray(uy), jnp.asarray(grid_y), self.grid_size_y))
        # 先算 y 方向收缩 (..., Nx, Ny) @ (Ny, N) -> (..., Nx, N)，再乘 bx 求和，避免三维中间量
        self._bx = jnp.asarray(np.ascontiguousarray(bx.T), dtype=self._jnp_dtype)  # (Nx, N)
        self._by = jnp.asarray(np.ascontiguousarray(by.T), dtype=self._jnp_dtype)  # (Ny, N)

    # ------------------------------------------------------------------ #
    # 内部：jax 算子（单样本，纯函数）
    # ------------------------------------------------------------------ #
    def _gather(self, p2d):
        """M：网格压力场 (..., Nx, Ny) -> 探头信号 (..., N)。"""
        tmp = p2d @ self._by          # (..., Nx, N)
        return jnp.einsum("...xn,xn->...n", tmp, self._bx)

    def _scatter(self, s):
        """Mᵀ：探头信号 (..., N) -> 网格源场 (..., Nx, Ny)。与 _gather 精确互易。"""
        return (self._bx * s[..., None, :]) @ self._by.T  # (..., Nx, Ny)

    @staticmethod
    def _zeros_like_lead(x, shape, dtype):
        """全零数组，但带上 x 的（vmap 下隐藏的）batch 维。"""
        seed = x[..., 0, 0] * 0.0  # 逻辑标量，携带 batch 维
        return jnp.zeros(shape, dtype=dtype) + seed.reshape((1,) * len(shape))

    def _pad(self, img):
        """P：把 (..., H, W) 图像零填充到 (..., Nx, Ny)。对 vmap 的 batch 维透明。"""
        p = self._zeros_like_lead(img, (self.grid_size_x, self.grid_size_y), img.dtype)
        a, b = self.half_extra_grid_x, self.half_extra_grid_y
        return p.at[..., a:a + self.image_size_x, b:b + self.image_size_y].set(img)

    def _crop(self, field):
        if not self.crop_output:
            return field
        a, b = self.half_extra_grid_x, self.half_extra_grid_y
        return field[a:a + self.image_size_x, b:b + self.image_size_y]

    def _forward_single(self, img):
        """A·x：图像 (H, W) -> sinogram (N, T)。全部走 jwave 官方求解器。"""
        p0 = FourierSeries(jnp.expand_dims(self._pad(img), -1), self.domain)

        def sensors(p, u, rho):
            return self._gather(p.params[..., 0])

        ys = simulate_wave_propagation(
            self.medium, self.time_axis, settings=self.settings,
            p0=p0, sensors=sensors, params=self._params)
        sino = jnp.moveaxis(ys, 0, -1)  # (T, N) -> (N, T)
        if self.apply_frequency_response:
            sino = _gaussian_bandpass(sino, self.fs, self.center_freq, self.bandwidth)
        return sino

    def _reverse_single(self, sino):
        """逆时传播：注入时间翻转的 sinogram（加性声压增量 Mᵀs），返回第 T、T+1 步的声压场。

        更新公式与 jwave.simulate_wave_propagation 的 scan_fun 完全一致，只是时间方向反过来：
        第 m 步注入 Δp = Mᵀ·sino[:, T-1-m]（m >= T 时为零源），质量源幅度由
        jwave 的 mass_conservation_rhs 换算：Δp = 2·c0·dt·s/dx  =>  s = Δp·dx/(2·c0·dt)。
        """
        sino = jnp.asarray(sino)
        if self.apply_frequency_response:  # Bᵀ = B
            sino = _gaussian_bandpass(sino, self.fs, self.center_freq, self.bandwidth)
        T = self.timestep
        medium, params = self.medium, self._params
        dt = self.dt
        pml_rho, pml_u = params["pml_rho"], params["pml_u"]
        c_ref, fourier = params["c_ref"], params["fourier"]
        src_scale = self.dx / (2.0 * float(c_ref) * dt)

        def scan_fun(carry, m):
            p, u, rho, p_prev = carry
            src = jnp.where(m < T, self._scatter(sino[:, T - 1 - m]), 0.0)
            mass_src = jnp.expand_dims(src * src_scale, -1)
            du = momentum_conservation_rhs(p, u, medium, c_ref=c_ref, dt=dt, params=fourier)
            u = pml_u * (pml_u * u + dt * du)
            drho = mass_conservation_rhs(p, u, mass_src, medium, c_ref=c_ref, dt=dt, params=fourier)
            rho = pml_rho * (pml_rho * rho + dt * drho)
            p_new = pressure_from_density(rho, medium)
            return [p_new, u, rho, p], None

        grid = (self.grid_size_x, self.grid_size_y)
        zero = FourierSeries(self._zeros_like_lead(sino, grid + (1,), sino.dtype), self.domain)
        zero2 = FourierSeries(self._zeros_like_lead(sino, grid + (2,), sino.dtype), self.domain)
        [p_end, _, _, p_prev], _ = jax.lax.scan(
            jax.checkpoint(scan_fun), [zero, zero2, zero2, zero], jnp.arange(T + 1))
        return p_prev.params[..., 0], p_end.params[..., 0]  # p'_T, p'_{T+1}

    def _adjoint_single(self, sino):
        """Aᵀ·y（逆时注入版）：取逆时传播第 T、T+1 步压力场的平均，再补上 Sᵀ 与 Pᵀ。"""
        p_t, p_t1 = self._reverse_single(sino)
        field = 0.5 * (p_t + p_t1)
        if self.smooth_p0:  # Sᵀ = S
            field = smooth(field)
        return self._crop(field)

    def _time_reverse_single(self, sino):
        """时间反转重建：取逆时传播第 T 步的声压场。"""
        p_t, _ = self._reverse_single(sino)
        return self._crop(p_t)

    def _forward_single_tr(self, img):
        """与 _forward_single 数值完全相同的正演，专供 jax.vjp（exact=True）使用。

        jwave 0.2.1 的 simulate_wave_propagation 初始化声密度时写了
        ``p0.params[..., i] for i in range(ndim)``，对单通道 p0 是越界索引；部分 JAX 版本
        （如 0.4.x）会直接丢弃越界索引的梯度，使对官方函数做 vjp 得到的伴随出错。
        这里仍全部使用 jwave 官方的 rhs 函数、k-space 算子和 PML 参数，按官方 scan_fun
        的时间推进复现同一格式，只把初始化改成合法索引，保证在所有 JAX 版本下伴随正确。
        """
        medium, params, dt = self.medium, self._params, self.dt
        c_ref, pml_u, pml_rho = params["c_ref"], params["pml_u"], params["pml_rho"]
        ndim = len(self.domain.N)

        p0 = FourierSeries(jnp.expand_dims(self._pad(img), -1), self.domain)
        if self.smooth_p0:
            p0 = p0.replace_params(jnp.expand_dims(smooth(p0.params[..., 0]), -1))
        u0 = pml_u.replace_params(self._zeros_like_lead(img, self.domain.N + (ndim,), img.dtype))
        u0 = -dt * momentum_conservation_rhs(p0, u0, medium, c_ref=c_ref, dt=dt) / 2
        rho0 = p0.replace_params(jnp.stack([p0.params[..., 0]] * ndim, axis=-1)) / ndim
        rho0 = rho0 / (medium.sound_speed ** 2)

        def scan_fun(fields, _):
            p, u, rho = fields
            du = momentum_conservation_rhs(p, u, medium, c_ref=c_ref, dt=dt)
            u = pml_u * (pml_u * u + dt * du)
            drho = mass_conservation_rhs(p, u, 0.0, medium, c_ref=c_ref, dt=dt)
            rho = pml_rho * (pml_rho * rho + dt * drho)
            p = pressure_from_density(rho, medium)
            return [p, u, rho], self._gather(p.params[..., 0])

        if self.checkpoint:
            scan_fun = jax.checkpoint(scan_fun)
        _, ys = jax.lax.scan(scan_fun, [p0, u0, rho0], jnp.arange(0, self.timestep, 1))
        sino = jnp.moveaxis(ys, 0, -1)  # (T, N) -> (N, T)
        if self.apply_frequency_response:
            sino = _gaussian_bandpass(sino, self.fs, self.center_freq, self.bandwidth)
        return sino

    def _adjoint_exact_single(self, dummy_img, sino):
        """Aᵀ·y（jax.vjp 版）：对正演精确求转置，含 PML、S、B 的全部转置。"""
        _, vjp = jax.vjp(self._forward_single_tr, dummy_img)
        return vjp(sino)[0]

    # ------------------------------------------------------------------ #
    # 内部：batch / JIT / 设备 / numpy 转换
    # ------------------------------------------------------------------ #
    def _get_fn(self, name, make_single):
        key = (name, self._jnp_dtype)
        if key not in self._fn_cache:
            single = make_single()
            self._fn_cache[key] = (
                jax.jit(single),
                jax.jit(jax.vmap(single)),
            )
        return self._fn_cache[key]

    def _apply(self, name, make_single, x, single_shape):
        x = np.asarray(x, dtype=self.dtype)
        if x.shape == single_shape:
            batched = False
            arr = x
        elif x.ndim == len(single_shape) + 1 and x.shape[1:] == single_shape:
            batched = True
            arr = x
        else:
            raise ValueError(f"输入形状应为 {single_shape} 或 (B,){single_shape}，实际为 {x.shape}")
        arr = jnp.asarray(arr)
        if self.device is not None:
            arr = jax.device_put(arr, self.device)
        fn_single, fn_batch = self._get_fn(name, make_single)
        t0 = time.perf_counter() if self.verbose else None
        out = (fn_batch if batched else fn_single)(arr)
        out = np.asarray(out, dtype=self.dtype)
        if self.verbose:
            print(f"[JwavePAT] {name}{'[batch=%d]' % arr.shape[0] if batched else ''}: "
                  f"{time.perf_counter() - t0:.2f} s")
        return out

    # ------------------------------------------------------------------ #
    # 三个开放接口
    # ------------------------------------------------------------------ #
    def forward(self, gt):
        """光声正演 A = B·M·G·S·P：初始声压图像 -> sinogram [N, T]（或 batch [B, N, T]）。"""
        return self._apply(
            "forward", lambda: self._forward_single, gt,
            (self.image_size_x, self.image_size_y))

    def adjoint(self, sinogram, exact=False):
        """离散伴随 Aᵀ = Pᵀ·Sᵀ·Gᵀ·Mᵀ·Bᵀ：sinogram [N, T] -> 图像 [H, W]（支持 batch）。

        exact=False（默认）：逆时注入，一次求解的代价，无 PML 时与精确转置一致。
        exact=True：对 forward 做 jax.vjp，机器精度的离散伴随（含 PML），约 3 倍耗时。
        """
        shape = (self.num_sensor_points, self.timestep)
        if exact:
            dummy = jnp.zeros((self.image_size_x, self.image_size_y), dtype=self._jnp_dtype)
            return self._apply(
                "adjoint_exact",
                lambda: (lambda s: self._adjoint_exact_single(dummy, s)),
                sinogram, shape)
        return self._apply(
            "adjoint", lambda: self._adjoint_single, sinogram, shape)

    def time_reverse(self, sinogram):
        """时间反转重建：sinogram [N, T] -> 图像 [H, W]（支持 batch）。

        与 adjoint 共用同一套 Mᵀ 注入几何；取逆时传播末步的声压场。
        """
        return self._apply(
            "time_reverse", lambda: self._time_reverse_single, sinogram,
            (self.num_sensor_points, self.timestep))

    # ------------------------------------------------------------------ #
    # 自检
    # ------------------------------------------------------------------ #
    def check_adjoint(self, n_trials=1, seed=0, exact=False):
        """点积检验 <A x, y> == <x, Aᵀ y>，返回每次的相对残差 |<Ax,y>-<x,Aᵀy>|/|<Ax,y>|。"""
        rng = np.random.default_rng(seed)
        res = []
        for _ in range(int(n_trials)):
            x = rng.standard_normal((self.image_size_x, self.image_size_y))
            y = rng.standard_normal((self.num_sensor_points, self.timestep))
            lhs = np.vdot(self.forward(x), y)
            rhs = np.vdot(x, self.adjoint(y, exact=exact))
            res.append(abs(lhs - rhs) / abs(lhs))
        return res
