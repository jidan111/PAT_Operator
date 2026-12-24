# -*- coding: utf-8 -*-
"""  纯 PAT 仿真算子平台。

这个类只负责数值仿真，**不读写任何文件、不画图、不保存 .npy/.png**。
输入是 numpy 数组，输出也是 numpy 数组；落盘、可视化、归一化都由调用方在外部完成。

三个开放接口（唯一对外 API）
--------------------------
    forward(gt)             -> sinogram, shape [N, T]
    adjoint(sinogram)       -> 重建图像, shape [H, W]
    time_reverse(sinogram)  -> 重建图像, shape [H, W]

其中 N = 探头点数（默认 512），T = 时间步数（默认 512），
[H, W] = image_size_x × image_size_y（默认 256×256 的中心 ROI）。
forward 的输出可以直接传给另外两个算子，三者共用同一套通道顺序：
第 k 行就是 make_cart_circle 给出的第 k 个探头点。

与 MATLAB 的对应关系（实测逐元素机器精度一致）
--------------------------------------------
    forward       once_kwave_forward_50HZ.m
                  （PMLInside=true / smooth(p0,restore_max=true) / 高斯带通 4.89MHz·100%）
    adjoint       adjoint/kWaveWrapper.m 的 'adjoint' 分支（2D 版）
    time_reverse  adjoint/kWaveWrapper.m 的 'time_reversal' 分支（2D 版）

对齐要点
--------
  * 全程 Python 原生行优先，没有任何 F/C、行序/列序、转置或重排参数。
  * MATLAB 对笛卡尔 sensor.mask 默认用 Delaunay 三角剖分 + 重心坐标的线性插值
    （gridDataFast2D）；在规则网格上等价于把每个小方格沿 fx+fy=1 切成两个三角形。
    这里用闭式公式算出 3 个顶点与权重，与 MATLAB 的 tri/bc 差约 1e-13。
    Python k-Wave 自带的双线性插值与 MATLAB 不同，故不采用。
  * adjoint / time_reverse 的注入用最近邻二值掩膜，与 MATLAB cart2grid 的掩膜一致；
    每个探头点的数据放到它自己的物理位置上，因此 MATLAB 的列序索引与
    Python 的行序索引只是同一批点的两种编号，物理结果完全相同。
  * 重建必须取 **完整网格的最后时刻压力场**。Python k-Wave 的 record='p_final'
    会无条件裁掉 PML 厚度，和 MATLAB（PMLInside=true 时返回完整网格）不一致；
    因此 PMLInside=true 时改用 record='p' + record_start_index=Nt 只记录最后一步。
  * adjoint 不再对输入重复施加探头带通，重建后也不做额外的 Blackman 平滑，
    与 kWaveWrapper.m 的 'Smooth'=false 一致。

默认物理/数值参数（沿用 once_kwave_forward_50HZ.m）
--------------------------------------------------
    506×506 网格 / 40 mm 计算域 / 256×256 样品置于 126:381 /
    512 点环形探头 r=19 mm / c=1500 m/s / rho=1 / fs=20 MHz / 512 步 /
    PML=20, alpha=2, PMLInside=true / smooth(p0, restore_max=true) /
    sensor.frequency_response=[4.89 MHz, 100%]

注意：默认 CFL≈0.949 超过 2D 伪谱上限 0.45，这是原 MATLAB 脚本的参数；
k-space 修正下可以正常运行，但 Nyquist 附近数值色散较强。若要用 adjoint 做
严格梯度/迭代重建，建议构造实例时设 fs=80e6 且 timestep=2048（保持总时长）。

用法示例（保存发生在外部）
--------------------------

    sim = PATSimulator()                 # device 默认 auto（有 CuPy 用 GPU）
    gt  = ...                                        # 外部读入/归一化，shape (256, 256)

    sino    = sim.forward(gt)                         # [N, T]
    rec_tr  = sim.time_reverse(sino)                  # [H, W]
    rec_adj = sim.adjoint(sino)                       # [H, W]
    # 存 .npy / .png、归一化、画图都由调用方在外部完成

严格伴随模式
--------------------------------

    strict_adjoint=False（默认）
        行为与 main.py 逐元素完全一致。adjoint / time_reverse 是
        kWaveWrapper.m 的重建算子（MATLAB 语义），用于出图、与 .mat 对比。
        不做任何配置校验。

    strict_adjoint=True（迭代重建 / 梯度下降用）
        构造时、以及每次调用 adjoint / time_reverse 时都校验配置，发现下列
        任一项直接 raise AssertionError（不是 assert 语句，不会被 python -O
        优化掉）：
            pml_inside=True                 探头环落在 PML 吸收层，波场耗散
            smooth_p0=True                  forward 有 S，adjoint 未补 S^T
            p0_restore_max=True             按输入峰值重归一化，forward 非线性
            apply_frequency_response=True  forward 有 B，adjoint 未补 B^T
        合法构造示例：
            sim = PATSimulator(
                strict_adjoint=True,
                pml_inside=False, smooth_p0=False, p0_restore_max=False,
                apply_frequency_response=False,
                fs=80e6, timestep=2048,   # 降 CFL，减小离散伴随残差
            )
        该模式只保证「配置层面没有结构错配」，不改变任何算子的数值行为。
        离散伴随仍有约 1~2% 残差（CFL 色散 / k-space 修正），正式做梯度前
        建议在外部跑一次点积检验 <Ax,y> == <x,A^T y>。

    无法检测的情况：adjoint 的输入是任意 sinogram，可能来自 MATLAB、实验或
    外部文件，类无法判断该数据是否已被带通、是否由别的实例生成。数据侧的
    一致性必须由调用方保证；这里只校验本实例的配置。
"""

from __future__ import annotations
import warnings
import numpy as np
from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.filters import gaussian_filter, smooth
from kwave.utils.mapgen import make_cart_circle

try:
    import cupy  # noqa: F401

    _CUPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CUPY_AVAILABLE = False


class NearestPATSimulator2D:
    """三个 PAT 算子；记录与注入共用同一最近邻二值掩膜，Mᵀ 严格成立。
    公共方法只有 :meth:`forward`、:meth:`adjoint`、:meth:`time_reverse`。
    二值坐标系，最近邻插值
    """

    interpolation = "nearest"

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
            pml_inside=True,
            pml_alpha=2.0,
            smooth_p0=False,
            p0_restore_max=False,
            apply_frequency_response=True,
            crop_output=True,
            verbose=False,
            strict_adjoint=False,
    ):
        self.image_size_x = image_size_x
        self.grid_size_x = grid_size_x
        self.dx = x / grid_size_x
        self.pml_size_x = pml_size_x
        self.image_size_y = image_size_y if image_size_y is not None else image_size_x
        self.grid_size_y = grid_size_y if grid_size_y is not None else grid_size_x
        y = y if y is not None else x
        self.dy = y / self.grid_size_y
        self.pml_size_y = pml_size_y if pml_size_y is not None else pml_size_x

        assert (self.grid_size_x - self.image_size_x) % 2 == 0, "grid_size_x 与 image_size_x 的差必须为偶数"
        assert (self.grid_size_y - self.image_size_y) % 2 == 0, "grid_size_y 与 image_size_y 的差必须为偶数"
        self.half_extra_grid_x = (self.grid_size_x - self.image_size_x) // 2
        self.half_extra_grid_y = (self.grid_size_y - self.image_size_y) // 2
        assert self.half_extra_grid_x >= self.pml_size_x, "PML 必须位于样品之外（x 轴）"
        assert self.half_extra_grid_y >= self.pml_size_y, "PML 必须位于样品之外（y 轴）"
        assert x >= sensor_radius * 2, "计算域小于探头直径，请增大 x 或减小 sensor_radius"
        assert y >= sensor_radius * 2, "计算域小于探头直径，请增大 y 或减小 sensor_radius"

        self.sound_speed = sound_speed
        self.density = density
        self.sensor_radius = sensor_radius
        self.num_sensor_points = num_sensor_points
        self.sensor_angle = sensor_angle
        self.center_freq = center_freq
        self.bandwidth = bandwidth
        self.timestep = timestep
        self.fs = fs
        self.dt = 1 / fs
        self.center_pos = Vector([0.0, 0.0])

        if device == "auto":
            device = "gpu" if _CUPY_AVAILABLE else "cpu"
        if device == "gpu" and not _CUPY_AVAILABLE:
            warnings.warn("未检测到 CuPy，device 回退到 'cpu'。", RuntimeWarning)
            device = "cpu"
        self.device = device
        self.dtype = dtype
        self.pml_inside = pml_inside
        self.pml_alpha = pml_alpha
        self.smooth_p0 = smooth_p0
        self.p0_restore_max = p0_restore_max
        self.apply_frequency_response = apply_frequency_response
        self.crop_output = crop_output
        self.verbose = verbose
        self.strict_adjoint = bool(strict_adjoint)
        if self.strict_adjoint:
            self._assert_adjoint_safe("构造")

        self.cfl = self.dt * sound_speed / min(self.dx, self.dy)
        if self.cfl >= 2.0 / (np.pi * np.sqrt(2)):
            warnings.warn(
                f"CFL={self.cfl:.3f} 偏高。k-space 色散会给离散伴随留下残差；"
                f"可以增大fs， 减小grid_sizex/y, 增大x/y"
                f"若追求严格数学伴随，建议 fs=80e6 且 timestep=2048（保持总时长）。",
                RuntimeWarning,
            )

        self._build_sensor()

    # ------------------------------------------------------------------ #
    # 内部：几何 / 求解器封装
    # ------------------------------------------------------------------ #
    def _build_sensor(self):
        """一套最近邻格点，记录与注入共用。

        网格坐标为 (arange(N) - N//2) * d，线性索引一律用 C-order ravel。
        ``lin[k]`` 是第 k 个探头的最近格点；``_inject_vertices`` 升序去重，
        ``_inject_rank[k]`` 是该探头在掩膜行序中的行号。
        """
        Nx, Ny = self.grid_size_x, self.grid_size_y
        cart = np.asarray(
            make_cart_circle(
                radius=self.sensor_radius,
                num_points=self.num_sensor_points,
                center_pos=self.center_pos,
                arc_angle=self.sensor_angle,
                plot_circle=False,
            )
        )
        self.cart_sensor_mask = cart  # (2, N)，第 k 列 = 第 k 个探头

        ux = (cart[0] + (Nx // 2) * self.dx) / self.dx
        uy = (cart[1] + (Ny // 2) * self.dy) / self.dy
        ix = np.rint(ux).astype(int)
        iy = np.rint(uy).astype(int)
        if ix.min() < 0 or ix.max() >= Nx or iy.min() < 0 or iy.max() >= Ny:
            raise ValueError("探头的最近格点落在计算网格外，请增大 x/y 或减小 sensor_radius")

        lin = ix * Ny + iy
        self._inject_vertices = np.unique(lin)
        self._inject_rank = np.searchsorted(self._inject_vertices, lin)

        # 记录与注入使用同一张掩膜
        self.sensor_mask = np.zeros((Nx, Ny), dtype=bool)
        self.sensor_mask.ravel()[self._inject_vertices] = True
        self.sample_mask = self.sensor_mask
        self.n_mask_points = int(self.sensor_mask.sum())
        self.n_sample_points = self.n_mask_points

        # M 是 0/1 选择矩阵：每个探头恰好 1 个格点，权重恒为 1。
        # 与 triangle_operator.py 保持同名同形的接口，方便外部检查 / 复用。
        self._sample_index = self._inject_rank[:, None]
        self._sample_weights = np.ones((self.num_sensor_points, 1), dtype=np.float64)

    def _grid_shape(self):
        return (self.grid_size_x, self.grid_size_y)

    def _new_grid(self):
        grid = kWaveGrid([self.grid_size_x, self.grid_size_y], [self.dx, self.dy])
        grid.t_array = np.arange(self.timestep) * self.dt
        return grid

    def _run(self, source, sensor):
        kwargs = dict(
            pml_size=(self.pml_size_x, self.pml_size_y),
            pml_alpha=self.pml_alpha,
            pml_inside=self.pml_inside,
            use_sg=True,
            use_kspace=True,
            smooth_p0=False,
            backend="python",
            device=self.device,
            dtype=self.dtype,
            quiet=not self.verbose,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CFL number.*")
            return kspaceFirstOrder(
                self._new_grid(),
                kWaveMedium(sound_speed=self.sound_speed, density=self.density),
                source,
                sensor,
                **kwargs,
            )

    def _gather_from_vertices(self, p_mask):
        """M：把掩膜行序的 [n_mask_points, T] 取回探头点序 [N, T]。"""
        return np.ascontiguousarray(np.asarray(p_mask)[self._inject_rank])

    def _scatter_to_vertices(self, data):
        """Mᵀ：把探头点序 [N, T] 散回掩膜行序 [n_mask_points, T]。

        ``np.add.at`` 保证多个探头落在同一格点时数据累加（正是 0/1 矩阵
        M 的转置行为）；若一一对应，等价于 ``rows[rank] = data``。
        """
        data = np.asarray(data, dtype=np.float64)
        rows = np.zeros((len(self._inject_vertices), data.shape[1]), dtype=np.float64)
        np.add.at(rows, self._inject_rank, data)
        return np.ascontiguousarray(rows, dtype=self.dtype)

    def _adjoint_conflicts(self):
        """列出会让 forward 与 adjoint 不再互为转置的配置项。"""
        out = []
        if self.pml_inside:
            out.append((
                "pml_inside=True",
                "探头环落在 PML 吸收层内，波场耗散，时间反演对称性破缺",
                "pml_inside=False",
            ))
        if self.smooth_p0:
            out.append((
                "smooth_p0=True",
                "forward 施加了 Blackman 平滑 S，adjoint 未补 S^T",
                "smooth_p0=False",
            ))
            if self.p0_restore_max:
                out.append((
                    "p0_restore_max=True",
                    "按输入峰值重归一化，forward 非线性，无伴随可言",
                    "p0_restore_max=False",
                ))
        if self.apply_frequency_response:
            out.append((
                "apply_frequency_response=True",
                "forward 施加了探头带通 B 而 adjoint 未补 B^T；"
                "B 自伴，如需带通请在外部对 adjoint 输入同样滤一次",
                "apply_frequency_response=False",
            ))
        return out

    def _assert_adjoint_safe(self, where):
        """fail-fast 校验；用 raise AssertionError 而非 assert（python -O 下仍生效）。"""
        if not self.strict_adjoint:
            return
        conflicts = self._adjoint_conflicts()
        if not conflicts:
            return
        detail = "\n".join(f"    - {flag}：{why}" for flag, why, _ in conflicts)
        fixes = ", ".join(fix for _, _, fix in conflicts)
        raise AssertionError(
            f"[{where}] 本类要求记录/注入严格互易，当前配置会破坏伴随性：\n"
            f"{detail}\n"
            f"  请显式传入：{fixes}\n"
            "  若只是想复刻 kWaveWrapper.m，请改用 PAT_Tools/pat_operator.py。"
        )

    def _check_sinogram(self, sinogram):
        """只校验形状与配置，输入保持 make_cart_circle 的探头点序 [N, T]。

        行序映射在 :meth:`_scatter_to_vertices` 里完成，不在此处重排。
        """
        self._assert_adjoint_safe("调用 adjoint / time_reverse")
        data = np.asarray(sinogram, dtype=np.float64)
        expected = (self.num_sensor_points, self.timestep)
        if data.shape != expected:
            raise ValueError(f"sinogram 形状应为 {expected}，实际为 {data.shape}")
        return np.ascontiguousarray(data, dtype=self.dtype)

    def _crop_roi(self, image):
        if not self.crop_output:
            return image
        a, b = self.half_extra_grid_x, self.half_extra_grid_y
        return image[a:a + self.image_size_x, b:b + self.image_size_y]

    def _final_pressure_sensor(self):
        """取最后时刻的完整网格压力场。

        Python k-Wave 的 ``p_final`` 会裁掉 PML 扩展层；``pml_inside=True``
        时改为只记录最后一步的 'p'，以保留完整网格（与 MATLAB 一致）。
        """
        mask = np.ones(self._grid_shape(), dtype=bool)
        if self.pml_inside:
            sensor = kSensor(mask=mask, record=["p"])
            sensor.record_start_index = self.timestep  # 1-based，只记录最后一步
            return sensor
        return kSensor(mask=mask, record=["p_final"])

    def _final_field(self, result):
        if "p_final" in result:
            return np.asarray(result["p_final"], dtype=np.float64)
        return np.asarray(result["p"], dtype=np.float64)[:, -1].reshape(self._grid_shape())

    # ------------------------------------------------------------------ #
    # 三个开放接口
    # ------------------------------------------------------------------ #
    def forward(self, gt):
        """光声正演 A = M·G·P：初始声压图像 -> sinogram [N, T]。

        记录用最近邻二值掩膜（M 是 0/1 选择矩阵）。输出行序 =
        ``make_cart_circle`` 的点序。
        """
        gt = np.asarray(gt, dtype=np.float64)
        expected = (self.image_size_x, self.image_size_y)
        if gt.shape != expected:
            raise ValueError(f"gt 形状应为 {expected}，实际为 {gt.shape}")

        p0 = np.zeros(self._grid_shape(), dtype=np.float64)
        a, b = self.half_extra_grid_x, self.half_extra_grid_y
        p0[a:a + self.image_size_x, b:b + self.image_size_y] = gt
        if self.smooth_p0:
            p0 = smooth(p0, restore_max=self.p0_restore_max)

        source = kSource()
        source.p0 = p0
        sensor = kSensor(mask=self.sample_mask, record=["p"])
        result = self._run(source, sensor)
        sino = self._gather_from_vertices(result["p"])
        if self.apply_frequency_response:
            sino = gaussian_filter(sino, self.fs, self.center_freq, self.bandwidth)
        return sino

    def adjoint(self, sinogram):
        """离散伴随 Aᵀ = Pᵀ·Gᵀ·Mᵀ：sinogram [N, T] -> 图像 [H, W]。

        Arridge 2016 的时间翻转 + 梯形差分 + ``c·dx/(4dt)`` + ``additive``
        源保持不变；注入改用 Mᵀ（散回同一批最近邻格点）。
        """
        data = self._check_sinogram(sinogram)
        rev = np.ascontiguousarray(np.asarray(data, dtype=np.float64)[:, ::-1])
        nt = rev.shape[1]
        p = np.empty_like(rev)
        p[:, 0] = rev[:, 0]
        p[:, 1:] = rev[:, 1:] + rev[:, :-1]
        p[:, nt - 1] += rev[:, nt - 1]
        p = p * (self.sound_speed * self.dx / (4 * self.dt)) * self.density

        source = kSource()
        source.p_mask = self.sensor_mask
        source.p = self._scatter_to_vertices(p)
        source.p_mode = "additive"
        result = self._run(source, self._final_pressure_sensor())
        return self._crop_roi(
            self._final_field(result) / (self.density * self.sound_speed ** 2)
        )

    def time_reverse(self, sinogram):
        """时间反转重建；与 adjoint 共用同一套 Mᵀ 注入，保证几何自洽。

        ``dirichlet`` 压力源按最近邻格点注入；TR 不是伴随算子，但与 forward
        的记录几何完全一致，不存在「插值记录 + 最近邻注入」的错配。
        """
        data = self._check_sinogram(sinogram)
        source = kSource()
        source.p_mask = self.sensor_mask
        source.p = self._scatter_to_vertices(
            np.ascontiguousarray(np.asarray(data, dtype=np.float64)[:, ::-1])
        )
        source.p_mode = "dirichlet"
        result = self._run(source, self._final_pressure_sensor())
        return self._crop_roi(self._final_field(result))


class TrianglePATSimulator2D:
    """三个 PAT 算子；注入 = 记录插值算子的精确转置（加权散回 3 个顶点）。
    笛卡尔坐标系，三角插值
    公共方法只有 :meth:`forward`、:meth:`adjoint`、:meth:`time_reverse`。
    """

    interpolation = "triangle"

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
            pml_inside=True,
            pml_alpha=2.0,
            smooth_p0=False,
            p0_restore_max=False,
            apply_frequency_response=True,
            crop_output=True,
            verbose=False,
            strict_adjoint=False,
    ):
        self.image_size_x = image_size_x
        self.grid_size_x = grid_size_x
        self.dx = x / grid_size_x
        self.pml_size_x = pml_size_x
        self.image_size_y = image_size_y if image_size_y is not None else image_size_x
        self.grid_size_y = grid_size_y if grid_size_y is not None else grid_size_x
        y = y if y is not None else x
        self.dy = y / self.grid_size_y
        self.pml_size_y = pml_size_y if pml_size_y is not None else pml_size_x

        assert (self.grid_size_x - self.image_size_x) % 2 == 0, "grid_size_x 与 image_size_x 的差必须为偶数"
        assert (self.grid_size_y - self.image_size_y) % 2 == 0, "grid_size_y 与 image_size_y 的差必须为偶数"
        self.half_extra_grid_x = (self.grid_size_x - self.image_size_x) // 2
        self.half_extra_grid_y = (self.grid_size_y - self.image_size_y) // 2
        assert self.half_extra_grid_x >= self.pml_size_x, "PML 必须位于样品之外（x 轴）"
        assert self.half_extra_grid_y >= self.pml_size_y, "PML 必须位于样品之外（y 轴）"
        assert x >= sensor_radius * 2, "计算域小于探头直径，请增大 x 或减小 sensor_radius"
        assert y >= sensor_radius * 2, "计算域小于探头直径，请增大 y 或减小 sensor_radius"

        self.sound_speed = sound_speed
        self.density = density
        self.sensor_radius = sensor_radius
        self.num_sensor_points = num_sensor_points
        self.sensor_angle = sensor_angle
        self.center_freq = center_freq
        self.bandwidth = bandwidth
        self.timestep = timestep
        self.fs = fs
        self.dt = 1 / fs
        self.center_pos = Vector([0.0, 0.0])

        if device == "auto":
            device = "gpu" if _CUPY_AVAILABLE else "cpu"
        if device == "gpu" and not _CUPY_AVAILABLE:
            warnings.warn("未检测到 CuPy，device 回退到 'cpu'。", RuntimeWarning)
            device = "cpu"
        self.device = device
        self.dtype = dtype
        self.pml_inside = pml_inside
        self.pml_alpha = pml_alpha
        self.smooth_p0 = smooth_p0
        self.p0_restore_max = p0_restore_max
        self.apply_frequency_response = apply_frequency_response
        self.crop_output = crop_output
        self.verbose = verbose
        self.strict_adjoint = bool(strict_adjoint)
        if self.strict_adjoint:
            self._assert_adjoint_safe("构造")

        self.cfl = self.dt * sound_speed / min(self.dx, self.dy)
        if self.cfl >= 2.0 / (np.pi * np.sqrt(2)):
            warnings.warn(
                f"CFL={self.cfl:.3f} 偏高。k-space 色散会给离散伴随留下残差；"
                f"可以增大fs， 减小grid_sizex/y, 增大x/y"
                f"若追求严格数学伴随，建议 fs=80e6 且 timestep=2048（保持总时长）。",
                RuntimeWarning,
            )

        self._build_sensor()

    # ------------------------------------------------------------------ #
    # 内部：几何 / 求解器封装
    # ------------------------------------------------------------------ #
    def _build_sensor(self):
        """一套探头坐标、一套三角插值权重；记录与注入共用同一批顶点。

        网格坐标为 (arange(N) - N//2) * d，线性索引一律用 C-order ravel。
        ``sample_mask``（1536 个顶点）用于 **记录与注入**；``sensor_mask``
        只是最近邻二值掩膜，保留供外部对照 MATLAB，本类不使用。
        """
        Nx, Ny = self.grid_size_x, self.grid_size_y
        cart = np.asarray(
            make_cart_circle(
                radius=self.sensor_radius,
                num_points=self.num_sensor_points,
                center_pos=self.center_pos,
                arc_angle=self.sensor_angle,
                plot_circle=False,
            )
        )
        self.cart_sensor_mask = cart  # (2, N)，第 k 列 = 第 k 个探头

        ux = (cart[0] + (Nx // 2) * self.dx) / self.dx
        uy = (cart[1] + (Ny // 2) * self.dy) / self.dy

        # 与 MATLAB gridDataFast2D / Delaunay 相同的三角形线性插值权重
        i0 = np.floor(ux).astype(int)
        j0 = np.floor(uy).astype(int)
        s, t = ux - i0, uy - j0
        lo = (s + t) <= 1.0
        hi = ~lo

        verts = np.empty((self.num_sensor_points, 3), dtype=np.int64)
        weights = np.empty((self.num_sensor_points, 3), dtype=np.float64)
        # 下三角 (fx+fy<=1)：顶点 (i,j), (i+1,j), (i,j+1)
        verts[lo, 0] = i0[lo] * Ny + j0[lo]
        verts[lo, 1] = (i0[lo] + 1) * Ny + j0[lo]
        verts[lo, 2] = i0[lo] * Ny + j0[lo] + 1
        weights[lo, 0] = 1 - s[lo] - t[lo]
        weights[lo, 1] = s[lo]
        weights[lo, 2] = t[lo]
        # 上三角：顶点 (i,j+1), (i+1,j), (i+1,j+1)
        verts[hi, 0] = i0[hi] * Ny + j0[hi] + 1
        verts[hi, 1] = (i0[hi] + 1) * Ny + j0[hi]
        verts[hi, 2] = (i0[hi] + 1) * Ny + j0[hi] + 1
        weights[hi, 0] = 1 - s[hi]
        weights[hi, 1] = 1 - t[hi]
        weights[hi, 2] = s[hi] + t[hi] - 1

        if verts.min() < 0 or verts.max() >= Nx * Ny:
            raise ValueError("探头点落在计算网格外，请增大 x/y 或减小 sensor_radius")
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12):
            raise ValueError("三角插值权重之和不为 1，注入将不再是记录的转置")

        # 升序顶点集合 = k-Wave 按 C-order ravel 读取 sensor.mask 的行序
        self._sample_vertices = np.unique(verts.ravel())
        self._sample_index = np.searchsorted(self._sample_vertices, verts)
        self._sample_weights = weights
        self.sample_mask = np.zeros((Nx, Ny), dtype=bool)
        self.sample_mask.ravel()[self._sample_vertices] = True
        self.sensor_mask = self.sample_mask
        self.n_sample_points = int(self.sample_mask.sum())
        self.n_mask_points = self.n_sample_points

        # 仅供外部对照 kWaveWrapper / cart2grid；本类注入不走这里
        lin = np.rint(ux).astype(int) * Ny + np.rint(uy).astype(int)
        self._inject_vertices = np.unique(lin)
        self._nearest_mask = np.zeros((Nx, Ny), dtype=bool)
        self._nearest_mask.ravel()[self._inject_vertices] = True
        self._inject_rank = np.searchsorted(self._inject_vertices, lin)

    def _grid_shape(self):
        return (self.grid_size_x, self.grid_size_y)

    def _new_grid(self):
        grid = kWaveGrid([self.grid_size_x, self.grid_size_y], [self.dx, self.dy])
        grid.t_array = np.arange(self.timestep) * self.dt
        return grid

    def _run(self, source, sensor):
        kwargs = dict(
            pml_size=(self.pml_size_x, self.pml_size_y),
            pml_alpha=self.pml_alpha,
            pml_inside=self.pml_inside,
            use_sg=True,
            use_kspace=True,
            smooth_p0=False,
            backend="python",
            device=self.device,
            dtype=self.dtype,
            quiet=not self.verbose,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CFL number.*")
            return kspaceFirstOrder(
                self._new_grid(),
                kWaveMedium(sound_speed=self.sound_speed, density=self.density),
                source,
                sensor,
                **kwargs,
            )

    def _scatter_to_vertices(self, data):
        """Mᵀ：把 [N, T] 探头点序数据按三角权重散回 [n_vertices, T]。

        与 ``forward`` 里的 ``np.einsum("kj,kjt->kt", w, p[idx])`` 精确互易：
            p_vertex[v, t] += Σ_{k,j: idx[k,j]=v} w[k,j] * data[k, t]
        共享顶点用 ``np.add.at`` 累加（普通 fancy indexing 会丢失重复项）。
        """
        data = np.asarray(data, dtype=np.float64)
        rows = np.zeros((len(self._sample_vertices), data.shape[1]), dtype=np.float64)
        for j in range(3):
            np.add.at(
                rows,
                self._sample_index[:, j],
                self._sample_weights[:, j, None] * data,
            )
        return np.ascontiguousarray(rows, dtype=self.dtype)

    def _adjoint_conflicts(self):
        """列出会让 forward 与 adjoint 不再互为转置的配置项。"""
        out = []
        if self.pml_inside:
            out.append((
                "pml_inside=True",
                "探头环落在 PML 吸收层内，波场耗散，时间反演对称性破缺",
                "pml_inside=False",
            ))
        if self.smooth_p0:
            out.append((
                "smooth_p0=True",
                "forward 施加了 Blackman 平滑 S，adjoint 未补 S^T",
                "smooth_p0=False",
            ))
            if self.p0_restore_max:
                out.append((
                    "p0_restore_max=True",
                    "按输入峰值重归一化，forward 非线性，无伴随可言",
                    "p0_restore_max=False",
                ))
        if self.apply_frequency_response:
            out.append((
                "apply_frequency_response=True",
                "forward 施加了探头带通 B 而 adjoint 未补 B^T；"
                "B 自伴，如需带通请在外部对 adjoint 输入同样滤一次",
                "apply_frequency_response=False",
            ))
        return out

    def _assert_adjoint_safe(self, where):
        """fail-fast 校验；用 raise AssertionError 而非 assert（python -O 下仍生效）。"""
        if not self.strict_adjoint:
            return
        conflicts = self._adjoint_conflicts()
        if not conflicts:
            return
        detail = "\n".join(f"    - {flag}：{why}" for flag, why, _ in conflicts)
        fixes = ", ".join(fix for _, _, fix in conflicts)
        raise AssertionError(
            f"[{where}] 本类要求记录/注入严格互易，当前配置会破坏伴随性：\n"
            f"{detail}\n"
            f"  请显式传入：{fixes}\n"
            "  若只是想复刻 kWaveWrapper.m，请改用 PAT_Tools/pat_operator.py。"
        )

    def _check_sinogram(self, sinogram):
        """只校验形状与配置，输入保持 make_cart_circle 的探头点序 [N, T]。

        行序 / 权重映射在 :meth:`_scatter_to_vertices` 里完成，不在此处重排。
        """
        self._assert_adjoint_safe("调用 adjoint / time_reverse")
        data = np.asarray(sinogram, dtype=np.float64)
        expected = (self.num_sensor_points, self.timestep)
        if data.shape != expected:
            raise ValueError(f"sinogram 形状应为 {expected}，实际为 {data.shape}")
        return np.ascontiguousarray(data, dtype=self.dtype)

    def _crop_roi(self, image):
        if not self.crop_output:
            return image
        a, b = self.half_extra_grid_x, self.half_extra_grid_y
        return image[a:a + self.image_size_x, b:b + self.image_size_y]

    def _final_pressure_sensor(self):
        """取最后时刻的完整网格压力场。

        Python k-Wave 的 ``p_final`` 会裁掉 PML 扩展层；``pml_inside=True``
        时改为只记录最后一步的 'p'，以保留完整网格（与 MATLAB 一致）。
        """
        mask = np.ones(self._grid_shape(), dtype=bool)
        if self.pml_inside:
            sensor = kSensor(mask=mask, record=["p"])
            sensor.record_start_index = self.timestep  # 1-based，只记录最后一步
            return sensor
        return kSensor(mask=mask, record=["p_final"])

    def _final_field(self, result):
        if "p_final" in result:
            return np.asarray(result["p_final"], dtype=np.float64)
        return np.asarray(result["p"], dtype=np.float64)[:, -1].reshape(self._grid_shape())

    # ------------------------------------------------------------------ #
    # 三个开放接口
    # ------------------------------------------------------------------ #
    def forward(self, gt):
        """光声正演 A = M·G·P：初始声压图像 -> sinogram [N, T]。

        记录用三角形线性插值 M（与 MATLAB 笛卡尔 sensor.mask 一致）。
        输出行序 = ``make_cart_circle`` 的点序。
        """
        gt = np.asarray(gt, dtype=np.float64)
        expected = (self.image_size_x, self.image_size_y)
        if gt.shape != expected:
            raise ValueError(f"gt 形状应为 {expected}，实际为 {gt.shape}")

        p0 = np.zeros(self._grid_shape(), dtype=np.float64)
        a, b = self.half_extra_grid_x, self.half_extra_grid_y
        p0[a:a + self.image_size_x, b:b + self.image_size_y] = gt
        if self.smooth_p0:
            p0 = smooth(p0, restore_max=self.p0_restore_max)

        source = kSource()
        source.p0 = p0
        sensor = kSensor(mask=self.sample_mask, record=["p"])
        result = self._run(source, sensor)
        p_vertices = np.asarray(result["p"])  # (n_vertices, T)
        sino = np.einsum(
            "kj,kjt->kt", self._sample_weights, p_vertices[self._sample_index]
        )
        if self.apply_frequency_response:
            sino = gaussian_filter(sino, self.fs, self.center_freq, self.bandwidth)
        return sino

    def adjoint(self, sinogram):
        """离散伴随 Aᵀ = Pᵀ·Gᵀ·Mᵀ：sinogram [N, T] -> 图像 [H, W]。

        Arridge 2016 的时间翻转 + 梯形差分 + ``c·dx/(4dt)`` + ``additive``
        源保持不变；注入改用 Mᵀ（按权重散回 3 个顶点）。
        """
        data = self._check_sinogram(sinogram)
        rev = np.ascontiguousarray(np.asarray(data, dtype=np.float64)[:, ::-1])
        nt = rev.shape[1]
        p = np.empty_like(rev)
        p[:, 0] = rev[:, 0]
        p[:, 1:] = rev[:, 1:] + rev[:, :-1]
        p[:, nt - 1] += rev[:, nt - 1]
        p = p * (self.sound_speed * self.dx / (4 * self.dt)) * self.density

        source = kSource()
        source.p_mask = self.sensor_mask
        source.p = self._scatter_to_vertices(p)
        source.p_mode = "additive"
        result = self._run(source, self._final_pressure_sensor())
        return self._crop_roi(
            self._final_field(result) / (self.density * self.sound_speed ** 2)
        )

    def time_reverse(self, sinogram):
        """时间反转重建；与 adjoint 共用同一套 Mᵀ 注入，保证几何自洽。

        ``dirichlet`` 压力源按三角权重分布到 3 个顶点，等价于记录插值在
        注入侧的对应操作；TR 不是伴随算子，但记录/注入几何完全一致。
        """
        data = self._check_sinogram(sinogram)
        source = kSource()
        source.p_mask = self.sensor_mask
        source.p = self._scatter_to_vertices(
            np.ascontiguousarray(np.asarray(data, dtype=np.float64)[:, ::-1])
        )
        source.p_mode = "dirichlet"
        result = self._run(source, self._final_pressure_sensor())
        return self._crop_roi(self._final_field(result))
