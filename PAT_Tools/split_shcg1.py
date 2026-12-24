# -*- coding: utf-8 -*-
"""split_shcg_my.py —— ``adjoint/split_hscg1.m`` 的精简版 HS 共轭梯度。

与 ``split_shcg.py`` 的区别只有一个：**仿真器必须由外部传入**。
本文件不构造、不配置、不推断任何仿真器，没有 ``default_simulator``、
没有 ``sim_kwargs``、没有 ``fs`` / ``grid_size`` / ``pml_*`` 之类的构造参数，
也不 import ``main1``。唯一的算子来源就是调用方给的那个 ``sim`` 对象
（典型是 ``main1.UniformSparsePATSimulator``），只要求它提供两个方法::

    y = sim.forward(x)        # (H, W) -> (N, T)
    g = sim.adjoint(s)        # (N, T) -> (H, W)

求解的目标（``split_hscg1.m`` 第 4 行注释）::

    min_f  || A f - y ||_2^2  +  alpha * || f - u ||_2^2

``u = u^(i-1)`` 是外层 split / 近端迭代给的中心，``y`` 是实测 sinogram，
``x`` 既是初值也是返回值。本文件只做这个二次子问题，不实现任何正则。

接口
----
    split_shcg1(x, y, sim, u=0, alpha=0.0, niter=10, ...)   # 主函数
    split_hscg1 = split_shcg1                                # 与 .m 同名的别名
    split_shcg  = split_shcg1                                # 与旧文件名同名的别名
    data_gradient(sim, x, y)                                 # gradupcompute2.m

``sim`` 是**没有默认值的必填位置参数**，不传会直接 TypeError。
模块名是 ``split_shcg_my``，所以 ``import split_shcg_my`` 之后写
``split_shcg_my.split_shcg1(...)``；想直接写 ``split_shcg1(...)`` 用
``from split_shcg_my import split_shcg1``。

与 .m 的逐行对应
----------------
    L21   grad = backward2(forward2(x)-y) + alpha*(x-u)
    L26   d = -grad                                       （第 1 轮）
    L28   beta = grad'(grad-gradold) / (d'(grad-gradold)),  d = -grad + beta*d
    L32   Hd = forward2(d)
    L36   step = -(grad'd) / (Hd'Hd + alpha*d'd)          （精确线搜索）
    L38   x = x + step*d

每轮开销 = 2 次 forward + 1 次 adjoint。梯度用的是 ``g = 1/2 grad(J)``
（省略因子 2），精确步长会把该常数约掉，迭代路径与标准 CG 一致。

关于严格性
----------
本函数要算梯度，因此要求 ``A`` 线性且 ``adjoint`` 是它的转置。若 ``sim``
暴露了 main1 的那些配置属性，会做一次 fail-fast 检查：``pml_inside``、
``smooth_p0`` / ``p0_restore_max``、``apply_frequency_response`` 只要破坏伴随
关系就直接 ``raise AssertionError``。推荐的构造方式::

    from main1 import UniformSparsePATSimulator
    from split_shcg_my import split_shcg1

    sim = UniformSparsePATSimulator(
        strict_adjoint=True,
        pml_inside=False, smooth_p0=False,
        p0_restore_max=False, apply_frequency_response=False,
        fs=80e6, timestep=2048, device="gpu",
    )
    y = ...                       # 外部读入的 sinogram, (512, 2048)
    x = split_shcg1(np.zeros((256, 256)), y, sim,
                    u=0.0, alpha=1e-3, niter=20)

纯自定义算子（例如用矩阵代替 A 做单元测试）若不带这些属性，检查自动跳过。

形状约定：``x`` / ``u`` 为 (H, W)，``y`` 为 (N, T)，且 T 必须等于
``sim.timestep``、N 等于 ``sim.num_sensor_points``。MATLAB 的 ``x(:)`` 是
F-order，Python 的 ``ravel()`` 是 C-order，但本算法对展平向量只做逐元素加法
与内积，与元素编号顺序无关，结果与 MATLAB 一致。

本文件是纯算法模块：不读图、不写文件、不画图、不设全局状态。
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = ["split_shcg1", "split_hscg1", "split_shcg", "data_gradient"]


# --------------------------------------------------------------------------- #
# 算子校验（只校验，不构造）
# --------------------------------------------------------------------------- #
def _check_simulator(sim):
    """确认 sim 提供了 forward / adjoint，且配置可用于梯度计算。"""
    if not (callable(getattr(sim, "forward", None))
            and callable(getattr(sim, "adjoint", None))):
        raise TypeError(
            "sim 必须提供 forward(x) 与 adjoint(sinogram) 两个方法；"
            "本模块不会自动构造仿真器。\n"
            "  示例：sim = main1.UniformSparsePATSimulator(strict_adjoint=True, ...)"
        )

    if hasattr(sim, "_adjoint_conflicts"):
        conflicts = sim._adjoint_conflicts()
    else:
        flags = ("pml_inside", "smooth_p0", "p0_restore_max",
                 "apply_frequency_response")
        if not all(hasattr(sim, f) for f in flags):
            return  # 外部自定义算子：配置不可见，跳过
        conflicts = []
        if sim.pml_inside:
            conflicts.append(("pml_inside=True", "探头环落在 PML 吸收层",
                              "pml_inside=False"))
        if sim.smooth_p0:
            conflicts.append(("smooth_p0=True", "forward 含平滑 S，adjoint 未补 S^T",
                              "smooth_p0=False"))
            if sim.p0_restore_max:
                conflicts.append(("p0_restore_max=True", "forward 非线性",
                                  "p0_restore_max=False"))
        if sim.apply_frequency_response:
            conflicts.append(("apply_frequency_response=True",
                              "forward 含带通 B，adjoint 未补 B^T",
                              "apply_frequency_response=False"))

    if not conflicts:
        return
    detail = "\n".join(f"    - {flag}：{why}" for flag, why, _ in conflicts)
    fixes = ", ".join(fix for _, _, fix in conflicts)
    strict = "，并设 strict_adjoint=True" if hasattr(sim, "strict_adjoint") \
        and not sim.strict_adjoint else ""
    raise AssertionError(
        "split_shcg1 要求线性的 forward 与它的伴随 adjoint，当前 sim 不满足：\n"
        f"{detail}\n"
        f"  请重新构造 sim 时显式传入：{fixes}{strict}\n"
        "  若只想复现 MATLAB 的重建出图语义（不做梯度），不要用本模块。"
    )


def data_gradient(sim, x, y):
    """``gradupcompute2.m`` 等价形式：``A^T (A x - y)``（不含近端项）。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _check_simulator(sim)
    residual = np.asarray(sim.forward(x), dtype=np.float64) - y
    return np.asarray(sim.adjoint(residual), dtype=np.float64)


# --------------------------------------------------------------------------- #
# 主算法
# --------------------------------------------------------------------------- #
def split_shcg1(
        x,
        y,
        sim,
        u=0,
        alpha=0.0,
        niter=10,
        callback=None,
        return_history=False,
        verbose=False,
        restart=True,
):
    """Hestenes–Stiefel 共轭梯度，逐行对应 ``adjoint/split_hscg1.m``。

    参数
    ----
    x : (H, W) array
        初值（不会被就地修改）。
    y : (N, T) array
        测得的 sinogram；形状须与 ``sim`` 的探头数 / 时间步一致。
    sim : object
        **必填**。提供 ``forward`` / ``adjoint`` 的仿真器，通常是
        ``main1.UniformSparsePATSimulator`` 且开启 ``strict_adjoint=True``。
        本函数不会创建也不会修改它。
    u : (H, W) array 或标量
        近端项中心 ``u^(i-1)``；标量广播成整幅图。
    alpha : float
        ``alpha * ||x-u||^2`` 的权重，须 >= 0。
    niter : int
        迭代次数；0 表示直接返回 x 的副本。
    callback : callable, optional
        ``callback(iter, x, info)``，每次更新 x 之后调用。
    return_history : bool
        为 True 时返回 ``(x, history)``，否则只返回 x。
    verbose : bool
        打印每次迭代的目标值、残差、梯度范数与步长。
    restart : bool
        数值保护：HS 方向失去下降性（``grad·d >= 0``）时重启为 ``-grad``。
        正常二次问题不会触发，不影响与 MATLAB 的一致性。

    返回
    ----
    x : (H, W) array
        迭代后的重建图像。
    history : list[dict], optional
        每项含 ``iter / objective / data_residual / grad_norm / step / beta``。
    """
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"x 应为二维图像 (H, W)，实际为 {x.shape}")
    if y.ndim != 2:
        raise ValueError(f"y 应为二维 sinogram (N, T)，实际为 {y.shape}")

    _check_simulator(sim)

    expected_y = (
        getattr(sim, "num_sensor_points", y.shape[0]),
        getattr(sim, "timestep", y.shape[1]),
    )
    if y.shape != tuple(expected_y):
        raise ValueError(f"y 形状应为 {expected_y}，实际为 {y.shape}")

    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim == 0:
        u_arr = np.full(x.shape, float(u_arr))
    if u_arr.shape != x.shape:
        raise ValueError(f"u 形状应为 {x.shape}（或标量），实际为 {u_arr.shape}")

    alpha = float(alpha)
    niter = int(niter)
    if alpha < 0:
        raise ValueError(f"alpha 必须 >= 0，实际为 {alpha}")
    if niter < 0:
        raise ValueError(f"niter 必须 >= 0，实际为 {niter}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x / y 含有 NaN 或 Inf")

    shape = x.shape
    history = []
    gradold = None
    d = None

    for it in range(1, niter + 1):
        # ---- L21: grad = A^T(Ax - y) + alpha*(x-u) ----
        ax = np.asarray(sim.forward(x), dtype=np.float64)      # forward2(x)
        if ax.shape != y.shape:
            raise ValueError(
                f"sim.forward 输出 {ax.shape} 与 y {y.shape} 不一致；"
                "请确认 sim 的探头数 / 时间步与 y 匹配"
            )
        residual = ax - y
        grad = np.asarray(sim.adjoint(residual), dtype=np.float64)  # backward2(...)
        if grad.shape != shape:
            raise ValueError(
                f"sim.adjoint 输出 {grad.shape} 与图像 {shape} 不一致；"
                "若用了 crop_output=False 的 sim，请改为 crop_output=True"
            )
        grad = grad + alpha * (x - u_arr)
        g = grad.ravel()                                        # MATLAB grad(:)
        beta = 0.0

        # ---- L25-29: HS 共轭方向 ----
        if it == 1:
            d = -g.copy()
        else:
            delta = g - gradold                                # grad - gradold
            denom_beta = float(np.dot(d, delta))               # d'(grad-gradold)
            scale = float(np.linalg.norm(d) * np.linalg.norm(delta))
            if scale == 0.0 or abs(denom_beta) <= 1e-12 * scale:
                # 分母退化时 beta=0 -> 退化为最速下降，避免 NaN/Inf
                beta = 0.0
            else:
                beta = float(np.dot(g, delta)) / denom_beta    # grad'(grad-gradold)/den
            d = -g + beta * d
        gradold = g.copy()

        # 数值保护：非二次 / 离散伴随残差可能让 HS 方向失去下降性
        gd = float(np.dot(g, d))
        if restart and (not np.isfinite(gd) or gd >= 0.0) and np.linalg.norm(g) > 0:
            warnings.warn(
                f"第 {it} 次迭代 HS 方向非下降（grad·d={gd:.3e}），重启为 -grad。",
                RuntimeWarning,
            )
            d = -g.copy()
            gd = float(np.dot(g, d))

        # ---- L31-32: Hd = A d ----
        hd = np.asarray(sim.forward(d.reshape(shape)), dtype=np.float64).ravel()

        # ---- L36: 精确线搜索步长 ----
        den = float(np.dot(hd, hd)) + alpha * float(np.dot(d, d))
        if not np.isfinite(den) or den <= 0.0:
            warnings.warn(f"第 {it} 次迭代步长分母退化（{den:.3e}），提前停止。",
                          RuntimeWarning)
            break
        step = -gd / den
        if not np.isfinite(step) or step <= 0.0:
            warnings.warn(f"第 {it} 次迭代步长无效（{step:.3e}），提前停止。",
                          RuntimeWarning)
            break

        # ---- L37-39: x = x + step*d ----
        data_residual = float(np.dot(residual.ravel(), residual.ravel()))
        objective = data_residual + alpha * float(np.sum((x - u_arr) ** 2))
        x = x + step * d.reshape(shape)

        info = dict(
            iter=it,
            objective=objective,        # 本次更新「之前」的目标值
            data_residual=data_residual,
            grad_norm=float(np.linalg.norm(g)),
            step=step,
            beta=beta,
        )
        history.append(info)
        if callback is not None:
            callback(it, x, info)
        if verbose:
            print(f"[HS-CG {it:3d}/{niter}] J={objective:.6e}  "
                  f"||Ax-y||²={data_residual:.6e}  ||grad||={info['grad_norm']:.3e}  "
                  f"step={step:.3e}  beta={beta:.3e}")

    if return_history:
        return x, history
    return x


split_hscg1 = split_shcg1  # 与 adjoint/split_hscg1.m 同名