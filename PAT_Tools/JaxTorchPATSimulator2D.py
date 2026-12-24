# -*- coding: utf-8 -*-
"""torch <-> jwave 桥接：把 JwavePATSimulator2D 包装成可微的 torch 线性算子 A、Aᵀ。

用途
----
网络输出在图像域、loss 在 sinogram 域（或反过来）时，梯度必须穿过模拟器。
A 是线性的，所以它的梯度就是它的转置，不需要任何自动微分：

    A   前向 = sim.forward            反向 = sim.adjoint(exact=True)
    Aᵀ  前向 = sim.adjoint(exact=True) 反向 = sim.forward

用法
----
    import numpy as np, torch
    from PAT_Tools.JwavePAT2DTools import JwavePATSimulator2D
    from PAT_Tools.JaxTorchPATSimulator2D import JaxTorchPATSimulator2D

    # 方式一：传入已构造好的模拟器；方式二：直接传 JwavePATSimulator2D 的构造参数
    op = JaxTorchPATSimulator2D(JwavePATSimulator2D(dtype=np.float32, device="gpu"))
    op = JaxTorchPATSimulator2D(dtype=np.float32, device="gpu")

    x = torch.rand([B, H, W], requires_grad=True)      # 网络输出的图像
    y = op.A(x)                                        # [B, N, T] sinogram，可微
    loss = (y - y_meas).pow(2).sum()
    loss.backward()                                    # x.grad = 2 * Aᵀ(y - y_meas)

    img = op.AT(y_meas)                                # [B, H, W]，可微，反向为 forward

形状约定
--------
    A  : [B, H, W] -> [B, N, T]        H, W = image_size_x, image_size_y
    Aᵀ : [B, N, T] -> [B, H, W]        N = num_sensor_points, T = timestep
    也接受不带 batch 维的 [H, W] / [N, T]，输出同样不带 batch 维。

说明
----
* JIT 编译与梯度无关：本进程第一次调用 forward / adjoint 时编译一次，之后复用。
* 模拟器在它自己的 jax 设备上运行（由传入的 sim 决定）；torch 张量进入模拟器前会搬到
  主机内存并转成模拟器的 dtype，结果再转回输入张量的 dtype 和设备。建议两边都用 float32。
* torch 与 jax 共用一张显卡时，jax 不能预占显存。本模块在 jax 尚未被导入时，
  默认把环境变量 XLA_PYTHON_CLIENT_PREALLOCATE 设为 false（已经导入过 jax 则不生效，
  需要自己提前设置）。
* 梯度正确性：默认 exact=True（jax.vjp，与 forward 严格互为转置）；exact=False 用逆时注入版，
  更快，但有 PML 时与精确转置相差约 1e-5 量级。
"""
from __future__ import annotations

import os
import sys

if "jax" not in sys.modules:  # 必须在导入 jax 之前生效
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import torch

try:
    from .JwavePAT2DTools import JwavePATSimulator2D
except ImportError:  # 以脚本方式直接运行时
    from JwavePAT2DTools import JwavePATSimulator2D

__all__ = ["JaxTorchPATSimulator2D"]


class _OpA(torch.autograd.Function):
    """A：图像 -> sinogram。反向传播调用 Aᵀ。"""

    @staticmethod
    def forward(ctx, op, x):
        ctx.op = op
        return op._run("forward", x)

    @staticmethod
    def backward(ctx, grad_out):
        return None, ctx.op._run("adjoint", grad_out)


class _OpAT(torch.autograd.Function):
    """Aᵀ：sinogram -> 图像。(Aᵀ)ᵀ = A，所以反向传播调用 A。"""

    @staticmethod
    def forward(ctx, op, y):
        ctx.op = op
        return op._run("adjoint", y)

    @staticmethod
    def backward(ctx, grad_out):
        return None, ctx.op._run("forward", grad_out)


class JaxTorchPATSimulator2D:
    """可微的 torch 线性算子 A / Aᵀ，内部复用一个 JwavePATSimulator2D。

    参数
    ----
    sim      : 已构造好的 JwavePATSimulator2D；不给则用后面的关键字参数新建一个。
    exact    : Aᵀ 是否使用严格转置（默认 True）。梯度正确性依赖它，一般不要关。
    **kwargs : 传给 JwavePATSimulator2D 的构造参数（仅在 sim 未给出时使用），
               例如 dtype=np.float32, device="gpu"。
    """

    def __init__(self, sim=None, exact=True, **kwargs):
        if sim is None:
            sim = JwavePATSimulator2D(**kwargs)
        if not (hasattr(sim, "forward") and hasattr(sim, "adjoint")):
            raise TypeError("sim 必须是 JwavePATSimulator2D（或提供 forward / adjoint 的同类对象）")
        self.sim = sim
        self.exact = bool(exact)
        self.image_shape = (int(sim.image_size_x), int(sim.image_size_y))
        self.sinogram_shape = (int(sim.num_sensor_points), int(sim.timestep))

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def A(self, x):
        """可微算子 A：[B, H, W] -> [B, N, T]。"""
        return _OpA.apply(self, x)

    def AT(self, y):
        """可微算子 Aᵀ：[B, N, T] -> [B, H, W]。"""
        return _OpAT.apply(self, y)

    def forward(self, x):
        """同 self.A(x)。"""
        return _OpA.apply(self, x)

    def adjoint(self, y):
        """同 self.AT(y)。"""
        return _OpAT.apply(self, y)

    def time_reverse(self, y):
        """时间反转重建 [B, N, T] -> [B, H, W]。TR 没有对应的转置，所以不可微（梯度被截断）。"""
        with torch.no_grad():
            return self._run("time_reverse", y)

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _run(self, which, t):
        """torch 张量 -> numpy -> 模拟器 -> numpy -> torch（放回 t 的设备和 dtype）。"""
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"输入必须是 torch.Tensor，实际为 {type(t).__name__}")
        if t.dim() not in (2, 3):
            raise ValueError(f"输入必须是 [H, W] / [N, T] 或 [B, H, W] / [B, N, T]，实际为 {tuple(t.shape)}")
        shape = self.image_shape if which == "forward" else self.sinogram_shape
        if t.shape[-2:] != shape:
            raise ValueError(f"{which} 期望末两维为 {shape}，实际为 {tuple(t.shape[-2:])}")

        arr = t.detach().cpu().numpy()
        if which == "forward":
            out = self.sim.forward(arr)
        elif which == "adjoint":
            out = self.sim.adjoint(arr, exact=self.exact)
        else:
            out = self.sim.time_reverse(arr)
        out = np.array(out, copy=True)  # 模拟器返回的是只读数组，拷贝成可写的连续数组
        return torch.from_numpy(out).to(device=t.device, dtype=t.dtype)

    # ------------------------------------------------------------------ #
    # 自检
    # ------------------------------------------------------------------ #
    def self_check(self, batch=2, seed=0, device="cpu"):
        """验证 <Ax, y> == <x, Aᵀy> 以及 torch 自动微分给出的梯度就是 Aᵀ。

        返回 (点积相对残差, autograd 梯度与 Aᵀ(Ax) 的相对差)。
        """
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(batch, *self.image_shape, generator=g).to(device).requires_grad_(True)
        y = torch.randn(batch, *self.sinogram_shape, generator=g).to(device)
        with torch.no_grad():
            lhs = (self.A(x) * y).sum()
            rhs = (x * self.AT(y)).sum()
            dot = abs(lhs - rhs).item() / abs(lhs).item()
            ref = self.AT(self.A(x))
        loss = 0.5 * self.A(x).pow(2).sum()
        loss.backward()
        grad = abs(x.grad - ref).max().item() / ref.abs().max().item()
        return dot, grad
