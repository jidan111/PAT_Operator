# -*- coding: utf-8 -*-
"""
PAT 物理系统最终配置（探头 + 采集卡 + 仿真对齐）
归档日期：2026-12-22
来源：
  - 探头：Evident V309-SU 出厂检测证书（S/N 1443145，ASTM E1065，2023-05-23）
  - 采集卡：AlazarTech ATS9350（设备管理器实测 + ATS9350 User Manual + ATS-SDK 23.2.1）
"""

# ============================================================
# 1. 探头（Evident V309-SU，水浸单晶纵波，0.5 in 平晶片）
# ============================================================
PROBE_V309_SU_SN1443145 = {
    "model": "Evident V309-SU",
    "serial": "1443145",
    "nominal_freq_hz": 5.00e6,   # 标称 5 MHz
    "center_freq": 5.33e6,       # Hz，证书实测中心频率（峰值 5.08 MHz）
    "bandwidth": 65.48,          # %，-6 dB 相对带宽（约 3.38–7.07 MHz）
}

PROBE_V309_SU_SN1455808 = {
    "model": "Evident V309-SU",
    "serial": "1455808",
    "nominal_freq_hz": 5.00e6,
    "center_freq": 5.00e6,       # 暂无证书，暂按标称值，拿到实测后替换
    "bandwidth": 65.48,          # 同型号参考 SN1443145 的实测带宽（待证书确认）
}

# ============================================================
# 2. 采集卡（AlazarTech ATS9350 PCIe Digitizer）
# ============================================================
DAQ_ATS9350 = {
    "model": "AlazarTech ATS9350",
    "channels": 2,                 # 2 路模拟输入（不能同时接 8 支探头）
    "max_sample_rate_hz": 500e6,   # 每通道最高 500 MS/s
    "sample_rates_hz": [           # 内部可选离散采样率（含 20 MS/s）
        1e3, 2e3, 5e3, 10e3, 20e3, 50e3, 100e3, 200e3, 500e3,
        1e6, 2e6, 5e6, 10e6, 20e6, 50e6, 100e6, 125e6, 250e6, 500e6,
    ],
    "resolution_bits": 12,         # 12 bit -> 4096 级
    "bandwidth_hz": 250e6,         # 250 MHz 全功率模拟带宽
    "input_impedance_ohm": 50,
    "input_ranges_v": [0.04, 0.1, 0.2, 0.4, 1.0, 2.0, 4.0],  # ±V，软件可选
    "coupling": ["AC", "DC"],
    "min_record_samples": 256,     # 每道最少 256 点
    "record_alignment": 32,        # 记录长度需为 32 的倍数
    "pcie": "Gen1 x8",
    "bw_limit_supported": False,   # 不支持 AlazarSetBWLimit
}

# 单次采集建议参数（对应 LabVIEW AlazarConfigureBoard / AlazarAcquireData）
ACQ_SETTINGS = {
    "sample_rate_hz": 20e6,        # 20 MS/s，对齐仿真 fs
    "samples_per_record": 512,     # 合法：>=256 且 32 的倍数；也可多录 (如 4096) 后截前 512 点
    "records_per_buffer": 1,
    "channels": [1],               # 单路采集；双路用 [1, 2]
    "input_range_v": 1.0,          # 示例 ±1 V；按信号幅度在 ±40 mV ~ ±4 V 之间选
    "coupling": "AC",
    "trigger": "external",         # 外部触发；无触发可用软件触发
}

# ============================================================
# 3. 与 PAT 仿真对齐的参数（JwavePATSimulator2D / KwavePAT*）
# ============================================================
PAT_SIM_ALIGNED = {
    "fs": 20e6,              # Hz；dt = 1/fs = 50 ns
    "timestep": 512,         # 点/道 -> 25.6 µs 记录窗
    "center_freq": 5.33e6,   # Hz，来自 V309-SU 证书实测
    "bandwidth": 65.48,      # %，来自 V309-SU 证书实测
    # 其余几何/数值参数沿用 PAT_Tools 默认值：
    # sensor_radius=19e-3, num_sensor_points=512, sensor_angle=2*pi,
    # sound_speed=1500, density=1000, grid_size=506, image_size=256
}

# 示例：
# from PAT_Tools.JwavePAT2DTools import JwavePATSimulator2D
# sim = JwavePATSimulator2D(
#     center_freq=PAT_SIM_ALIGNED["center_freq"],
#     bandwidth=PAT_SIM_ALIGNED["bandwidth"],
#     fs=PAT_SIM_ALIGNED["fs"],
#     timestep=PAT_SIM_ALIGNED["timestep"],
# )
if __name__ == "__main__":
    print("Probe :", PROBE_V309_SU_SN1443145["center_freq"], "Hz /",
          PROBE_V309_SU_SN1443145["bandwidth"], "%")
    print("DAQ   :", DAQ_ATS9350["model"], "-", DAQ_ATS9350["channels"], "ch,",
          DAQ_ATS9350["max_sample_rate_hz"], "S/s,", DAQ_ATS9350["resolution_bits"], "bit")
    print("Sim   : fs =", PAT_SIM_ALIGNED["fs"], "Hz, timestep =", PAT_SIM_ALIGNED["timestep"])
