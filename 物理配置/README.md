# PAT 物理配置

PAT 硬件（探头 + 采集卡）的参数档案与仿真对齐配置，归档日期 2026-12-22。

## 目录

```
物理配置/
├── README.md                               本文件
├── pat物理参数.py                           探头 / 采集卡 / 仿真对齐 最终配置（可直接 import）
├── 探头_V309-SU/
│   ├── V309-SU探头参数档案.docx             探头组参数档案（证书实测 + 使用说明）
│   └── V309-SU_原始资料/
│       ├── V309-SU_SN1443145_检测证书_20230523.jpg
│       ├── V309-SU_SN1443145_铭牌.jpg
│       └── V309-SU_SN1455808_铭牌.jpg
└── 采集卡_ATS9350/
    ├── ATS9350采集卡参数档案.docx           采集卡参数档案 + fs/timestep 对齐
    ├── ATS9350_User_Manual.pdf              官方用户手册（66 页）
    └── ATS9350_设备管理器截图.jpg            设备识别截图（DESKTOP-CAB52GH）
```

## 速查

| 项 | 值 |
|---|---|
| 探头 | Evident V309-SU（S/N 1443145、1455808），0.5 in 平晶片，标称 5 MHz |
| 探头实测（S/N 1443145） | 中心频率 **5.33 MHz**，−6 dB 带宽 **65.48%**（约 3.38–7.07 MHz） |
| 采集卡 | **AlazarTech ATS9350**，2 通道，12 bit，500 MS/s/通道，250 MHz 带宽，50 Ω，±40 mV–±4 V |
| 采集接口 | PCIe Gen1 ×8，LabVIEW 2019 + ATS-SDK（23.2.1 / 旧 7.1.5） |
| 仿真对齐 | `fs = 20 MHz`、`timestep = 512`（25.6 µs）、`center_freq = 5.33e6`、`bandwidth = 65.48` |

## 关键结论

1. **探头**：仿真应使用证书实测 `center_freq=5.33e6 Hz`、`bandwidth=65.48%`，不要用代码默认的 4.89 MHz / 100%。
2. **采集卡**：ATS9350 支持 20 MS/s 档位，正好对应仿真的 `fs=20 MHz`；512 点满足最小 256 点、32 点对齐要求。
3. **通道数限制**：卡只有 2 路模拟输入，8 支探头不能同时采集，需要外部多路复用开关或分 4 次采（每次 2 路）。
4. **长度建议**：512 点只覆盖 25.6 µs，声波绕 38 mm 环约需 25.3 µs，余量很小；建议采集端多录（如 4096 点）后截取。

## 原始资料下载页

- ATS9350 产品页：https://www.alazartech.com/en/product/ats9350/8
- ATS9350 User Manual：https://www.alazartech.com/en/download/product/400/284/
- ATS-SDK User Guide：https://docs.alazartech.com/ats-sdk-user-guide/23-2-1/
