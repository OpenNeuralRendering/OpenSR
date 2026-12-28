# OpenSR

[English](README.md) | [Português (Brasil)](README.pt-BR.md) | 简体中文

> **本项目已结束。** 最后一个版本是 0.1.6，于 2026 年 12 月发布。它仍可使用和下载，但已无人维护：不会再有修复，也不会支持新的驱动或游戏，
> issue 和 pull request 可能得不到回复。
>
> 代码是以 GPL-3.0-or-later 发布的自由软件。欢迎 fork：请保留许可证和署名，并使用你自己的名称。请从 [BUILDING.md](BUILDING.md) 开始，
> 另见[已知问题](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/KNOWN-ISSUES.md)和[未来的驱动](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md)（英文）。

> 本中文说明由非母语者撰写，尚未经过母语者审校。如有不准确或不自然之处，欢迎指正。

OpenSR 在 AMD Radeon RX 9000 系列显卡（RDNA4）上运行 NVIDIA DLSS Super Resolution（超分辨率）的网络（预设 K、L、M），
所有 kernel 均为从零编写。它是 OpenNR 项目的超分辨率运行时：游戏请求 DLSS Super Resolution 时，由 OptiScaler 把画面
交给 OpenSR。RX 7000 系列显卡和 RDNA3 / RDNA 3.5 核显为实验性支持；RX 6000 系列（仅预设 K）和
通过 Proton 运行的 Linux 也是实验性支持。

**状态：** 0.1.6，最后一个版本，2026 年 12 月。

Copyright (c) 2026 OpenNR。许可证：GPL-3.0-or-later（见[许可证](#许可证)）。

Discord：<https://discord.gg/2Tvt9KNWTt> · Ko-fi：<https://ko-fi.com/T6T213OVFE>

## 运行要求

- **显卡**：RX 9000 系列（RDNA4）。RX 7000 系列和 RDNA3 / RDNA 3.5 核显为实验性支持，使用单独的一套 kernel
  （`opensr-gfx11\`）；已在四台机器上得到正确画面（两块 RX 7900 XTX、一块 RX 7800 XT、一台 Radeon 8060S）。
  RX 6000 系列（RDNA2）为实验性支持，仅限预设 K，同样使用单独的一套 kernel（`opensr-gfx103\`）；一块 RX 6800 在测试包中
  得到了正确画面，目前还没有 RX 6000 在游戏中运行过。RDNA2 核显及更早的显卡不支持。
- **驱动**：较新的 AMD Adrenalin 驱动（使用 26.11.2 和 26.12.1 开发和测试）。比本版本更新的驱动请见
  [FUTURE-DRIVERS.md](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md)（英文）。在 Linux 上使用 Mesa 的 RADV：见
  [OpenNR on Linux](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/docs/LINUX.md)（英文）。
- **游戏**：支持 DLSS Super Resolution 的 D3D12 或 Vulkan 游戏（Vulkan 仅通过 OpenNR 的 OptiScaler，实验性）。
- **NVIDIA 文件**：`nvngx_dlss.dll` 310.5.3 或更新版本，可用 K、L、M（310.2.1 和 310.3.0 只有 K；310.1 和 2.x 会被
  拒绝）。游戏启动时，OpenSR 在玩家自己的电脑上从这个文件读取网络权重。大多数较新的游戏都自带此文件。本项目不分发任何
  NVIDIA 文件。同一版本存在多个不同的构建；OpenSR 按内容校验权重，所以哪一个都可以用。

## 安装与使用

### 在 OpenNR 版 OptiScaler 中

OpenSR 已内置于 [OpenNR 的 OptiScaler 分支](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler)。把
`OpenSrRuntime.dll` 和 `opensr\` 文件夹放到 OptiScaler 旁边（RX 7000 还需要 `opensr-gfx11\`，RX 6000 需要
`opensr-gfx103\`），然后在
`OptiScaler.ini` 中设置：

```
[OpenSR]
Enabled=true
Preset=K
```

OpenSR 也会出现在 Insert 菜单的超分列表中，并有单独的选项面板。OpenSR 先在 `opensr\` 中查找 `nvngx_dlss.dll`，然后在
游戏目录中查找。如果无法运行（显卡、DLL、渲染分辨率高于输出分辨率、出错），本次游戏剩余时间改用 FSR。

### 作为官方 OptiScaler 的插件

共有两个插件，请按你的 OptiScaler 版本选择。

**OptiScaler 0.10（带插件 API 的 nightly 版本）：`opensr-amd.asi`**，由 TheAutomatic 编写。插件内含运行时，并在 OptiScaler
菜单的 PLUGINS 下添加 OpenSR 标签页。

1. 把 `OptiScaler\plugins\opensr-amd.asi` 和 `opensr-amd\` 文件夹复制到 OptiScaler 旁边，保持目录结构。
2. 在 `OptiScaler.ini` 中设置 `[Plugins] LoadAsiPlugins=true` 和 `[Upscalers] Dx12Upscaler=OpenSR`。

**OptiScaler 0.9.5 及更早版本：`OpenSR.asi`**，即之前版本的插件。本节其余内容均针对它。

`OpenSR.asi` 可用于官方原版 OptiScaler（已在 0.9.5 上测试）。在我们的分支里插件会自动关闭，因为 OpenSR 已经内置。

1. 把 `plugins\OpenSR.asi` 复制到 OptiScaler 的 `plugins\` 文件夹。
2. 把 `opensr\`（RX 7000 还有 `opensr-gfx11\`）和 `OpenSR.ini` 复制到 OptiScaler 旁边。
3. 在 `OptiScaler.ini` 中设置 `[Plugins] LoadAsiPlugins=true`。如果游戏以其他工作目录启动，请在 `[Plugins] Path`
   中填写完整路径。
4. 在游戏中开启 DLSS。右上角会显示 "OpenSR / on: preset ..." 提示。

游戏内，OpenSR 侧边栏随 OptiScaler 的菜单键（**Insert**）打开和关闭，显示在 OptiScaler 菜单旁边；也可以用 **Ctrl+F10**
单独打开；**Esc** 关闭。侧边栏里有开关、下面的选项和状态表，语言为英文、葡萄牙文或中文（默认跟随 Windows 语言）。
**Ctrl+F11** 开启或关闭 OpenSR。按键可以在 `OpenSR.ini` 中修改（`[Overlay] MenuKey`、`[Overlay] PanelKey`、
`[OpenSR] ToggleKey`）。

### 选项

| 选项 | 取值 | 作用 |
|---|---|---|
| `Preset` | `K`、`L`、`M`（插件还可以用 `auto`） | K 最轻；L 和 M 更新、开销更大。`auto` 在游戏请求 K、L 或 M 时使用该预设，否则用 K |
| `Fast` | `true`（默认）、`false` | L 和 M：网络内部使用更简单的计算，更快，画面不变 |
| `HistoryFilter` | `false`（默认）、`true` | L 和 M：历史帧滤波与 NVIDIA 相同（更慢） |

## 性能与画质

每帧 GPU 耗时，RX 9070 XT，游戏外测试：

| | 1080p Quality | 1440p Quality | 1080p DLAA |
|---|---|---|---|
| K | 0.70 ms | 1.19 ms | 0.72 ms |
| L | 1.86 ms | 2.15 ms | 3.73 ms |
| M | 1.28 ms | 1.54 ms | 2.48 ms |

同一块显卡在《赛博朋克 2077》1080p Quality 下（关闭光线追踪），面板显示 K 0.76 ms、L 1.75 ms、M 1.25 ms。

0.1.3 在同一块显卡上，1080p Quality，游戏外：K 0.71 ms、L 1.73 ms、M 1.17 ms。L 和 M 在这里默认把历史帧保存在纹理中
（见[工作原理](#工作原理)）。

RX 7000 与 RDNA 3.5，游戏外测试（玩家运行的 2.0 版测试包，L 和 M 使用快速配置）：

| | M 1080p Quality | M 1440p Quality | M 1080p DLAA | L 1080p Quality | L 1440p Quality | L 1080p DLAA |
|---|---|---|---|---|---|---|
| RX 7900 XTX（驱动 32.0.32015.16001） | 2.34 ms | 4.13 ms | 4.68 ms | 3.46 ms | 6.23 ms | 7.22 ms |
| RX 7900 XTX（驱动 32.0.32015.7029） | 2.43 ms | 4.30 ms | 4.81 ms | 3.60 ms | 6.37 ms | 7.42 ms |
| RX 7800 XT（驱动 32.0.32015.7029） | 4.19 ms | 7.11 ms | 8.31 ms | 6.26 ms | 10.82 ms | 12.89 ms |
| Radeon 8060S（驱动 32.0.31032.1003） | 8.59 ms | 16.75 ms | 18.48 ms | 14.19 ms | 25.30 ms | 29.91 ms |

比上一个 RX 7000 版本少 2% 到 9%（每台机器在同一轮测试中对比）。K 在 1080p Quality 下的耗时来自更早的测试包：
RX 7900 XTX 0.77-0.82 ms，RX 7800 XT 1.26-1.31 ms，Radeon 8060S 2.36 ms。

在 RX 7000 上，L 和 M 的耗时就是这类显卡的上限（没有 FP8，矩阵指令更慢）。

RX 6000，游戏外测试（默认设置的 RX 6800，由玩家运行的第 10 版测试包）：K 在 1080p Quality 下 3.80 ms，1440p Quality 下
6.56 ms。

画质对比（以 NVIDIA 自身输出为基准，在 RTX 50 系列显卡上采集）：带历史帧序列的平均 PSNR，默认选项：

| | Quality | Balanced | Performance | DLAA |
|---|---|---|---|---|
| K | 68.39 dB | 68.23 dB | 67.42 dB | 68.84 dB |
| L | 51.70 dB | 51.11 dB | 50.01 dB | 53.19 dB |
| M | 50.36 dB | 49.41 dB | 48.15 dB | 52.02 dB |

## 工作原理

- 运行时在启动时从玩家的 `nvngx_dlss.dll` 读取网络权重。它按文件的节（section）定位权重；布局不同时，按每个张量的
  内容（SHA-256）查找。
- kernel 是我们自己编写的 GLSL 计算着色器，编译为 SPIR-V。它们运行在游戏自己的 D3D12 设备上，并录制进游戏的命令列表。
  在 Vulkan 游戏中，它们运行在游戏自己的 Vulkan 设备上（游戏创建设备时由 OptiScaler 加入所需的功能），并录制进游戏的
  命令缓冲区；游戏图像允许时，输入和输出直接原位读写，否则经过复制。
- 格式允许时，kernel 直接读取游戏的颜色、深度和运动矢量纹理（颜色 RGBA16F 或 R11G11B10F；深度 R32F、D32F、D32S8 或
  R16F；运动矢量 RG16F、RG32F 或 RGBA16F）。其他格式（8 位和 10 位颜色、D24 或 16 位深度、16 位
  UNORM 和 SNORM、RGB32F、扩展范围的 RGB10A2、5 位和 4 位颜色）先经过一次转换复制。运动矢量为
  RGBA16F 时（开启光线追踪的《赛博朋克 2077》），直接读取在 RX 9070 XT 上 1080p Quality 每帧节省 0.04 到 0.08 ms。
- 在 RX 9000 上的 D3D12 游戏中，L 和 M 把历史帧保存在纹理中，由显卡的硬件采样器读取：GPU 耗时减少 4% 到 10%，画质相同。
  `[OpenSR] HistoryTexture=false`（或 `OSR_RRL_TEX=0`）会让它留在缓冲区中，用于排查问题。
- 在 RX 9000 上，L 和 M 使用 FP8 矩阵指令。部分 kernel 可以使用由 Mesa 的 ACO 编译器预先生成的机器码（列表见
  `opensr\aco\aco.txt`）；没有时使用驱动自带的编译器。

### 净室实现（Clean room）

- kernel、权重加载器和运行时都是我们自己的成果。没有打开或使用任何 DLSS 的 GPL 移植，也没有复制 OptiScaler 的代码。
- 网络的行为是根据 NVIDIA 的 DLL 以及在 NVIDIA 硬件上采集的 NVIDIA 运行时数据分析得出的，输出会与这些采集结果对比
  验证。
- 本仓库及其发布包中不含任何 NVIDIA 二进制文件、权重或提取出的 kernel。

## 编译

[BUILDING.md](BUILDING.md) 列出所有选项、其他 kernel 集和测试方法。[DEVELOPMENT.md](DEVELOPMENT.md) 讲解代码结构，供想继续开发的人参考（均为英文）。

需要 Visual Studio 2026（MSVC）、CMake 3.24 或更新版本、Python 3，以及 Vulkan SDK（用于 `glslangValidator`、`dxc` 和 `spirv-opt`）。

```
cmake -S runtime -B out/rt/build -G "Visual Studio 18 2026" -A x64
cmake --build out/rt/build --config Release
```

完成后 `out\rt\build\stage\` 中包含 `OpenSrRuntime.dll`、`opensr\` 和 `plugins\OpenSR.asi`。C 接口在
`runtime\include\opensr_api.h`。RX 7000 的 kernel 来自加上 `-DOSR_GFX11=ON` 的第二次编译，输出到
`stage\opensr-gfx11\`；RX 6000 的 kernel 来自加上 `-DOSR_RDNA2=ON` 的第三次编译，输出到 `stage\opensr-gfx103\`。

## 已知限制

- 仅支持 D3D12 和 Vulkan。不支持 D3D11 游戏。Vulkan 游戏的设备在游戏创建它时准备：只有在 OptiScaler 已安装的情况下启动的
  Vulkan 游戏才会出现 OpenSR；Vulkan 实例版本低于 1.3 的游戏需要 `[OpenSR] Enabled=true`。Vulkan 为实验性支持，只测试过
  《荒野大镖客：救赎 2》。0.1.5 及之前的版本在该游戏中耗时是 D3D12 下的数倍，因为 AMD 驱动会按游戏名称对部分游戏采用不同的
  编译方式；更新的版本会避开这一点单独编译 kernel。OpenNR Installer 只在 D3D12
  游戏中提供 OpenSR。
- 渲染分辨率高于输出分辨率时不使用 OpenSR。
- RX 6000：仅支持预设 K；L 和 M 在这类显卡上太慢。
- Linux：只测试过 RX 9070 XT。
- 在官方 OptiScaler 上使用插件时，OpenSR 运行期间 OptiScaler 看不到超分过程：输出缩放、RCAS 锐化、在菜单中切换超分
  以及以超分为输入的帧生成都不生效，OptiScaler 菜单会显示 "Please select DLSS or XeSS..."。请改用 OpenSR 侧边栏。
- 未测试：插件配合 OptiScaler 10、插件在 RX 7000 上的游戏内运行、《赛博朋克 2077》以外的大多数游戏。

## 相关项目

- [OpenRR](https://github.com/OpenNeuralRendering/OpenRR)：在 AMD 上运行 DLSS Ray Reconstruction（光线重建）。
- [OpenFG](https://github.com/OpenNeuralRendering/OpenFG)：在 AMD 上运行 DLSS Frame Generation（帧生成）。
- [OpenNR 的 OptiScaler 分支](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) 和
  [OpenNR 安装器](https://github.com/zmodelerlover/OpenNR-Installer/releases)。

## 致谢

- mochizuki0323（[DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)）：`runtime\src\aco_pal.hpp` 改编自其 ACO
  加载器。
- TheAutomatic（OpenRR-ASI）：插件的侧边栏改编自他的菜单；L 和 M 的纹理历史帧来自他在 OpenSR 上的工作。
- Emion：在真实的 RX 6900 XT 上测试 RX 6000 的 kernel。
- j0nsh1n（[rdna4-study](https://github.com/j0nsh1n/rdna4-study)）：多个 RX 9000 kernel 背后的 RDNA 4 与 FP8 研究。
- 运行 RX 7000、RX 6000 和 Linux 测试包的玩家们。

## 许可证

Copyright (c) 2026 OpenNR。

OpenSR 是自由软件，采用 GNU 通用公共许可证第 3 版或（由你选择）任何更新的版本（GPL-3.0-or-later）。完整文本见
[`LICENSE`](LICENSE)。第三方部分保留各自的许可证，列于 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

mochizuki0323、TheAutomatic 与 PotterSkxawng 也可以按 MIT 许可证使用本代码：见 [`MIT-PERMISSION.md`](MIT-PERMISSION.md)。

此前分发的测试版本以 MIT 许可证发布，并继续适用 MIT 许可证。

NVIDIA、DLSS 及 DLSS 模型归 NVIDIA 所有。本项目与 NVIDIA 和 AMD 均无关联。
