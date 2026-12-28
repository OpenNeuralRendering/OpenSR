# OpenSR

English | [Português (Brasil)](README.pt-BR.md) | [简体中文](README.zh-CN.md)

> **This project has ended.** The last version is 0.1.6, released in December 2026. It still works and can still be
> downloaded, but nobody maintains it: there will be no fixes and no support for new drivers or games, and issues and
> pull requests may get no answer.
>
> The code is free software under GPL-3.0-or-later. Forks are welcome: keep the license and the credits, and use a name of your
> own. Start with [BUILDING.md](BUILDING.md).
> See also [known issues](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/KNOWN-ISSUES.md)
> and [future drivers](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md).

OpenSR runs NVIDIA's DLSS Super Resolution networks (presets K, L and M) on AMD Radeon RX 9000 cards (RDNA4), with
kernels written from scratch. It is the Super Resolution runtime of the OpenNR project: when a game asks for DLSS
Super Resolution, OptiScaler hands the frame to OpenSR. RX 7000 cards and RDNA3 / RDNA 3.5 graphics are experimental, and so
are RX 6000 cards with preset K and Linux through Proton.

**Status:** 0.1.6, the last version, December 2026.

Copyright (c) 2026 OpenNR. License: GPL-3.0-or-later (see [License](#license)).

Discord: <https://discord.gg/2Tvt9KNWTt> · Ko-fi: <https://ko-fi.com/T6T213OVFE>

## Requirements

- **Card**: an RX 9000 card (RDNA4). RX 7000 cards and RDNA3 / RDNA 3.5 graphics are experimental, with a kernel set of
  their own (`opensr-gfx11\`); they gave correct images on four machines (two RX 7900 XTX, an RX 7800 XT and a Radeon
  8060S). RX 6000 cards (RDNA2) are experimental with preset K only, also with a kernel set of their own
  (`opensr-gfx103\`); an RX 6800 gave correct images in the test kit, and no RX 6000 has run it in a game yet. RDNA2
  integrated graphics and older cards are not supported.
- **Driver**: a current AMD Adrenalin driver (made and tested with 26.11.2 and 26.12.1). For drivers newer
  than this version, see [FUTURE-DRIVERS.md](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md). On Linux, Mesa's RADV: see
  [OpenNR on Linux](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/docs/LINUX.md).
- **Game**: a D3D12 or Vulkan game with DLSS Super Resolution (Vulkan through the OpenNR OptiScaler only, experimental).
- **NVIDIA's file**: `nvngx_dlss.dll` 310.5.3 or newer, for K, L and M (310.2.1 and 310.3.0 have K only; 310.1 and
  2.x are refused). OpenSR reads the network weights from this file on the player's PC when the game starts. Most recent
  games ship it. This project does not ship any NVIDIA file. Several builds of the same version exist; OpenSR checks the
  weights by their content, so any of them works.

## Install and use

### In the OpenNR OptiScaler

OpenSR is built into the [OpenNR OptiScaler fork](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler). Put
`OpenSrRuntime.dll` and the `opensr\` folder next to OptiScaler (RX 7000 also needs `opensr-gfx11\`, RX 6000 `opensr-gfx103\`), then in
`OptiScaler.ini`:

```
[OpenSR]
Enabled=true
Preset=K
```

OpenSR is also in the upscaler list of the Insert menu, with its own card for the options. OpenSR looks for
`nvngx_dlss.dll` in `opensr\` first, then in the game. If it cannot run (card, DLL, a render size above the output, an
error), the game gets FSR for the rest of the session.

### As a plugin for the official OptiScaler

There are two plugins. Use the one for your OptiScaler version.

**OptiScaler 0.10 (the nightly builds with the plugin API): `opensr-amd.asi`**, written by TheAutomatic. It carries the
runtime inside it and adds an OpenSR tab under PLUGINS in OptiScaler's menu.

1. Copy `OptiScaler\plugins\opensr-amd.asi` and the `opensr-amd\` folder next to OptiScaler, keeping the folders.
2. In `OptiScaler.ini`: `[Plugins] LoadAsiPlugins=true` and `[Upscalers] Dx12Upscaler=OpenSR`.

**OptiScaler 0.9.5 and older: `OpenSR.asi`**, the plugin of the earlier versions. The rest of this section is about it.

`OpenSR.asi` works with the official OptiScaler (tested with 0.9.5). In our fork the plugin turns itself off, because
OpenSR is already built in.

1. Copy `plugins\OpenSR.asi` into OptiScaler's `plugins\` folder.
2. Copy `opensr\` (and `opensr-gfx11\` for RX 7000) and `OpenSR.ini` next to OptiScaler.
3. In `OptiScaler.ini`: `[Plugins] LoadAsiPlugins=true`. If the game starts with another working folder, give the full
   path in `[Plugins] Path`.
4. Turn on DLSS in the game. A notice "OpenSR / on: preset ..." shows in the top right corner.

In game, the OpenSR sidebar opens and closes with OptiScaler's menu key (**Insert**), beside OptiScaler's menu, or alone
with **Ctrl+F10**; **Esc** closes it. It holds the on / off switch, the options below and a status table, in English,
Portuguese or Chinese (the Windows language by default). **Ctrl+F11** turns OpenSR on and off. The keys can be changed in
`OpenSR.ini` (`[Overlay] MenuKey`, `[Overlay] PanelKey`, `[OpenSR] ToggleKey`).

### Options

| Option | Values | What it does |
|---|---|---|
| `Preset` | `K`, `L`, `M` (plugin: also `auto`) | K is the lightest; L and M are newer and heavier. `auto` uses the preset the game asks for when it is K, L or M, otherwise K |
| `Fast` | `true` (default), `false` | L and M: simpler maths inside the network, faster with the same look |
| `HistoryFilter` | `false` (default), `true` | L and M: the filter for the previous frames as NVIDIA's (slower) |

## Performance and quality

GPU time per frame, RX 9070 XT, outside a game:

| | 1080p Quality | 1440p Quality | 1080p DLAA |
|---|---|---|---|
| K | 0.70 ms | 1.19 ms | 0.72 ms |
| L | 1.86 ms | 2.15 ms | 3.73 ms |
| M | 1.28 ms | 1.54 ms | 2.48 ms |

In Cyberpunk 2077 at 1080p Quality on the same card (ray tracing off), the panel showed K 0.76 ms, L 1.75 ms, M 1.25 ms.

0.1.3 on the same card, 1080p Quality, outside a game: K 0.71 ms, L 1.73 ms, M 1.17 ms. L and M keep their history
in textures there by default (see [How it works](#how-it-works)).

RX 7000 and RDNA 3.5, outside a game (test kit 2.0 run by players, L and M with the fast profile):

| | M 1080p Quality | M 1440p Quality | M 1080p DLAA | L 1080p Quality | L 1440p Quality | L 1080p DLAA |
|---|---|---|---|---|---|---|
| RX 7900 XTX (driver 32.0.32015.16001) | 2.34 ms | 4.13 ms | 4.68 ms | 3.46 ms | 6.23 ms | 7.22 ms |
| RX 7900 XTX (driver 32.0.32015.7029) | 2.43 ms | 4.30 ms | 4.81 ms | 3.60 ms | 6.37 ms | 7.42 ms |
| RX 7800 XT (driver 32.0.32015.7029) | 4.19 ms | 7.11 ms | 8.31 ms | 6.26 ms | 10.82 ms | 12.89 ms |
| Radeon 8060S (driver 32.0.31032.1003) | 8.59 ms | 16.75 ms | 18.48 ms | 14.19 ms | 25.30 ms | 29.91 ms |

That is 2 to 9% less than the previous RX 7000 build, measured in the same run on each machine. K at 1080p Quality, from
an earlier kit: RX 7900 XTX 0.77-0.82 ms, RX 7800 XT 1.26-1.31 ms, Radeon 8060S 2.36 ms.

On RX 7000 the L and M times are the limit of the card (no FP8, slower matrix instructions).

RX 6000, outside a game (RX 6800 at stock settings, test kit 10 run by a player): K at 1080p Quality 3.80 ms, at 1440p
Quality 6.56 ms.

Quality against NVIDIA's own output (captured on an RTX 50 series card), average PSNR over a sequence with history,
default options:

| | Quality | Balanced | Performance | DLAA |
|---|---|---|---|---|
| K | 68.39 dB | 68.23 dB | 67.42 dB | 68.84 dB |
| L | 51.70 dB | 51.11 dB | 50.01 dB | 53.19 dB |
| M | 50.36 dB | 49.41 dB | 48.15 dB | 52.02 dB |

## How it works

- The runtime reads the network weights from the player's `nvngx_dlss.dll` at startup. It finds them by the file's
  sections and, when the layout differs, by the content of each tensor (SHA-256).
- The kernels are our own GLSL compute shaders, compiled to SPIR-V. They run on the game's own D3D12 device and are
  recorded into the game's command list. In a Vulkan game they run on the game's own Vulkan device (OptiScaler adds
  what they need when the game creates it) and are recorded into the game's command buffer; there the inputs and the
  output are read and written in place when the game's images allow it, and copied when they don't.
- The kernels read the game's colour, depth and motion textures directly when the format allows it (colour RGBA16F or
  R11G11B10F; depth R32F, D32F, D32S8 or R16F; motion RG16F, RG32F or RGBA16F). Other formats (8- and 10-bit colour,
  D24 or 16-bit depth, 16-bit UNORM and SNORM, RGB32F, extended range RGB10A2, 5- and 4-bit colour) go through a
  conversion copy first. With motion in RGBA16F (Cyberpunk 2077 with ray tracing),
  reading it directly saves 0.04 to 0.08 ms per frame at 1080p Quality on an RX 9070 XT.
- On RX 9000 in D3D12 games, L and M keep their history in textures read through the hardware sampler: 4 to 10% less
  GPU time, same quality. `[OpenSR] HistoryTexture=false` (or `OSR_RRL_TEX=0`) keeps it in buffers, for diagnosis.
- On RX 9000, L and M use FP8 matrix instructions. Some kernels can use machine code built ahead of time by Mesa's ACO
  compiler (list in `opensr\aco\aco.txt`); without it, the driver's compiler is used.

### Clean room

- The kernels, the weight loader and the runtime are our own work. No GPL port of DLSS was opened or used, and no
  OptiScaler code is copied here.
- What the networks do was worked out from NVIDIA's DLL and from captures of NVIDIA's runtime on NVIDIA hardware, and
  the output is checked against those captures.
- No NVIDIA binaries, weights or extracted kernels are in this repository or its packages.

## Building

[BUILDING.md](BUILDING.md) has every option, the other kernel sets and the tests. [DEVELOPMENT.md](DEVELOPMENT.md) explains the code, for
anyone who wants to continue it.

Needs Visual Studio 2026 (MSVC), CMake 3.24 or newer, Python 3 and the Vulkan SDK (for `glslangValidator`, `dxc` and
`spirv-opt`).

```
cmake -S runtime -B out/rt/build -G "Visual Studio 18 2026" -A x64
cmake --build out/rt/build --config Release
```

`out\rt\build\stage\` then holds `OpenSrRuntime.dll`, `opensr\` and `plugins\OpenSR.asi`. The C interface is in
`runtime\include\opensr_api.h`. The RX 7000 kernels come from a second build with `-DOSR_GFX11=ON`, which writes
`stage\opensr-gfx11\`, and the RX 6000 ones from a third with `-DOSR_RDNA2=ON`, which writes `stage\opensr-gfx103\`.

## Known limits

- D3D12 and Vulkan only. D3D11 games are not supported. In Vulkan games the device is prepared when the game creates
  it: OpenSR only appears in a Vulkan game started with OptiScaler already in place, and `[OpenSR] Enabled=true` is
  needed in games whose Vulkan instance is older than 1.3. Vulkan is experimental, and Red Dead Redemption 2
  is the one game tried. Up to 0.1.5 it took several times its D3D12 time there, because AMD's driver compiles differently
  for some games, by their name; newer versions compile their kernels apart from that. The OpenNR Installer only offers OpenSR in D3D12 games.
- OpenSR is not used when the render size is larger than the output.
- RX 6000: preset K only; L and M are too slow there.
- Linux: only the RX 9070 XT has been tested.
- With the plugin on the official OptiScaler, OptiScaler does not see the upscaling while OpenSR runs: output scaling,
  RCAS sharpening, switching the upscaler in the menu and frame generation fed by the upscaler do not apply, and the
  OptiScaler menu shows "Please select DLSS or XeSS...". Use the OpenSR sidebar instead.
- Not tested: the plugin with OptiScaler 10, the plugin on RX 7000 in a game, most games besides Cyberpunk 2077.

## Related projects

- [OpenRR](https://github.com/OpenNeuralRendering/OpenRR): DLSS Ray Reconstruction on AMD.
- [OpenFG](https://github.com/OpenNeuralRendering/OpenFG): DLSS Frame Generation on AMD.
- [OpenNR OptiScaler fork](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) and the
  [OpenNR Installer](https://github.com/zmodelerlover/OpenNR-Installer/releases).

## Credits

- mochizuki0323 ([DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)): the ACO loader that `runtime\src\aco_pal.hpp`
  is adapted from.
- TheAutomatic (OpenRR-ASI): the plugin's sidebar is adapted from his
  menu, and the history textures of L and M come from his OpenSR work.
- Emion: testing the RX 6000 kernels on a real RX 6900 XT.
- j0nsh1n ([rdna4-study](https://github.com/j0nsh1n/rdna4-study)): the RDNA 4 and FP8 research behind several of the
  RX 9000 kernels.
- The players who ran the RX 7000, RX 6000 and Linux test kits.

## License

Copyright (c) 2026 OpenNR.

OpenSR is free software under the GNU General Public License, version 3 or (at your option) any later version
(GPL-3.0-or-later). The full text is in [`LICENSE`](LICENSE). Third-party parts keep their own licenses, listed in
[`THIRD_PARTY.md`](THIRD_PARTY.md).

mochizuki0323, TheAutomatic and PotterSkxawng may also use this code under the MIT License: see [`MIT-PERMISSION.md`](MIT-PERMISSION.md).

Test builds handed out before this change were released under the MIT License and stay under it.

NVIDIA, DLSS and the DLSS models are NVIDIA's. This project is not affiliated with NVIDIA or AMD.
