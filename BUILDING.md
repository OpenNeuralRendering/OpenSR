# Building OpenSR

Windows. Run the commands from the root of the repository.

## What you need

| Tool | Version |
|---|---|
| Visual Studio with "Desktop development with C++" | 2026 (18) |
| CMake | 3.24 or newer |
| Vulkan SDK | 1.4.357 was used. It has `glslangValidator`, `dxc` and `spirv-opt` (RX 6000 set) |
| Python | 3, required |

To run it you also need an `nvngx_dlss.dll` 310.5.3 or newer from a game you own (presets K, L and M). It is not in this
repository.

## Build

```
cmake -S runtime -B out/rt/build -G "Visual Studio 18 2026" -A x64
cmake --build out/rt/build --config Release
```

`out\rt\build\stage\` then holds:

- `OpenSrRuntime.dll` and `opensr\` (the RX 9000 kernels; the Linux ones are in `opensr\radv\`)
- `OptiScaler\plugins\opensr-amd.asi`, the plugin for the official OptiScaler, and `plugins\OpenSR.asi`, the older plugin

Turn the plugins off with `-DOSR_ASI=OFF -DOSR_ASI_LEGACY=OFF`.

## Kernel sets

The kernels are GLSL files. CMake compiles them to SPIR-V. Each card family is a build of its own:

| Cards | Extra option | Folder |
|---|---|---|
| RX 9000 | none | `stage\opensr` |
| RX 7000 | `-DOSR_GFX11=ON` | `stage\opensr-gfx11` |
| RX 6000 (preset K only) | `-DOSR_RDNA2=ON` | `stage\opensr-gfx103` |

```
cmake -S runtime -B out/rt/build-gfx11 -G "Visual Studio 18 2026" -A x64 -DOSR_GFX11=ON
cmake --build out/rt/build-gfx11 --config Release
```

**Build all three sets again and ship them with the DLL of the same version.** The kernels and the DLL change together.

## ACO records

On RX 9000 some kernels run as machine code made in advance with Mesa's compiler (`*.osra`, listed in `runtime\aco\aco.txt`).
CMake makes them only with `-DOSR_ACO_TOOLS=<folder>`. Without it the build works, and the driver compiles those kernels:
the image is right, and it is a little slower.

To make them, with no GPU:

1. In `tools\aco\`, put `build-mesa.cmd` and `mesa-25.3.6-nr-record.patch` from the OpenNR OptiScaler repository
   (`tools\aco-records\`), and clone Mesa 25.3.6 as `mesa`: `git clone --depth 1 -b mesa-25.3.6
   https://gitlab.freedesktop.org/mesa/mesa.git mesa`. Apply the patch in it: `git apply ..\mesa-25.3.6-nr-record.patch`.
2. `pip install meson ninja mako packaging pyyaml`, then run `tools\aco\build-mesa.cmd`.
3. Run `tools\aco\osr\build.cmd`.
4. Configure OpenSR with `-DOSR_ACO_TOOLS=<full path of tools\aco>` and build.

If you did not change those kernels, the `.osra` files of the last release work too: each one is tied to its exact SPIR-V
file.

## Plugin package

```
python asi/package/make_package.py <stage> <opensr-gfx11 folder> <opensr-gfx103 folder> <out.zip>
```

Don't use `asi\build\build_asi.sh` (MinGW). It no longer compiles: it leaves out
four source files, asks for a `NOTICE` file that does not exist, and MinGW does not have `d3dkmthk.h`, which the runtime needs.

## Tests

With a GPU: `osr_rt_validate` (D3D12) and `osr_rt_validate_vk` (Vulkan). They feed saved frames to the DLL and write the
output. The options are at the top of `runtime\validate\main.cpp` and `vk_main.cpp`. `osr_rt_validate --gen <folder> <width> <height> <frames>`
makes a moving scene to test with, without a GPU; `DEVELOPMENT.md` shows a full run. Frames from games are not in the repository. The best check is to run the last release and your
build on the same frames and compare the files byte by byte.

`asi\test\` and `asi-legacy\test\` have the plugin tests.

The build also runs `tools\fp8_mix_check.py`. If it fails, a kernel mixes two kinds of FP8 conversion that AMD's driver
compiles wrong. Split the kernel; don't remove the check.
