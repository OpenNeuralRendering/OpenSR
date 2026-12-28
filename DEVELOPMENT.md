# Developing OpenSR

For someone who wants to continue this code. [BUILDING.md](BUILDING.md) says how to compile it.

## What it is

OpenSR runs the networks of DLSS Super Resolution on AMD cards. The code is ours. The numbers of the networks (the weights) are read
from the player's own `nvngx_dlss.dll` and never saved in this repository.

There are three presets in two families:

- **K** (`model_k.cpp`): a transformer with 11 layers, hidden state and a history of the previous frames.
- **L and M** (`model_rrl.cpp`): a U-Net with windows of 4x4, a head, and a final pass that mixes in the history.

A host (OptiScaler or a plugin) loads `OpenSrRuntime.dll`, asks for the function table with `OsrGetApi`, calls `Create` once and
`Evaluate` once per frame. `runtime\include\opensr_api.h` documents every field. The work goes into the game's own command list.

## Where things are

| Path | What |
|---|---|
| `runtime\src\runtime.cpp` | the C interface, the inputs and the output, timing |
| `runtime\src\context.hpp` | what the two model files share |
| `runtime\src\model_k.cpp`, `model_rrl.cpp` | which kernels run, in which order, with which buffers |
| `runtime\src\weights*.cpp`, `dll_map.hpp`, `dll_find.cpp` | find the weights in NVIDIA's DLL |
| `runtime\src\d3d12.cpp`, `vkc.cpp` | run the kernels on the game's D3D12 device (see below) |
| `runtime\src\vkexec.cpp` | runs the kernels on a Vulkan device: RX 6000, Vulkan games, and the reserve path |
| `runtime\src\vk_host.cpp`, `vk_twin.cpp` | set up a Vulkan game's device; compile apart from the driver's profile for that game |
| `runtime\src\aco_pal.hpp`, `elf_trim.hpp` | machine code made in advance; small edits on the driver's code |
| `runtime\src\fmt_x.hpp` | texture formats that need a conversion |
| `gpu\shaders\` | the kernels, in GLSL. `hl_*`, `pwin_*`, `fc` are K; `rrl_*` are L and M; `ref_*` are slow reference versions |
| `gpu\tools\` | scripts used to develop the kernels. They need reference data that is not published |
| `asi\` | `opensr-amd.asi`, the plugin for the official OptiScaler, by TheAutomatic |
| `asi-legacy\` | `OpenSR.asi`, the older plugin |

## How a kernel gets to the GPU

This is the unusual part, and OpenRR and OpenFG do the same:

1. CMake compiles the GLSL to SPIR-V.
2. On the player's PC, a small Vulkan device compiles the SPIR-V with AMD's driver, and the runtime takes the finished machine code (an
   ELF file) from it.
3. AMD's D3D12 driver accepts that ELF (`CreateComputePipelineFromElf`), so a kernel with matrix instructions, which D3D12 does
   not offer, runs in the game's own command list.
4. Before the first use on a driver, a self-test checks the result. `selftest_mark.hpp` leaves a file while it runs: if the PC
   hangs twice there, this path is not tried again on that driver.
5. When it can't be used, `vkexec.cpp` runs the same kernels through Vulkan.

Buffers are reached by their GPU address, not by descriptors. The parameters of a kernel are root constants, written with `PC` in
`context.hpp`: **the order and the alignment must match the push constant block of the shader.**

## Common changes

**A kernel.** Change the `.comp`, build all three sets (RX 9000, RX 7000, RX 6000), and compare the output with the last release. If
the kernel has an ACO record, make the record again, or the driver compiles the kernel instead. The FP8 rule in the box below
applies.

**A new `nvngx_dlss.dll`.** If the networks are the same and only moved, `dll_find.cpp` finds them by their content and nothing needs to
change. If the log says it is "not a mapped version", the networks changed. Then somebody has to map the new file, and new
layers need new kernels.

**A new texture format.** Add a row in `fmt_x.hpp`. The validator can test it: `--fc`, `--fd`, `--fm` and `--fo`.

**An option.** Add a bit to `OsrCreateOptions` and keep the old behaviour when the host does not send it. Never change the order or the size
of what is already in a struct: hosts send its size, and older ones must keep working.

> **FP8:** never mix saturating and plain FP8 conversions in one kernel. AMD's compiler gets the rounding mode wrong and the image is
> damaged. The build runs `tools\fp8_mix_check.py` for this reason.

## Testing without a game

`osr_rt_validate` drives the DLL as a game does. It can make its own frames, so you need no capture:

```
osr_rt_validate --gen <folder> 1280 720 32
osr_rt_validate <folder> 1280 720 1920 1080 32 <folder>\jitter.txt <nvngx_dlss.dll> <output folder> --preset K
```

Run the same thing with the DLL of the last release and compare the output files byte by byte. A change that only makes it faster should
give the same bytes. If the bytes differ, know why.

Then try the options that copy what games do: `--drs` and `--down` (dynamic resolution), `--recreate`, `--pad`, `--states`, `--cycles`
(memory leaks), `--mvhi`, `--srgb`. The comment at the top of `runtime\validate\main.cpp` explains them. Run one GPU test at a time.

NVIDIA's real output is the only way to measure quality. It takes an RTX card and a capture of the same frames.

## Switches for finding problems

Environment variables, read when the feature is created:

| Variable | Effect |
|---|---|
| `OSR_VK_EXEC=1` | run through Vulkan in a D3D12 game |
| `OSR_ACO=0` | no machine code made in advance |
| `OSR_ELF_TRIM=0` | the driver's code without our edits |
| `OSR_DIRECT=0` | copy the game's textures instead of reading them in place |
| `OSR_VK_VIEWS=2` | the same, in Vulkan games |
| `OSR_VK_TWIN=0` | in Vulkan games, compile on the game's own device |
| `OSR_RRL_TEX=0` | L and M: the history in buffers instead of textures |
| `OPENNR_DRIVER_PATH=safe` | the slower path from the start, as on an unknown driver |

If one of them makes a problem go away, you know which part to read. `opensr.log`, beside the DLL, says which path was taken and why.

## Rules that came from real bugs

- Read the states of the textures from the host and leave them as they were. Unreal games sometimes declare one state and use another:
  the plugins correct that in `runtime\src\unreal_states.hpp`.
- The host creates and destroys the feature at any moment: at a change of resolution, preset or quality. The old one may still be on
  the GPU.
- AMD's Vulkan driver has a profile for some games, chosen by name, that makes our kernels several times slower. `vk_twin.cpp` is there
  for that.
- Measure at a fixed GPU clock, or alternate old and new many times. A difference under 0.03 ms is usually noise.
- Keep the code free of other people's ports. The README says what "clean room" means here.

Comments cite `docs/FASE*.md`. They were internal work notes in Portuguese and are not published.
