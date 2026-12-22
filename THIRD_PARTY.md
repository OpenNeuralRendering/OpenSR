# Third-party code

- `runtime/src/aco_pal.hpp`: adapted from DLSSNR-AMD's `nr_pal_binary.hpp` (mochizuki0323), MIT License. Full text in
  `runtime/THIRD_PARTY.md`. The ACO records shipped beside the kernels are machine code built from our SPIR-V by Mesa's
  ACO compiler (RADV, MIT); no Mesa source is in this repository.
- `runtime/src/split.cpp`, `runtime/src/split.hpp`: the command-list split of OpenRR (OpenNR-Denoiser
  `asi/src/rr_pe_d3d12split.*`), adapted from mochi / DLSSNR-AMD (mochizuki0323), MIT License. Same text in
  `runtime/THIRD_PARTY.md`.
- `asi/third_party/minhook/` and `asi-legacy/common/minhook/`: MinHook 1.3.4 (Tsuda Kageyu) with the Hacker
  Disassembler Engine (Vyacheslav Patkov), BSD 2-Clause. Full text in `asi/third_party/minhook/LICENSE.txt`; see also
  `asi-legacy/common/THIRD_PARTY.md`.
- Code from TheAutomatic's OpenSR fork, https://github.com/TheAutomatic/OpenSR (commits 848d52a, 0dbd906, f859e91,
  c64c436, 24b9925, b09b3b7): used under the MIT License by his written grant to OpenNR of 2026-12-04
  (`THEAUTOMATIC-PERMISSION.md`), Copyright (c) 2026 TheAutomatic. The commits that carry it name him as author or
  co-author. `asi/` is his opensr-amd.asi plugin (branch asi-plugin) as he has it, except `asi/src/osr_ngx_abi.hpp`,
  which is ours (his was in part transcribed from NVIDIA's NGX SDK headers), the MSVC build lines in `asi/CMakeLists.txt`
  and `asi/opensr-amd.def`. `runtime/src/path_u8.hpp` is his whole version (MIT; from OpenRR, adapted from DLSSNR-AMD,
  mochizuki0323).
- `asi/src/optiscaler_plugin.h`: OptiScaler's plugin API header (https://github.com/optiscaler/OptiScaler `plugin_sdk/`),
  MIT, Copyright (c) 2026 OptiScaler contributors; the notice is in the file.
- `asi/third_party/vulkan/`: the Khronos Vulkan headers, Apache-2.0 (notices in the files).
- `asi/lang/fonts/Noto-CJK-LICENSE.txt`: the licence of Noto Sans CJK (SIL Open Font License 1.1), which the menu can
  use for Chinese, Japanese and Korean; the font itself is not in git.
- vkd3d-proton (https://github.com/HansKristian-Work/vkd3d-proton, LGPL-2.1-or-later, the vkd3d-proton authors): the COM
  interface declarations in `runtime/src/vkexec.cpp` are transcribed from its `vkd3d_device_vkd3d_ext.idl`. LGPL-2.1 code may
  be used under the GPL (LGPL-2.1 section 3); the full text is at
  https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html. They stay under
  the LGPL: an MIT permission we give for this repository does not cover them.

These components keep their own licenses (MIT, BSD 2-Clause, Apache-2.0, OFL-1.1, LGPL-2.1-or-later), which are compatible with the GPLv3. Everything else in this
repository is GPL-3.0-or-later (`LICENSE`).

Tools that download other projects when they run (NVIDIA's DLSS SDK and NVAPI headers, MinHook) do not commit them;
their own licenses apply.
