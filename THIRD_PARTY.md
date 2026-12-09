# Third-party code

- `runtime/src/aco_pal.hpp`: adapted from DLSSNR-AMD's `nr_pal_binary.hpp` (mochizuki0323), MIT License. Full text in
  `runtime/THIRD_PARTY.md`. The ACO records shipped beside the kernels are machine code built from our SPIR-V by Mesa's
  ACO compiler (RADV, MIT); no Mesa source is in this repository.
- `runtime/src/split.cpp`, `runtime/src/split.hpp`: the command-list split of OpenRR (OpenNR-Denoiser
  `asi/src/rr_pe_d3d12split.*`), adapted from mochi / DLSSNR-AMD (mochizuki0323), MIT License. Same text in
  `runtime/THIRD_PARTY.md`.
- `asi/common/minhook/`: MinHook 1.3.4 (Tsuda Kageyu) with the Hacker Disassembler Engine (Vyacheslav Patkov),
  BSD 2-Clause. Full text in `asi/common/minhook/LICENSE.txt`; see `asi/common/THIRD_PARTY.md`.
- Code from TheAutomatic's OpenSR fork, https://github.com/TheAutomatic/OpenSR (commits 848d52a, 0dbd906, f859e91,
  c64c436): used under the MIT License by his written grant to OpenNR of 2026-12-04 (`THEAUTOMATIC-PERMISSION.md`),
  Copyright (c) 2026 TheAutomatic. The commits that carry it name him as author or co-author. `runtime/src/path_u8.hpp`
  is MIT (from OpenRR, adapted from DLSSNR-AMD, mochizuki0323).

These components keep their own licenses (MIT, BSD 2-Clause), which are compatible with the GPLv3. Everything else in this
repository is GPL-3.0-or-later (`LICENSE`).

Tools that download other projects when they run (NVIDIA's DLSS SDK and NVAPI headers, MinHook) do not commit them;
their own licenses apply.
