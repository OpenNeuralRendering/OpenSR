# Third-party code

- `runtime/src/aco_pal.hpp`: adapted from DLSSNR-AMD's `nr_pal_binary.hpp` (mochizuki0323), MIT License. Full text in
  `runtime/THIRD_PARTY.md`. The ACO records shipped beside the kernels are machine code built from our SPIR-V by Mesa's
  ACO compiler (RADV, MIT); no Mesa source is in this repository.
- `asi/common/minhook/`: MinHook 1.3.4 (Tsuda Kageyu) with the Hacker Disassembler Engine (Vyacheslav Patkov),
  BSD 2-Clause. Full text in `asi/common/minhook/LICENSE.txt`; see `asi/common/THIRD_PARTY.md`.

These components keep their own licenses (MIT, BSD 2-Clause), which are compatible with the GPLv3. Everything else in this
repository is GPL-3.0-or-later (`LICENSE`).

Tools that download other projects when they run (NVIDIA's DLSS SDK and NVAPI headers, MinHook) do not commit them;
their own licenses apply.
