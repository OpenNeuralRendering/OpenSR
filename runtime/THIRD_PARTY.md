# Third-party code in the runtime

- `src/aco_pal.hpp`: adapted from DLSSNR-AMD `windows/src/core/nr_pal_binary.hpp`
  (https://gitlab.com/mochizuki0323/DLSSNR-AMD), and `src/split.cpp` / `src/split.hpp`: OpenRR's command-list split
  (OpenNR-Denoiser `asi/src/rr_pe_d3d12split.*`), adapted from mochi / DLSSNR-AMD; MIT License:

```
MIT License

Copyright (c) 2026 mochizuki0323

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The ACO records (`aco/*.osra` beside the kernels) are machine code made from our SPIR-V by Mesa's ACO compiler
(RADV, MIT); no Mesa source is in this repository.

These components keep their own licenses, which are compatible with the GPLv3. The rest of the runtime is
GPL-3.0-or-later (`../LICENSE`).
