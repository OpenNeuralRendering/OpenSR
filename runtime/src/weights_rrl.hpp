// SPDX-License-Identifier: GPL-3.0-or-later
// Presets L and M (RRLite): weight blob of the kernels (layout: gpu/tools/rrl_blob.py), head scalars, noise LUT.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace osr {

struct RrlBlob {
    std::vector<uint8_t> bytes;
    std::map<std::string, uint32_t> off;   // "enc1.g1" -> byte offset
    std::vector<uint16_t> noise;           // enc0 blue-noise LUT, 8 x 256
    float k_scale = 0, k_tanh = 0, gate = 0;
    bool by_content = false;               // found in another build of 310.9.16 (dll_find.cpp)
    uint32_t at(const std::string& k) const;
};

// preset 1 = L, 2 = M; throws std::runtime_error (unknown DLL version, bad data)
void load_rrl_blob(const std::wstring& dlss_dll, uint32_t preset, RrlBlob& out, std::string& log, const std::wstring& cache = L"");

}  // namespace osr
