// SPDX-License-Identifier: GPL-3.0-or-later
// Preset K weights from the player's nvngx_dlss.dll and the blob the network kernels read
// (gpu/tools/net_fast.py build_blob), plus the output kernel's filter table (tools/pwin_lut_ref.py).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace osr {

struct Blob {
    std::vector<uint8_t> bytes;
    std::map<std::string, uint32_t> off;   // "enc2.qkv" -> byte offset
    bool by_content = false;               // found in another build of 310.9.16 (dll_find.cpp)
    uint32_t at(const std::string& k) const;
};

// throws std::runtime_error (unknown DLL version, bad data)
// cache: folder for the places of the weights in another build of 310.9.16 (dll_find.hpp), empty for none
void load_k_blob(const std::wstring& dlss_dll, Blob& out, std::string& log, const std::wstring& cache = L"");

// 16 rows x 2048 entries x 8 halves (row = 2 * scale bin + (lite ? 1 : 0))
std::vector<uint16_t> filter_table();
int filter_row(int rw, int rh, int ow, int oh);

uint16_t f16_rne(double x);

}  // namespace osr
