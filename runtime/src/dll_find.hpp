// SPDX-License-Identifier: GPL-3.0-or-later
// The weights of nvngx_dlss.dll 310.9.16 in a build of that version laid out differently from the mapped one (its
// sections of another size, the tensors at other offsets): found by their content (dll_find.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace osr {

constexpr uint64_t kNotFound = ~0ull;

// file offsets, one per entry of k_tensors.inc (k), rrl_tensors.inc (l, m) and the noise LUT; kNotFound where the file
// does not hold that item
struct Located {
    std::vector<uint64_t> k, l, m;
    uint64_t lut = kNotFound;
    std::string how;   // how long the search took, or that the places came from the cache
};

std::vector<uint8_t> read_dll(const std::wstring& path);   // the whole file, one ReadFile
// kept for the process and on disk (<cache>\dlss-map, none when cache is empty) by size, write time and the file's ends
Located locate_weights(const std::wstring& path, const std::vector<uint8_t>& file, const std::wstring& cache);
// "<what> not found" message for the items of one group, or "" when all are there
std::string missing_items(const std::vector<uint64_t>& at, const char* group, std::string (*name)(size_t));

}  // namespace osr
