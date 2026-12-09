// SPDX-License-Identifier: MIT
// Ported from OpenRR (asi/src/rr_path_u8.hpp + asi/src/rr_path_win.hpp), adapted from DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
// From TheAutomatic's OpenSR fork (https://github.com/TheAutomatic/OpenSR, commit 848d52a), trimmed to what the runtime uses:
// the runtime's std::string paths are UTF-8, so a folder outside the ANSI code page (accents, CJK) still opens.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <filesystem>
#include <string>

namespace osr::u8 {

// UTF-8 -> UTF-16
inline std::wstring wide(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(size_t(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}
inline std::wstring wide(const std::string& s) { return wide(s.c_str()); }

// UTF-16 -> UTF-8
inline std::string narrow(const wchar_t* w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
inline std::string narrow(const std::wstring& w) { return narrow(w.c_str()); }

inline std::filesystem::path path(const std::string& s) { return std::filesystem::path(wide(s)); }
inline std::string text(const std::filesystem::path& p) { return narrow(p.wstring()); }

inline BOOL attributes_ex(const std::string& p, WIN32_FILE_ATTRIBUTE_DATA* d) {
    return GetFileAttributesExW(wide(p).c_str(), GetFileExInfoStandard, d);
}

}  // namespace osr::u8
