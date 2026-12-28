// SPDX-License-Identifier: GPL-3.0-or-later
// The states Unreal games leave the DLSS inputs in, for the plugins: OptiScaler does not tell them its own per-game ones.
#pragma once
#include <windows.h>
#include <d3d12.h>

namespace osr::unreal {

// The games whose colour (and motion vectors) OptiScaler's misc/GameConfigs.cpp keeps in NON_PIXEL_SHADER_RESOURCE
inline bool readable(const wchar_t* exe, bool motion) {
    for (const wchar_t* p : {L"returnal", L"hellbladegame", L"outriders", L"medium", L"sackboy", L"pumpkinjack", L"dungeonhaven",
                             L"pal7", L"avowed"}) {
        const size_t n = wcslen(p);
        if (_wcsnicmp(exe, p, n) == 0 && (_wcsicmp(exe + n, L"-win64-shipping.exe") == 0 || _wcsicmp(exe + n, L"-wingdk-shipping.exe") == 0))
            return !motion || wcscmp(p, L"avowed") != 0;
    }
    return _wcsicmp(exe, L"observersystemredux.exe") == 0;
}

// Colour: a render target. Motion vectors: a UAV. A texture made without the flag for that state cannot be in it, and a
// barrier that says so makes the game's Close fail with E_INVALIDARG.
inline D3D12_RESOURCE_STATES state(ID3D12Resource* r, bool motion) {
    wchar_t path[MAX_PATH * 2] = {};
    GetModuleFileNameW(nullptr, path, MAX_PATH * 2);
    const wchar_t* exe = wcsrchr(path, L'\\');
    const auto flag = motion ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if (!r || !(r->GetDesc().Flags & flag) || (exe && readable(exe + 1, motion))) return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    return motion ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_RENDER_TARGET;
}

}  // namespace osr::unreal
