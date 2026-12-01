// SPDX-License-Identifier: GPL-3.0-or-later
// Runtime for the GLSL that gpu/tools/ptx2glsl.py writes (harness only, docs/FASE3-K-GPU.md).
// Memory through buffer references at device addresses; textures and surfaces are buffers described by a resource
// table and sampled in software with the PTX interpreter's rules (ref-impl/ptxemu.py: clamp addressing, bilinear
// with 8-bit fractional weights rounded to nearest, lerp form), so the GPU run can be compared with the interpreter.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_basic : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer R32 { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer R16 { uint16_t v; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer R128 { uvec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer R32A { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32A { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16A { float16_t v[]; };

// one resource: data at addr, w x h texels of ch channels, fmt 0 = f32, 1 = f16; flags bit0 linear, bit1 normalized
struct Res { uint64_t addr; int w; int h; int fmt; int ch; int flags; int pad; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer ResTab { Res r[]; };

layout(push_constant) uniform PC { uint64_t params; uint64_t restab; } pc;

shared uint smem[(PTX_SHARED_BYTES + 3) / 4];
uint lmem[(PTX_LOCAL_BYTES + 3) / 4];

uint sm_ld32(uint a) { return smem[a >> 2]; }
uint sm_ld16(uint a) { return (smem[a >> 2] >> ((a & 2u) * 8u)) & 0xFFFFu; }
void sm_st32(uint a, uint v) { smem[a >> 2] = v; }
uint lm_ld32(uint a) { return lmem[a >> 2]; }
void lm_st32(uint a, uint v) { lmem[a >> 2] = v; }

uint g_ld32(uint64_t a) { return R32(a).v; }
uint g_ld16(uint64_t a) { return (R32(a & ~uint64_t(3)).v >> (uint(a & uint64_t(2)) * 8u)) & 0xFFFFu; }
uint g_ld8(uint64_t a) { return (R32(a & ~uint64_t(3)).v >> (uint(a & uint64_t(3)) * 8u)) & 0xFFu; }
uint64_t g_ld64(uint64_t a) { return uint64_t(R32(a).v) | (uint64_t(R32(a + 4).v) << 32); }
uvec4 g_ld128(uint64_t a) { return R128(a).v; }
void g_st16(uint64_t a, uint v) { R16(a).v = uint16_t(v); }
void g_st32(uint64_t a, uint v) { R32(a).v = v; }

float h2f(uint b) { return float(uint16BitsToFloat16(uint16_t(b & 0xFFFFu))); }
uint f2h(float x) { return uint(float16BitsToUint16(float16_t(x))); }
vec2 h2f2(uint b) { return vec2(h2f(b), h2f(b >> 16)); }
uint f2h2(vec2 v) { return f2h(v.x) | (f2h(v.y) << 16); }
// rcp / div as the interpreter: correctly rounded reciprocal (one FMA Newton step on the hardware estimate), and
// div.approx = a * rcp(b). PTX_EXACT also makes rsqrt correctly rounded (validation only).
float rcp_(float x) {
    float r = 1.0 / x;
    if (isinf(r) || r == 0.0 || isnan(r)) return r;
    float e = fma(-x, r, 1.0);
    return fma(r, e, r);
}
float div_(float a, float b) { return a * rcp_(b); }
#ifdef PTX_EXACT
float sqrt_rn(float x) {
    float s = sqrt(x);
    if (!(x > 0.0) || isinf(x)) return s;
    float lo = uintBitsToFloat(floatBitsToUint(s) - 1u), hi = uintBitsToFloat(floatBitsToUint(s) + 1u);
    float best = s, err = abs(fma(s, s, -x));
    if (abs(fma(lo, lo, -x)) < err) { best = lo; err = abs(fma(lo, lo, -x)); }
    if (abs(fma(hi, hi, -x)) < err) best = hi;
    return best;
}
float rsq_(float x) { return rcp_(sqrt_rn(x)); }
#else
float rsq_(float x) { return inversesqrt(x); }
#endif
float sat(float x) { return isnan(x) ? 0.0 : clamp(x, 0.0, 1.0); }
vec2 sat2(vec2 x) { return vec2(sat(x.x), sat(x.y)); }
uint set_gt_f16x2(uint a, uint b) {
    vec2 x = h2f2(a), y = h2f2(b);
    return (x.x > y.x ? 0xFFFFu : 0u) | (x.y > y.y ? 0xFFFF0000u : 0u);
}
int sx16(uint v) { return int(v << 16) >> 16; }
uint f2s32(float x) {
    if (isnan(x)) return 0u;
    return uint(int(clamp(x, -2147483648.0, 2147483520.0)));
}
float add_rz(float a, float b) {
    double d = double(a) + double(b);
    float f = float(d);
    if (abs(double(f)) > abs(d)) f = uintBitsToFloat(floatBitsToUint(f) - 1u);
    return f;
}
uint shl32(uint a, uint s) { return s >= 32u ? 0u : a << s; }
uint shr_u32(uint a, uint s) { return s >= 32u ? 0u : a >> s; }
uint shr_s32(uint a, uint s) { return uint(int(a) >> min(s, 31u)); }
uint bfi32(uint a, uint b, uint pos, uint len) {
    pos &= 0xFFu; len &= 0xFFu;
    if (len == 0u || pos >= 32u) return b;
    len = min(len, 32u - pos);
    uint m = (len == 32u ? 0xFFFFFFFFu : ((1u << len) - 1u)) << pos;
    return (b & ~m) | ((a << pos) & m);
}

Res res_get(uint h) { return ResTab(pc.restab).r[h]; }

vec4 res_read(Res t, int x, int y) {
    x = clamp(x, 0, t.w - 1);
    y = clamp(y, 0, t.h - 1);
    uint i = uint(y * t.w + x) * uint(t.ch);
    vec4 v = vec4(0);
    if (t.fmt == 0) {
        F32A p = F32A(t.addr);
        for (int c = 0; c < t.ch && c < 4; ++c) v[c] = p.v[i + c];
    } else {
        F16A p = F16A(t.addr);
        for (int c = 0; c < t.ch && c < 4; ++c) v[c] = float(p.v[i + c]);
    }
    return v;
}

vec4 tex_fetch(uint h, int x, int y) { return res_read(res_get(h), x, y); }

vec4 tex_sample(uint h, float u, float v) {
    Res t = res_get(h);
    if ((t.flags & 2) != 0) { u *= float(t.w); v *= float(t.h); }
    if ((t.flags & 1) == 0) return res_read(t, int(floor(u)), int(floor(v)));
    float x = u - 0.5, y = v - 0.5;
    float x0 = floor(x), y0 = floor(y);
    float fx = roundEven((x - x0) * 256.0) / 256.0, fy = roundEven((y - y0) * 256.0) / 256.0;
    int ix = int(x0), iy = int(y0);
    vec4 a = res_read(t, ix, iy), b = res_read(t, ix + 1, iy), c = res_read(t, ix, iy + 1), d = res_read(t, ix + 1, iy + 1);
#ifdef PTX_EXACT
    dvec4 r = (dvec4(a) * (1.0LF - fx) + dvec4(b) * fx) * (1.0LF - fy) + (dvec4(c) * (1.0LF - fx) + dvec4(d) * fx) * fy;
    return vec4(r);
#else
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
#endif
}

// D3D gather order (x0,y1), (x1,y1), (x1,y0), (x0,y0)
vec4 tex_gather(uint h, float u, float v, int comp) {
    Res t = res_get(h);
    if ((t.flags & 2) != 0) { u *= float(t.w); v *= float(t.h); }
    int x0 = int(floor(u - 0.5)), y0 = int(floor(v - 0.5));
    return vec4(res_read(t, x0, y0 + 1)[comp], res_read(t, x0 + 1, y0 + 1)[comp], res_read(t, x0 + 1, y0)[comp],
                res_read(t, x0, y0)[comp]);
}

void surf_store(uint h, int x, int y, vec4 v) {
    Res t = res_get(h);
    if (x < 0 || y < 0 || x >= t.w || y >= t.h) return;
    uint i = uint(y * t.w + x) * uint(t.ch);
    if (t.fmt == 0) {
        F32A p = F32A(t.addr);
        for (int c = 0; c < t.ch && c < 4; ++c) p.v[i + c] = v[c];
    } else {
        F16A p = F16A(t.addr);
        for (int c = 0; c < t.ch && c < 4; ++c) p.v[i + c] = float16_t(v[c]);
    }
}

// raw 32-bit store with a byte x coordinate (sust.b): only f16 surfaces (two halves)
void surf_store_raw32(uint h, int xb, int y, uint v) {
    Res t = res_get(h);
    int row = t.w * t.ch * 2;
    if (y < 0 || y >= t.h) return;
    for (int k = 0; k < 2; ++k) {
        int b = xb + 2 * k;
        if (b >= 0 && b < row) R16(t.addr + uint64_t(y * row + b)).v = uint16_t((v >> (16 * k)) & 0xFFFFu);
    }
}
