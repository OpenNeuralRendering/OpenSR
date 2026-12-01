// SPDX-License-Identifier: GPL-3.0-or-later
// Filtered texture reads of the RRLite kernels, done in software over buffers (the D3D12 path has no texture
// objects over buffers; OpenRR FASE10 section 3). Every filtered history read (DownsampledHistory 10:10:10:2,
// HiddenHistory SNORM8, PrevMvec RG16F, InternalHistory RGBA16F through the 5-tap Catmull-Rom) goes through here.
//
// RRL_BL_MODEL 1 (default): the Blackwell bilinear filter as the numprobe v1.3 texture probes measured it on the
// RTX 5060 Ti (tex.level / tex.base, normalized coordinates, clamp; bit for bit on every f16, UNORM8 and 10:10:10:2
// probe, SNORM8 ~95%):
//   coordinates  u truncated to 21 fraction bits (floor(u 2^21)), texel space x = u size - 0.5 exact, weight
//                k = round-half-up(frac(x) 256) in 0..256
//   weights      w11 = round-half-up(kx ky / 256), w10 = kx - w11, w01 = ky - w11, w00 = 256 - kx - ky + w11
//   f16 texels   per channel, each texel with a non-zero weight truncated (toward zero) to 15 significant bits of the
//                largest of them (grid 2^(e - 14)), the weighted sum exact, the result rounded to f16, ties away
//   10:10:10:2   each channel widened to 16 bits by bit replication, sum of E w, (+128) >> 8, then q / 65535
//   SNORM8       sum of t w (t in -128..127, -128 as is), q = floor((z 32767 + 14224) / 32512), then q / 32767 (-1 at most;
//                fits every sweep probe; random texels ~97%, the rest within one code)
// RRL_BL_MODEL 0: the earlier guess (8 fraction bits, rounded fraction of u size - 0.5, separable f32 lerp; RRL_BL_FRAC).
#ifndef RRL_BL_MODEL
#define RRL_BL_MODEL 1
#endif
#ifndef RRL_BL_FRAC
#define RRL_BL_FRAC 8
#endif

struct RrlBl {
    ivec2 i0;      // top-left texel (may be outside: the caller clamps or zeroes)
    vec2 f;        // weights of the right / bottom texel (k / 256 with the measured model)
    ivec2 k;       // the same as integers 0..256
};

RrlBl rrl_bl_setup(vec2 uv, ivec2 size) {
    RrlBl b;
#if RRL_BL_MODEL
    // floor(u 2^21) is exact in f32; X size - 2^20 in 32-bit pieces: X = Xh 2^11 + Xl, B = Xl size - 2^20 =
    // Bh 2^11 + Bl, X size - 2^20 = (Xh size + Bh) 2^11 + Bl (|u| < 2, sizes up to 8192)
    const ivec2 X = ivec2(floor(clamp(uv, vec2(-2.0), vec2(2.0)) * 2097152.0));
    const ivec2 B = (X & 2047) * size - (1 << 20);
    const ivec2 A = (X >> 11) * size + (B >> 11);
    b.i0 = A >> 10;
    b.k = ((((A & 1023) << 11) | (B & 2047)) + 4096) >> 13;
    b.f = vec2(b.k) * (1.0 / 256.0);
#else
    vec2 x = uv * vec2(size) - 0.5;
    vec2 x0 = floor(x);
    b.i0 = ivec2(x0);
    vec2 fr = x - x0;
#if RRL_BL_FRAC > 0
    const float S = float(1 << RRL_BL_FRAC);
    fr = roundEven(fr * S) / S;
#endif
    b.f = fr;
    b.k = ivec2(fr * 256.0);
#endif
    return b;
}

// integer weights of the four texels (00, 10, 01, 11), summing to 256
ivec4 rrl_bl_w(RrlBl b) {
    const int w11 = (b.k.x * b.k.y + 128) >> 8;
    return ivec4(256 - b.k.x - b.k.y + w11, b.k.x - w11, b.k.y - w11, w11);
}

// The four channels of an f16 texture at once; the texels are f16 values (finite). Taps of weight 0 are left out
// (also of the largest magnitude); every step below is exact in f32 up to the final rounding: |t| 2^(14 - e) < 2^15
// truncated, products with the weights < 2^23, their sum < 2^24, then scaled by a power of two
vec4 rrl_bl_f16(ivec4 W, vec4 t00, vec4 t10, vec4 t01, vec4 t11) {
    t00 = W.x > 0 ? t00 : vec4(0.0), t10 = W.y > 0 ? t10 : vec4(0.0);
    t01 = W.z > 0 ? t01 : vec4(0.0), t11 = W.w > 0 ? t11 : vec4(0.0);
    const vec4 m = max(max(abs(t00), abs(t10)), max(abs(t01), abs(t11)));
    const ivec4 eb = max((floatBitsToInt(m) >> 23) & 255, 127 - 24);                  // biased exponent (0 -> any)
    const vec4 up = intBitsToFloat((2 * 127 + 14 - eb) << 23);                        // 2^(14 - e)
    const vec4 dn = intBitsToFloat((eb - 22) << 23);                                  // 2^(e - 22)
    const vec4 acc = trunc(t00 * up) * float(W.x) + trunc(t10 * up) * float(W.y) + trunc(t01 * up) * float(W.z) +
                     trunc(t11 * up) * float(W.w);
    const vec4 v = acc * dn;
    const vec4 av = abs(v);
    // f16 with ties away from zero: the magnitude's f32 bits rounded at bit 13 (normal f16), 2^-24 steps below 2^-14
    const vec4 rn = uintBitsToFloat((floatBitsToUint(av) + 0x1000u) & ~0x1FFFu);
    const vec4 rs = floor(av * 16777216.0 + 0.5) * (1.0 / 16777216.0);
    return mix(rs, rn, greaterThanEqual(av, vec4(1.0 / 16384.0))) * sign(v);
}

// the same when one axis has weight 0 / 256: two texels, weights 256 - k and k (rrl_bl_f16 with the others at 0)
vec4 rrl_bl_f16_2(int k, vec4 t0, vec4 t1) {
    t0 = k < 256 ? t0 : vec4(0.0), t1 = k > 0 ? t1 : vec4(0.0);
    const vec4 m = max(abs(t0), abs(t1));
    const ivec4 eb = max((floatBitsToInt(m) >> 23) & 255, 127 - 24);
    const vec4 up = intBitsToFloat((2 * 127 + 14 - eb) << 23);
    const vec4 v = (trunc(t0 * up) * float(256 - k) + trunc(t1 * up) * float(k)) * intBitsToFloat((eb - 22) << 23);
    const vec4 av = abs(v);
    const vec4 rn = uintBitsToFloat((floatBitsToUint(av) + 0x1000u) & ~0x1FFFu);
    const vec4 rs = floor(av * 16777216.0 + 0.5) * (1.0 / 16777216.0);
    return mix(rs, rn, greaterThanEqual(av, vec4(1.0 / 16384.0))) * sign(v);
}

vec4 rrl_bl_mix(RrlBl b, vec4 t00, vec4 t10, vec4 t01, vec4 t11) {
#if RRL_BL_MODEL
    return rrl_bl_f16(rrl_bl_w(b), t00, t10, t01, t11);
#else
    return (t00 * (1.0 - b.f.x) + t10 * b.f.x) * (1.0 - b.f.y) + (t01 * (1.0 - b.f.x) + t11 * b.f.x) * b.f.y;
#endif
}

// clamp-addressed texel index
ivec2 rrl_clampi(ivec2 p, ivec2 size) { return clamp(p, ivec2(0), size - 1); }
bool rrl_inside(ivec2 p, ivec2 size) { return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, size)); }

// The generic filtered fetch of an f16 texture: FETCH(p) is a vec4 texel read at a valid index. border = true reads
// zeros outside the image (else clamp).
#define RRL_BILINEAR(OUT, FETCH, UV, SIZE, BORDER)                                                                  \
    {                                                                                                               \
        RrlBl b_ = rrl_bl_setup(UV, SIZE);                                                                          \
        vec4 t_[4];                                                                                                 \
        for (int k_ = 0; k_ < 4; ++k_) {                                                                            \
            ivec2 q_ = b_.i0 + ivec2(k_ & 1, k_ >> 1);                                                              \
            t_[k_] = (BORDER && !rrl_inside(q_, SIZE)) ? vec4(0.0) : FETCH(rrl_clampi(q_, SIZE));                   \
        }                                                                                                           \
        OUT = rrl_bl_mix(b_, t_[0], t_[1], t_[2], t_[3]);                                                           \
    }

#if RRL_BL_MODEL
// 10:10:10:2 (DownsampledHistory): RAW(p) is the packed texel; rgb filtered, alpha 0. DIV(a, b) is the kernel's
// correctly rounded division (div_rn)
#define RRL_BILINEAR_U10(OUT, RAW, UV, SIZE, DIV)                                                                   \
    {                                                                                                               \
        RrlBl b_ = rrl_bl_setup(UV, SIZE);                                                                          \
        const ivec4 W_ = rrl_bl_w(b_);                                                                              \
        uint r_[4];                                                                                                 \
        for (int k_ = 0; k_ < 4; ++k_) r_[k_] = RAW(rrl_clampi(b_.i0 + ivec2(k_ & 1, k_ >> 1), SIZE));             \
        OUT = vec4(0.0);                                                                                            \
        for (int c_ = 0; c_ < 3; ++c_) {                                                                            \
            int a_ = 0;                                                                                             \
            for (int k_ = 0; k_ < 4; ++k_) {                                                                        \
                const uint t_ = (r_[k_] >> (10 * c_)) & 1023u;                                                      \
                a_ += int((t_ << 6) | (t_ >> 4)) * W_[k_];                                                          \
            }                                                                                                       \
            OUT[c_] = DIV(float((a_ + 128) >> 8), 65535.0);                                                         \
        }                                                                                                           \
    }
// SNORM8 x4 (HiddenHistory): RAW(p) is the packed texel
#define RRL_BILINEAR_S8(OUT, RAW, UV, SIZE, DIV)                                                                    \
    {                                                                                                               \
        RrlBl b_ = rrl_bl_setup(UV, SIZE);                                                                          \
        const ivec4 W_ = rrl_bl_w(b_);                                                                              \
        uint r_[4];                                                                                                 \
        for (int k_ = 0; k_ < 4; ++k_) r_[k_] = RAW(rrl_clampi(b_.i0 + ivec2(k_ & 1, k_ >> 1), SIZE));             \
        for (int c_ = 0; c_ < 4; ++c_) {                                                                            \
            int z_ = 0;                                                                                             \
            for (int k_ = 0; k_ < 4; ++k_) z_ += (int(r_[k_] << (24 - 8 * c_)) >> 24) * W_[k_];                \
            const int n_ = z_ * 32767 + 14224;                                                                      \
            const int q_ = n_ >= 0 ? n_ / 32512 : -((32511 - n_) / 32512);                                     \
            OUT[c_] = max(DIV(float(q_), 32767.0), -1.0);                                                           \
        }                                                                                                           \
    }
#endif
