// SPDX-License-Identifier: GPL-3.0-or-later
// The L head (rrlite_dec0_4x4 tail, preset L) for one render pixel from dec0 block output channels 0..12: Aniso,
// Ajab, Mvec, Hidden as the RTX formatted surface stores. Used by rrl_head.comp (FOLDED 0) and by the L dec0 block
// itself (rrl_block_c32.comp HEADFUSE: the head in the block's epilogue, no dec0 tensor). Numerics: rrl_head.comp.
#ifndef RRL_HEAD_L_GLSL
#define RRL_HEAD_L_GLSL
#define NLOG2E uintBitsToFloat(0xBFB8AA3Bu)
#define LOG2E uintBitsToFloat(0x3FB8AA3Bu)
#define TLOG2E uintBitsToFloat(0x4038AA3Bu)

float sig16(float x) {            // div.approx(1, 1 + ex2(x * -log2 e)), rounded to f16
    precise float e = exp2(x * NLOG2E);
    precise float d = e + 1.0;
    return float(float16_t(1.0 / d));
}

float tanh32(float t) {           // the PTX expansion of tanhf (f32)
    float a = abs(t);
    precise float big;
    {
        precise float e = exp2(a * TLOG2E);
        precise float r = 1.0 / (e + 1.0);
        big = a >= uintBitsToFloat(0x41102CB4u) ? 1.0 : fma(r, -2.0, 1.0);
        big = uintBitsToFloat(floatBitsToUint(big) | (floatBitsToUint(t) & 0x80000000u));
    }
    precise float t2 = t * t;
    precise float q = fma(uintBitsToFloat(0x3C80F082u), t2, uintBitsToFloat(0xBD563CAEu));
    q = fma(q, t2, uintBitsToFloat(0x3E085941u));
    q = fma(q, t2, uintBitsToFloat(0xBEAAA9EDu));
    q = fma(q, t2, 0.0);
    precise float small = fma(q, t, t);
    return a >= uintBitsToFloat(0x3F19999Au) ? big : small;
}

void rrl_head_l(float16_t c[13], uint pix, float k_scale, float k_tanh, uint64_t aniso, uint64_t ajab, uint64_t mvec, uint64_t hid_cur) {
    const int CA0 = 0, CA1 = 1, CA2 = 6, CM0 = 7, CAN = 10;
    {
        float u = float(float16_t(clamp(float(c[CAN]), -20.0, 20.0)));
        float v = float(float16_t(clamp(float(c[CAN + 1]), -20.0, 20.0)));
        precise float A = k_scale * sig16(u);
        precise float B = k_scale * sig16(v);
        precise float AB = A * B;
        precise float t = float(c[CAN + 2]) * k_tanh;
        precise float z = AB * tanh32(t);
        precise float A2 = A * A;
        precise float B2 = B * B;
        RF16x4(aniso).v[pix] = f16vec4(h_rz(A2), h_rz(B2), h_rz(z), float16_t(0.0));
    }
    {
        float g0 = sig16(float(c[CA0])), g1 = sig16(float(c[CA1])), g2 = sig16(float(c[CA2]));
        RU32(ajab).v[pix] = unorm8_rtx(g0) | (unorm8_rtx(g1) << 8) | (unorm8_rtx(g2) << 16);
    }
    {
        float a = float(c[CM0]), b = float(c[CM0 + 1]), d = float(c[CM0 + 2]);
        float m = max(max(a, b), d);
        precise float ea = exp2((a - m) * LOG2E);
        precise float eb = exp2((b - m) * LOG2E);
        precise float ed = exp2((d - m) * LOG2E);
        precise float s = ed + (ea + eb);
        precise float r = 1.0 / s;
        precise float pa = ea * r;
        precise float pb = eb * r;
        precise float pd = ed * r;
        RU32(mvec).v[pix] = unorm8_rtx(pa) | (unorm8_rtx(pb) << 8) | (unorm8_rtx(pd) << 16);
    }
    uint hw = 0u;
    for (int k = 0; k < 4; ++k) hw |= (uint(snorm8_rtx(tanh32(float(c[2 + k])))) & 255u) << (8 * k);
    RU32(hid_cur).v[pix] = hw;
}
#endif
