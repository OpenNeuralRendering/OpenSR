// SPDX-License-Identifier: GPL-3.0-or-later
// Single elements of 16x16 wave32 fragments on other layouts than RDNA4's (lane l, h = l / 16). Adapted from OpenRR's
// onr_frag.glsl (OpenNR-Denoiser, same author). The kernels name elements in "row order": 8 values per lane, rows
// 8 h .. 8 h + 7 of column l % 16. On RDNA4 an accumulator and a B operand hold exactly that and an A operand its
// transpose, so the kernels copy element by element; with OSR_GFX11 or OSR_LDS_COPY they call these instead (#if OSR_FRAG),
// and without either nothing here is used (the RX 9000 SPIR-V stays what it was).
// RDNA3 / RDNA 3.5 (OSR_GFX11; OpenRR's rr_probe layout on two RX 7900 XTX): accumulator (f16 and f32) element j = row
// 2 j + h, column l % 16; A and B hold 16 elements per lane, the same in both lane halves: A element i = row l % 16,
// column i; B element i = row i, column l % 16. Whatever a lane lacks is in lane l ^ 16.
//   CPB(b, h)     f16 accumulator -> B operand of the same matrix
//   CPA(a, h)     f16 accumulator -> A operand of its transpose (on RDNA3 the same moves as CPB)
//   ROWS8(t, m)   f16 accumulator -> float16_t t[8] in row order
//   ROWS8F(t, m)  f32 accumulator -> float t[8] in row order
//   PUTB(b, t)    float16_t t[8] in row order -> B operand
//   PUTCF(m, t)   float t[8] in row order -> f32 accumulator
//   BTOA(a, b)    B operand -> A operand of its transpose (on RDNA3 the same registers)
//   FRAG_IDX(ix)  f32 accumulator ix with element (r, c) = 16 r + c, from the shared tile osr_ix (FRAG_IX: declared;
//                 FRAG_IX_FILL(tid, n) before a barrier): the row of element i is int(ix[i]) >> 4 on any layout
// OSR_LDS_COPY: all of it through a 16x16 tile per subgroup in shared memory of its own (FRAG_NSUB subgroups; none with
// FRAG_NO_SCRATCH), on any layout: the correctness reference of OSR_GFX11, runs on RDNA4 too. Every macro exchanges values
// across lanes: call it where the whole subgroup runs. MA / MB / MC / MH / RM / CM are the kernel's.
#if defined(OSR_GFX11) && defined(OSR_LDS_COPY)
#error "OSR_GFX11 or OSR_LDS_COPY, not both"
#endif
#if defined(OSR_GFX11) || defined(OSR_LDS_COPY)
#define OSR_FRAG 1
#else
#define OSR_FRAG 0
#endif

#if OSR_FRAG && defined(FRAG_IX)
shared float osr_ix[256];
#define FRAG_IX_FILL(tid, n) for (uint i_ = (tid); i_ < 256u; i_ += (n)) osr_ix[i_] = float(i_);
#define FRAG_IDX(ix) MC ix; coopMatLoad(ix, osr_ix, 0u, 16u, RM);
#endif

#if defined(OSR_LDS_COPY) && !defined(FRAG_NO_SCRATCH)
#ifndef FRAG_NSUB
#error "FRAG_NSUB: subgroups per workgroup"
#endif
shared float16_t osr_fh[256 * FRAG_NSUB];
shared float osr_ff[256 * FRAG_NSUB];
#define FRB (256u * gl_SubgroupID)
#define FSYNC() { subgroupMemoryBarrierShared(); subgroupBarrier(); }
#define FRE(i) (FRB + (8u * (gl_SubgroupInvocationID >> 4) + uint(i)) * 16u + (gl_SubgroupInvocationID & 15u))
#define LDS_T(m) { FSYNC(); coopMatStore(m, osr_fh, FRB, 16u, RM); FSYNC(); }
#define CPA(a, h) { MH h_ = h; LDS_T(h_) coopMatLoad(a, osr_fh, FRB, 16u, CM); FSYNC(); }
#define CPB(b, h) { MH h_ = h; LDS_T(h_) coopMatLoad(b, osr_fh, FRB, 16u, RM); FSYNC(); }
#define ROWS8(t, m) float16_t t[8]; { MH m_ = m; LDS_T(m_) for (int i_ = 0; i_ < 8; ++i_) t[i_] = osr_fh[FRE(i_)]; FSYNC(); }
#define ROWS8F(t, m) float t[8]; { MC m_ = m; FSYNC(); coopMatStore(m_, osr_ff, FRB, 16u, RM); FSYNC(); \
        for (int i_ = 0; i_ < 8; ++i_) t[i_] = osr_ff[FRE(i_)]; FSYNC(); }
#define PUTB(b, t) { FSYNC(); for (int i_ = 0; i_ < 8; ++i_) osr_fh[FRE(i_)] = t[i_]; FSYNC(); coopMatLoad(b, osr_fh, FRB, 16u, RM); FSYNC(); }
#define PUTCF(m, t) { FSYNC(); for (int i_ = 0; i_ < 8; ++i_) osr_ff[FRE(i_)] = t[i_]; FSYNC(); coopMatLoad(m, osr_ff, FRB, 16u, RM); FSYNC(); }
#define BTOA(a, b) { FSYNC(); coopMatStore(b, osr_fh, FRB, 16u, RM); FSYNC(); coopMatLoad(a, osr_fh, FRB, 16u, CM); FSYNC(); }
#elif defined(OSR_GFX11)
#define FRAG_HI ((gl_SubgroupInvocationID & 16u) != 0u)
#define X16(v) unpackFloat2x16(subgroupShuffleXor(packFloat2x16(v), 16u))
#define X16F(v) vec2(subgroupShuffleXor((v).x, 16u), subgroupShuffleXor((v).y, 16u))
// elements 2 k, 2 k + 1 are rows 4 k + h, 4 k + 2 + h; the other parity is lane l ^ 16's
#ifdef RRL_H8   // L / M h8 kernels: a 16-bit select per element (4 v_cndmask_b16 per pair instead of 2 v_cndmask_b32 + 3 v_mov_b16)
#define CPB(b, h) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        f16vec2 m_ = f16vec2(h[2 * k_], h[2 * k_ + 1]), o_ = X16(m_); \
        b[4 * k_] = FRAG_HI ? o_.x : m_.x; b[4 * k_ + 1] = FRAG_HI ? m_.x : o_.x; \
        b[4 * k_ + 2] = FRAG_HI ? o_.y : m_.y; b[4 * k_ + 3] = FRAG_HI ? m_.y : o_.y; } }
#else
#define CPB(b, h) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        f16vec2 m_ = f16vec2(h[2 * k_], h[2 * k_ + 1]), o_ = X16(m_); \
        f16vec2 ev_ = FRAG_HI ? o_ : m_, od_ = FRAG_HI ? m_ : o_; \
        b[4 * k_] = ev_.x, b[4 * k_ + 1] = od_.x, b[4 * k_ + 2] = ev_.y, b[4 * k_ + 3] = od_.y; } }
#endif
#define CPA(a, h) CPB(a, h)
#define BTOA(a, b) { [[unroll]] for (int i_ = 0; i_ < 16; ++i_) a[i_] = b[i_]; }
// half 0 keeps its rows 0, 2 .. 6 (elements 0..3) and takes rows 1 .. 7 from half 1's elements 0..3; half 1 keeps rows
// 9 .. 15 (elements 4..7) and takes rows 8 .. 14 from half 0's elements 4..7
#define ROWS8_(T2, XS, t, m_) [[unroll]] for (int q_ = 0; q_ < 2; ++q_) { \
        T2 lo_ = T2(m_[2 * q_], m_[2 * q_ + 1]), up_ = T2(m_[4 + 2 * q_], m_[5 + 2 * q_]); \
        T2 r_ = XS(FRAG_HI ? lo_ : up_), kp_ = FRAG_HI ? up_ : lo_; \
        T2 ev_ = FRAG_HI ? r_ : kp_, od_ = FRAG_HI ? kp_ : r_; \
        t[4 * q_] = ev_.x, t[4 * q_ + 1] = od_.x, t[4 * q_ + 2] = ev_.y, t[4 * q_ + 3] = od_.y; }
#define ROWS8(t, m) float16_t t[8]; { MH m_ = m; ROWS8_(f16vec2, X16, t, m_) }
#define ROWS8F(t, m) float t[8]; { MC m_ = m; ROWS8_(vec2, X16F, t, m_) }
// rows 0..7 from half 0, 8..15 from half 1
#define PUTB(b, t) { [[unroll]] for (int q_ = 0; q_ < 4; ++q_) { \
        f16vec2 m_ = f16vec2(t[2 * q_], t[2 * q_ + 1]), o_ = X16(m_); \
        f16vec2 lo_ = FRAG_HI ? o_ : m_, up_ = FRAG_HI ? m_ : o_; \
        b[2 * q_] = lo_.x, b[2 * q_ + 1] = lo_.y, b[8 + 2 * q_] = up_.x, b[9 + 2 * q_] = up_.y; } }
// element k (row 2 k + h): half 0 keeps rows 0 .. 6 (its t[2 k]) and takes rows 8 .. 14 from half 1's t[2 k]; half 1 takes
// rows 1 .. 7 from half 0's t[2 k + 1] and keeps rows 9 .. 15 (its t[2 k + 1])
#define PUTCF(m, t) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        float s_ = FRAG_HI ? t[2 * k_] : t[2 * k_ + 1], r_ = subgroupShuffleXor(s_, 16u); \
        m[k_] = FRAG_HI ? r_ : t[2 * k_]; m[4 + k_] = FRAG_HI ? t[2 * k_ + 1] : r_; } }
#endif
