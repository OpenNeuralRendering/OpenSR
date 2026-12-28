// SPDX-License-Identifier: GPL-3.0-or-later
// One step (32 of the 128 hidden, from j0) of the MLP of rrl_block_c32x.comp, on xw / bw with st in scope
    MBB hw[2 * NW];
#ifdef RRL_H8
    MC rbs[2];
    [[unroll]] for (int nt = 0; nt < 2; ++nt) GLD(rbs[nt], WFR, st + O_B1 + j0 + 16 * nt, 0, CM);
    subgroupMemoryBarrierBuffer();
#endif
    [[unroll]] for (int nt = 0; nt < 2; ++nt) {
#ifdef RRL_H8
        MC rb = rbs[nt];
#else
        MC rb;
        LDF(rb, st + O_B1 + j0 + 16 * nt, 0)
#endif
        MAA a0, a1;
        ld2a(WS8, O_W1 + (j0 + 16 * nt) * C, C, a0, a1);
        [[unroll]] for (int n = 0; n < NW; ++n) {
            MC r = rb;
            r = coopMatMulAdd(a0, bw[2 * n], r);
            r = coopMatMulAdd(a1, bw[2 * n + 1], r);
#ifdef RRL_H8
            MH g;
            [[unroll]] for (int i = 0; i < 8; i += 4) {
                const f16vec4 q = qh4(gelu4(vec4(r[i], r[i + 1], r[i + 2], r[i + 3])));
                g[i] = q.x; g[i + 1] = q.y; g[i + 2] = q.z; g[i + 3] = q.w;
            }
            CPB(hw[2 * n + nt], g)
#else
            [[unroll]] for (int i = 0; i < 8; i += 4) {
                const fe4m3vec4 q = qa4(gelu4(vec4(r[i], r[i + 1], r[i + 2], r[i + 3])));
                PUT4(hw[2 * n + nt], i, q)
            }
#endif
        }
    }
    [[unroll]] for (int j = 0; j < JO; ++j) {
        MAA a0, a1;
        ld2a(WS8, O_W2 + (16 * j) * HID + j0, HID, a0, a1);
#if defined(OSR_MMA2) && NW == 2
        MMA2(a0, hw[2 * 0], hw[2 * 1], xw[2 * 0 + j], xw[2 * 1 + j])
        MMA2(a1, hw[2 * 0 + 1], hw[2 * 1 + 1], xw[2 * 0 + j], xw[2 * 1 + j])
#else
        [[unroll]] for (int n = 0; n < NW; ++n) {
            xw[2 * n + j] = coopMatMulAdd(a0, hw[2 * n], xw[2 * n + j]);
            xw[2 * n + j] = coopMatMulAdd(a1, hw[2 * n + 1], xw[2 * n + j]);
        }
#endif
    }
