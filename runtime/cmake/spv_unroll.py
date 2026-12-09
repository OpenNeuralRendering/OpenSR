# SPDX-License-Identifier: GPL-3.0-or-later
# RX 6000 set (OSR_RDNA2): marks every loop of a SPIR-V module Unroll (those without a loop control), so spirv-opt's
# --loop-unroll, which only takes marked loops with no rolled loop inside, unrolls the constant ones. The driver's LLPC
# leaves big unrolled-hint loops rolled and the fragment arrays they index go to scratch.
#   spv_unroll.py in.spv out.spv
import struct, sys
w = list(struct.unpack('<%dI' % (len(open(sys.argv[1], 'rb').read()) // 4), open(sys.argv[1], 'rb').read()))
i = 5
while i < len(w):
    n, op = w[i] >> 16, w[i] & 0xffff
    if op == 246 and w[i + 3] == 0:   # OpLoopMerge, LoopControl None
        w[i + 3] = 1
    i += n
open(sys.argv[2], 'wb').write(struct.pack('<%dI' % len(w), *w))
