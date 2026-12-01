# SPDX-License-Identifier: GPL-3.0-or-later
"""dec0 + head of the RRLite GPU kernels fed with the RTX dump (dec1 output, enc0 TensorOutput, state), surfaces
compared with the RTX arrays after the dec0 launch (Aniso, Ajab, Mvec, Hidden).
    python -I gpu/tools/rrl_test_head.py RUN FRAME"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rrl_gpu as G
import job as J
import rrl_blob
import rtx
from ev import events

run, frame = sys.argv[1], int(sys.argv[2])
P = run.split("_")[1]
AL = 44 if P == "L" else 45
bl, scal = rrl_blob.build(P)
L = [e for e in events(run) if e.get("ev") == "launch" and e["frame"] == frame]
li = [e for e in L if e["fn"].startswith("rrlite_dec0")][0]
arr = {o["off"]: o.get("array") for o in li["objects"]}
# L: +128 Hidden, +136 Ajab, +144 Mvec, +152 Aniso (FASE2 §6); M: +120 Hidden, +128 Ajab, +136 Mvec, +144 Aniso
off = dict(hidden=128, ajab=136, mvec=144, aniso=152)
w, h, Wn, Hn = 1280, 720, 1280, 736
sb, sa = rtx.state(run, frame, li["idx"] - 1), rtx.state(run, frame, li["idx"])
a44 = rtx.buf(sb, "alloc", AL)
j = J.Job("rrlhead")
j.buf("wb", data=bl.bytes())
j.buf("d1", data=a44[0x1cc0000:0x1cc0000 + 368 * 640 * 64].copy())
j.buf("u", size=Hn * Wn * 32)
j.kernel("up", G.spv_fc(3, 64, 32))
if P == "L":
    j.buf("e0", data=a44[0:Hn * Wn * 32].copy())
    j.buf("dec0", size=Hn * Wn * 32 * 2)
    j.kernel("blk", G.spv_block(32, 2, outf16=True))
    j.kernel("head", J.spv(os.path.join(G.SH, "rrl_head.comp"), dict(FOLDED=0, **G.xdefs()), name="rrl_head0"))
else:
    j.kernel("head", J.spv(os.path.join(G.SH, "rrl_head.comp"), dict(FOLDED=1, **G.xdefs()), name="rrl_head1"))
    hp = os.environ.get("RRL_HIDP")      # f16x4 [h][w] file (else zeros: reset frame)
    j.buf("hidp", data=np.fromfile(hp, np.uint8) if hp else np.zeros(w * h * 8, np.uint8))
for k in ("aniso", "ajab", "mvec", "hid"):
    j.buf(k, size=w * h * 8)
bufs = dict(dec0="dec0" if P == "L" else "u", aniso="aniso", ajab="ajab", mvec="mvec", hid_cur="hid", hidp="hidp")
G.frame_block(j, "fb", P, (w, h), (1920, 1080), (0, 0), (0, 0), frame == 0, frame, {k: v for k, v in bufs.items() if P == "M" or k != "hidp"}, scal)
j.begin()
G.fc(j, "up", 3, "d1", "u", 640, 368, Wn, Hn, bl.off["dec0.wu"], bl.off["dec0.bu"])
if P == "L":
    sh = G.shifts(frame % 2)["dec0"]
    G.block(j, "blk", "u", "dec0", Wn, Hn, sh[0], sh[1], bl.off["dec0.g1"], skip="e0")
G.frame_dispatch(j, "head", (w // 16, h // 16), "fb")
j.submit()
for k in ("aniso", "ajab", "mvec", "hid"):
    j.dump(k)
j.run()
for k, fmt, o in (("aniso", np.uint16, "aniso"), ("ajab", np.uint8, "ajab"), ("mvec", np.uint8, "mvec"), ("hid", np.uint8, "hidden")):
    ref = rtx.buf(sa, "array", arr[off[o]])
    n = ref.size
    out = j.read(k, np.uint8)[:n]
    if fmt == np.uint16:
        a, b = out.view(np.uint16), ref.view(np.uint16)
        af, bf = a.view(np.float16).astype(np.float64), b.view(np.float16).astype(np.float64)
        d = np.abs(af - bf)
        print("%-6s equal %.4f%%  max diff %.3g  SNR %.1f dB" % (k, 100 * np.mean(a == b), d.max(),
              10 * np.log10((bf ** 2).mean() / max((d ** 2).mean(), 1e-30))))
    else:
        d = np.abs(out.astype(int) - ref.astype(int)) if k != "hid" else np.abs(out.view(np.int8).astype(int) - ref.view(np.int8).astype(int))
        print("%-6s equal %.4f%%  max code diff %d" % (k, 100 * np.mean(out == ref), d.max()))
