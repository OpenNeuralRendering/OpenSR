# SPDX-License-Identifier: GPL-3.0-or-later
"""Time per frame (GPU timestamps) of the whole K pipeline. Take the GPU lock first (locks/README.md).
python -I bench.py [v1|fast] [mode] [n_frames] [hand|ptx] -> median ms of input / network / output / total over frames 2.."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import run_seq
impl = sys.argv[1] if len(sys.argv) > 1 else "fast"
mode = sys.argv[2] if len(sys.argv) > 2 else "quality"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
hl = sys.argv[4] if len(sys.argv) > 4 else "hand"
j, g = run_seq.build(impl, mode, 2, repeat=n, hl=hl)
st = j.run()

frames, cur = [], []
for lab, ms in st:
    if lab == "start" and cur:
        frames.append(cur)
        cur = []
    cur.append((lab, ms))
frames.append(cur)
rows = []
for fr in frames[2 + 3:]:   # frames 0, 1 (separate submits) and 3 warm-up repeats
    d = dict(fr)
    labs = [l for l, _ in fr]
    t = [fr[i + 1][1] - fr[i][1] for i in range(len(fr) - 1)]
    rows.append(t + [fr[-1][1] - fr[0][1]])
m = np.median(np.array(rows), 0)
labs = [l for l, _ in frames[0]][1:] + ["total"]
print("%s/%s %s (render %dx%d -> 1920x1080, network %dx%d): " % (impl, hl, mode, g["rw"], g["rh"], g["nw"], g["nh"]) +
      ", ".join("%s %.3f ms" % (l, v) for l, v in zip(labs, m)))
