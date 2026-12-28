# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture ACO code for OpenSR kernels (one capture each, for the ISA comparison).

    python -I capture_all.py <stage opensr dir> <out dir> <name regex> [--jobs N] [--family gfx1201]
"""
import concurrent.futures as cf, os, re, subprocess, sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RADV = os.path.join(TOOLS, 'build', 'radv', 'src', 'amd', 'vulkan', 'vulkan_radeon.dll')
CAPTURE = os.path.join(TOOLS, 'osr', 'osr_aco_capture.exe')
SENT = 0x5EADB17D


def capture(spv, prefix, family, sentinel=SENT):
    env = dict(os.environ, RADV_FORCE_FAMILY=family, NR_ADDR32_HI='0x%x' % sentinel, NR_RECORD_OUT=prefix,
               MESA_SHADER_CACHE_DISABLE='true')
    stem = os.path.splitext(os.path.basename(spv))[0]
    args = [CAPTURE, RADV, spv, prefix] + (['views'] if stem.endswith('_v') else [])
    r = subprocess.run(args, env=env, capture_output=True, timeout=1800)
    open(prefix + '.err', 'wb').write(r.stderr)
    return r.returncode == 0 and os.path.exists(prefix + '.txt')


def main():
    a = sys.argv[1:]
    jobs, family = 6, 'gfx1201'
    if '--jobs' in a:
        i = a.index('--jobs'); jobs = int(a[i + 1]); del a[i:i + 2]
    if '--family' in a:
        i = a.index('--family'); family = a[i + 1]; del a[i:i + 2]
    src, out, rx = a
    os.makedirs(out, exist_ok=True)
    flt = re.compile(rx)
    spvs = [os.path.join(src, f) for f in sorted(os.listdir(src)) if f.endswith('.spv') and flt.search(f[:-4])]
    with cf.ThreadPoolExecutor(jobs) as ex:
        for spv, ok in zip(spvs, ex.map(lambda s: capture(s, os.path.join(out, os.path.basename(s)[:-4]), family), spvs)):
            print('%s %s' % ('OK' if ok else 'FAIL', os.path.basename(spv)), flush=True)


if __name__ == '__main__':
    main()
