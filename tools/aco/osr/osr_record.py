# SPDX-License-Identifier: GPL-3.0-or-later
"""ACO records for OpenSR (D3D12 runtime, runtime/src/aco_pal.hpp).

    python -I osr_record.py <stage opensr dir> <out dir> <name regex> [--family gfx1201] [--jobs N]

Each SPIR-V is captured twice with two NR_ADDR32_HI sentinels (osr_aco_capture + the patched RADV); the code must be
byte-identical (the patched ACO encodes the sentinel as m0, which the runtime's prologue sets to the address high word).
Writes <out>/<kernel>.osra and <out>/records.txt (one line per kernel: OK with the numbers, or REJECT and why).

Record (little endian, 96-byte header as mochizuki's NRPAL001, other magic and limits):
  0 'OSRACO01' | 8 fnv64(SPIR-V) | 16 fnv64(code) | 24 rsrc1 rsrc2 rsrc3 exec wg lds push_bytes user (u32 x 8)
  56 set0 push grid (i32 x 3, -1 absent) | 68 n_inline code_size (u32 x 2) | 76 EF_AMDGPU_MACH | 80..95 zero
  96 n_inline x (sgpr, push dword) | code
"""
import concurrent.futures as cf, os, re, struct, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture_all

SENT_A, SENT_B = 0x5EADB17D, 0x6B1E2C49
MACH = {'GFX1201': 0x4e, 'GFX1200': 0x48}
UD_PUSH, UD_INLINE, UD_GRID = 1, 2, 19


class Reject(Exception):
    pass


def fnv(b):
    h = 1469598103934665603
    for x in b:
        h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def read_capture(prefix):
    info = {'set': {}, 'ud': {}}
    for line in open(prefix + '.txt'):
        k, *v = line.split()
        if k in ('set', 'ud'):
            info[k][int(v[0])] = (int(v[1]), int(v[2]))
        elif k == 'block':
            info['block'] = tuple(int(x) for x in v)
        elif k == 'family':
            info[k] = v[0]
        else:
            info[k] = int(v[0], 0)
    info['code'] = open(prefix + '.code', 'rb').read()
    for line in open(prefix + '.err', errors='replace'):
        if line.startswith('NR_M0 '):
            info['m0'] = {k: int(v) for k, v in (x.split('=') for x in line.split()[1:])}
    return info


def make(spv_path, pa, pb, out_path):
    spv = open(spv_path, 'rb').read()
    a, b = read_capture(pa), read_capture(pb)
    fam = a['family'].upper()
    if fam not in MACH:
        raise Reject('family ' + fam)
    if a['wave_size'] != 32:
        raise Reject('wave%d' % a['wave_size'])
    if a['code'] != b['code']:
        raise Reject('the two captures differ: the address word is used beyond a pointer')
    m = a.get('m0')
    if not m or m['writes'] or m['constdata']:
        raise Reject('m0 written or constant data (%s)' % m)
    code = a['code']
    tail = code[a['exec_size']:]
    if any(tail[i:i + 4] != b'\x00\x00\x9f\xbf' for i in range(0, len(tail), 4)):
        raise Reject('constant data after the code')
    if a['scratch_bytes_per_wave'] or a['rsrc2'] & 1:
        raise Reject('scratch (%d bytes per wave)' % a['scratch_bytes_per_wave'])
    if set(a['set']) - {0}:
        raise Reject('descriptor sets other than 0')
    set0 = -1
    if 0 in a['set']:
        if a['set'][0][1] != 1:
            raise Reject('set 0 pointer not 32-bit')
        set0 = a['set'][0][0]
    ud = dict(a['ud'])
    push = ud.pop(UD_PUSH, (-1, 0))[0]
    grid = -1
    if UD_GRID in ud:
        g = ud.pop(UD_GRID)
        if g[1] != 3:
            raise Reject('grid size as a pointer')
        grid = g[0]
    inlines = []
    if UD_INLINE in ud:
        start, n = ud.pop(UD_INLINE)
        dws = [i for i in range(64) if a['inline_push_const_mask'] >> i & 1]
        if len(dws) != n:
            raise Reject('inline push constant count')
        inlines = [(start + k, dw) for k, dw in enumerate(dws)]
    if ud:
        raise Reject('unsupported user SGPRs %s' % sorted(ud))
    if any(dw >= 61 for _, dw in inlines):
        raise Reject('push dword past 60 (the root signature holds 61)')
    user = a['num_user_sgprs']
    if user != (a['rsrc2'] >> 1) & 31:
        raise Reject('user SGPR count differs from rsrc2')
    wg = a['block'][0] * a['block'][1] * a['block'][2]
    push_bytes = (a['push_constant_size'] + 3) & ~3 if a['loads_push_constants'] else 0
    if push_bytes > 244:
        raise Reject('push constants past 244 bytes')
    hdr = bytearray(96)
    hdr[0:8] = b'OSRACO01'
    struct.pack_into('<QQ', hdr, 8, fnv(spv), fnv(code))
    struct.pack_into('<8I', hdr, 24, a['rsrc1'], a['rsrc2'], a['rsrc3'], a['exec_size'], wg, a['lds_size'], push_bytes, user)
    struct.pack_into('<3i', hdr, 56, set0, push, grid)
    struct.pack_into('<3I', hdr, 68, len(inlines), len(code), MACH[fam])
    body = b''.join(struct.pack('<2i', r, d) for r, d in inlines)
    open(out_path, 'wb').write(bytes(hdr) + body + code)
    return dict(key='%016x' % fnv(spv), vgpr=a['num_vgprs'], lds=a['lds_size'], user=user, inlines=len(inlines), push=push,
                set0=set0, grid=grid, exec=a['exec_size'], bytes=96 + len(body) + len(code))


def one(spv, out, tmp, family):
    stem = os.path.basename(spv)[:-4]
    base = os.path.join(tmp, stem)
    try:
        for p, s in ((base + '.a', SENT_A), (base + '.b', SENT_B)):
            if not capture_all.capture(spv, p, family, s):
                raise Reject('capture failed: ' + open(p + '.err', errors='replace').read()[-300:].replace('\n', ' '))
        info = make(spv, base + '.a', base + '.b', os.path.join(out, stem + '.osra'))
        return 'OK %s %s' % (stem, ' '.join('%s=%s' % kv for kv in info.items()))
    except Reject as e:
        return 'REJECT %s %s' % (stem, e)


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
    tmp = tempfile.mkdtemp(prefix='osraco-')
    lines = []
    with cf.ThreadPoolExecutor(jobs) as ex:
        for line in ex.map(lambda s: one(s, out, tmp, family), spvs):
            print(line, flush=True)
            lines.append(line)
    open(os.path.join(out, 'records.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
