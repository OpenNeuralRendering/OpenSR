# SPDX-License-Identifier: GPL-3.0-or-later
"""PTX -> GLSL compute shader translator for the harness (docs/FASE3-K-GPU.md).

Used for the two hiluma kernels of preset K (input and output passes), which we only have as PTX run in the
interpreter (ref-impl/ptxemu.py + pwin/emu.py). The translator is ours; the GLSL it writes is a mechanical copy of the
PTX in the DLL, so it goes to out/ (never into git), like the PTX itself. Only the subset of PTX those kernels use is
supported; anything else stops the translation with an error.

Model (matches the interpreter, not the hardware):
- registers become GLSL locals: %p bool, %rs uint (16 bits used), %r uint, %f float, %rd uint64_t;
- param / global memory through buffer references at real device addresses (the param symbol is the address of the
  parameter block in push constants);
- texture and surface handles are small integers indexing a resource table (ptxrt.glsl); textures are buffers sampled
  in software with the interpreter's rules (clamp, 8-bit bilinear weights);
- control flow is rebuilt as structured if/else plus do/while, from immediate post-dominators on the acyclic graph.

python ptx2glsl.py <in.ptx> <out.comp> [local_size_x local_size_y]
"""
import re, sys

TYPES = {'%p': 'bool', '%rs': 'uint', '%r': 'uint', '%f': 'float', '%rd': 'uint64_t', '%fd': 'double'}


def reg_class(name):
    m = re.match(r'(%[a-z]+)\d+$', name)
    if m and m.group(1) in TYPES:
        return m.group(1)
    if name in ('%SP', '%SPL'):
        return '%rd'
    return None


def gname(name):
    return name.replace('%', 'r_').replace('$', '_S_').replace('.', '_')


class Instr:
    def __init__(self, pred, op, args, text):
        self.pred, self.op, self.args, self.text = pred, op, args, text


def split_args(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '{[':
            depth += 1
        elif ch in '}]':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def parse(text):
    text = text.replace('\r', '')
    text = re.sub(r'//[^\n]*', '', text)
    head, body = text.split('.entry', 1)
    m = re.search(r'\.param\s+\.align\s+\d+\s+\.b8\s+(\w+)\[(\d+)\]', body)
    param = m.group(1)
    body = body[body.index('{', body.index(')')) + 1:]
    body = body[:body.rindex('}')]
    shared = []
    for m in re.finditer(r'\.shared\s+\.align\s+(\d+)\s+\.(\w+)\s+([\w$]+)(\[(\d+)\])?', head + body):
        n = int(m.group(5)) if m.group(5) else 1
        size = n * {'b8': 1, 'u32': 4, 'f32': 4, 'b32': 4, 'u64': 8, 'b16': 2}[m.group(2)]
        shared.append((m.group(3), int(m.group(1)), size))
    local = re.search(r'\.local\s+\.align\s+\d+\s+\.b8\s+(\w+)\[(\d+)\]', body)
    regs = {}
    for m in re.finditer(r'\.reg\s+\.(\w+)\s+([^;]+);', body):
        ty = m.group(1)
        for nm in m.group(2).split(','):
            nm = nm.strip()
            mm = re.match(r'(%\w+)<(\d+)>', nm)
            if not mm:
                regs[nm] = ty
    items = []      # ('label', name) | ('ins', Instr)
    for stmt in re.split(r';', body):
        s = stmt.strip()
        while s.startswith(('{', '}')):
            s = s[1:].strip()
        while True:
            m = re.match(r'^(\$[\w$]+):\s*', s)
            if not m:
                break
            items.append(('label', m.group(1)))
            s = s[m.end():].strip()
            while s.startswith(('{', '}')):
                s = s[1:].strip()
        if not s or s.startswith('.'):
            continue
        pred = None
        m = re.match(r'^@(!?)(%?[\w$]+)\s+', s)
        if m:
            pred = (m.group(1) == '!', m.group(2))
            s = s[m.end():]
        parts = s.split(None, 1)
        op = parts[0]
        args = split_args(parts[1]) if len(parts) > 1 else []
        items.append(('ins', Instr(pred, op, args, s)))
    return dict(param=param, shared=shared, local=local, regs=regs, items=items)


# ---------------------------------------------------------------- control flow
def blocks(items):
    """Basic blocks: list of dict(label, ins, term, succ)."""
    bl, cur = [], None
    def new(label):
        b = dict(label=label, ins=[], term=None)
        bl.append(b)
        return b
    cur = new('__entry')
    for kind, x in items:
        if kind == 'label':
            cur = new(x)        # an empty block before it just falls through
            continue
        if cur['term'] is not None:
            cur = new('__anon%d' % len(bl))
        if x.op.startswith('bra') or x.op == 'ret':
            cur['term'] = x
        else:
            cur['ins'].append(x)
    idx = {b['label']: i for i, b in enumerate(bl)}
    for i, b in enumerate(bl):
        t = b['term']
        nxt = i + 1 if i + 1 < len(bl) else None
        if t is None:
            b['succ'] = [nxt] if nxt is not None else []
            b['kind'] = 'fall'
        elif t.op == 'ret':
            b['succ'] = []
            b['kind'] = 'ret'
        elif t.pred is None:
            b['succ'] = [idx[t.args[0]]]
            b['kind'] = 'jump'
        else:
            b['succ'] = [idx[t.args[0]], nxt]
            b['kind'] = 'cond'
    return bl


def back_edges(bl):
    seen, onstack, back = set(), set(), set()
    sys.setrecursionlimit(100000)
    def dfs(u):
        seen.add(u)
        onstack.add(u)
        for v in bl[u]['succ']:
            if v in onstack:
                back.add((u, v))
            elif v not in seen:
                dfs(v)
        onstack.discard(u)
    dfs(0)
    return back


def ipdoms(bl, back):
    """Immediate post-dominators on the graph without back edges; EXIT = len(bl)."""
    n = len(bl)
    EXIT = n
    succ = [[v for v in b['succ'] if (u, v) not in back] for u, b in enumerate(bl)]
    for u in range(n):
        if not succ[u]:
            succ[u] = [EXIT]
    # reverse postorder of the reversed graph = postorder of forward graph from entry, reversed
    order, seen = [], set()
    def dfs(u):
        seen.add(u)
        for v in succ[u] if u < n else []:
            if v not in seen:
                dfs(v)
        order.append(u)
    dfs(0)
    # order is a postorder (EXIT first-ish); process nodes so that successors come before
    pos = {u: i for i, u in enumerate(order)}
    pd = {EXIT: EXIT}
    def intersect(a, b):
        while a != b:
            while pos[a] > pos[b]:      # post-dominators have smaller postorder numbers
                a = pd[a]
            while pos[b] > pos[a]:
                b = pd[b]
        return a
    changed = True
    while changed:
        changed = False
        for u in order:
            if u == EXIT:
                continue
            cand = [v for v in succ[u] if v in pd]
            if not cand:
                continue
            new = cand[0]
            for v in cand[1:]:
                new = intersect(new, v)
            if pd.get(u) != new:
                pd[u] = new
                changed = True
    return pd, EXIT


# ---------------------------------------------------------------- instructions
class Emitter:
    def __init__(self, P):
        self.P = P
        self.param = P['param']
        self.shared_off = {}
        off = 0
        for name, al, size in P['shared']:
            off = (off + al - 1) // al * al
            self.shared_off[name] = off
            off += size
        self.shared_size = off
        self.extra_regs = {}     # scoped/temp names -> class

    # operand helpers -------------------------------------------------------
    def cls(self, r):
        c = reg_class(r)
        if c:
            return c
        ty = self.P['regs'].get(r)
        if ty is None:
            raise ValueError('unknown register ' + r)
        c = {'pred': '%p', 'b16': '%rs', 'f16': '%rs', 'b32': '%r', 'u32': '%r', 'f32': '%f', 'b64': '%rd',
             'u64': '%rd'}[ty]
        self.extra_regs[r] = c
        return c

    def rd(self, a, t):
        """Operand a read as PTX type t -> GLSL expression in the representation of t."""
        a = a.strip()
        neg = False
        if t == 'pred':
            if a.startswith('!'):
                return '(!%s)' % self.rd(a[1:], 'pred')
            return gname(a)
        if a.startswith('0f'):
            v = int(a[2:], 16)
            return 'uintBitsToFloat(0x%08Xu)' % v if t == 'f32' else '0x%08Xu' % v
        if re.match(r'^-?(0x[0-9a-fA-F]+|\d+)$', a):
            v = int(a, 0)
            if t in ('u64', 's64', 'b64'):
                return 'uint64_t(%du)' % (v & 0xFFFFFFFFFFFFFFFF) if v >= 0 and v < 2**32 else \
                    'uint64_t(0x%XUL)' % (v & 0xFFFFFFFFFFFFFFFF)
            if t == 'f32':
                return '%d.0' % v
            mask = 0xFFFF if t in ('u16', 's16', 'b16', 'f16') else 0xFFFFFFFF
            return '0x%Xu' % (v & mask)
        if a in ('%tid.x', '%tid.y', '%tid.z'):
            e = 'gl_LocalInvocationID.' + a[-1]
        elif a in ('%ctaid.x', '%ctaid.y', '%ctaid.z'):
            e = 'gl_WorkGroupID.' + a[-1]
        elif a in ('%ntid.x', '%ntid.y', '%ntid.z'):
            e = 'gl_WorkGroupSize.' + a[-1]
        elif a in ('%nctaid.x', '%nctaid.y', '%nctaid.z'):
            e = 'gl_NumWorkGroups.' + a[-1]
        elif a == '%laneid':
            e = 'gl_SubgroupInvocationID'
        elif a in self.shared_off:
            e = '%du' % self.shared_off[a]
        elif a == self.param:
            e = 'pc.params'
            return e if t in ('u64', 's64', 'b64') else 'uint(%s)' % e
        elif self.P['local'] is not None and a == self.P['local'].group(1):
            return 'uint64_t(0)' if t in ('u64', 's64', 'b64') else '0u'
        else:
            c = self.cls(a)
            n = gname(a)
            if c == '%f':
                if t == 'f32':
                    return n
                if t in ('u64', 's64', 'b64'):
                    return 'uint64_t(floatBitsToUint(%s))' % n
                return 'floatBitsToUint(%s)' % n
            if c in ('%r', '%rs'):
                if t == 'f32':
                    return 'uintBitsToFloat(%s)' % n
                if t in ('u64', 'b64'):
                    return 'uint64_t(%s)' % n
                if t == 's64':
                    return 'uint64_t(int64_t(int(%s)))' % n
                return n
            if c == '%rd':
                if t in ('u64', 's64', 'b64'):
                    return n
                if t == 'f32':
                    return 'uintBitsToFloat(uint(%s))' % n
                return 'uint(%s)' % n
            if c == '%p':
                return n
            raise ValueError(a)
        # special registers are 32-bit unsigned
        if t in ('u64', 's64', 'b64'):
            return 'uint64_t(%s)' % e
        return e

    def wr(self, d, expr, t):
        """Assign expr (representation of type t) to register d."""
        d = d.strip()
        c = self.cls(d)
        n = gname(d)
        if c == '%p':
            return '%s = %s;' % (n, expr)
        if c == '%f':
            if t == 'f32':
                return '%s = %s;' % (n, expr)
            if t in ('u64', 's64', 'b64'):
                return '%s = uintBitsToFloat(uint(%s));' % (n, expr)
            return '%s = uintBitsToFloat(%s);' % (n, expr)
        if c in ('%r', '%rs'):
            if t == 'f32':
                e = 'floatBitsToUint(%s)' % expr
            elif t in ('u64', 's64', 'b64'):
                e = 'uint(%s)' % expr
            else:
                e = expr
            if c == '%rs':
                e = '((%s) & 0xFFFFu)' % e
            return '%s = %s;' % (n, e)
        if c == '%rd':
            if t in ('u64', 's64', 'b64'):
                return '%s = %s;' % (n, expr)
            return '%s = uint64_t(%s);' % (n, expr)
        raise ValueError(d)

    def addr(self, a):
        """[reg+off] -> uint64 expression."""
        m = re.match(r'\[\s*([^\]+\-]+?)\s*(([+-])\s*(-?\w+))?\s*\]$', a.strip())
        base, off = m.group(1).strip(), 0
        if m.group(2):
            off = int(m.group(4), 0) * (-1 if m.group(3) == '-' else 1)
        b = self.rd(base, 'u64')
        if off:
            return '(%s + uint64_t(%dL))' % (b, off) if off < 0 else '(%s + uint64_t(%du))' % (b, off)
        return b

    def saddr(self, a):
        """shared/local address -> uint expression."""
        m = re.match(r'\[\s*([^\]+\-]+?)\s*(([+-])\s*(-?\w+))?\s*\]$', a.strip())
        base, off = m.group(1).strip(), 0
        if m.group(2):
            off = int(m.group(4), 0) * (-1 if m.group(3) == '-' else 1)
        b = self.rd(base, 'u32')
        return '(%s + %du)' % (b, off) if off >= 0 else '(%s - %du)' % (b, -off)

    def vec(self, a):
        a = a.strip()
        assert a.startswith('{') and a.endswith('}'), a
        return [x.strip() for x in a[1:-1].split(',')]

    # one instruction -----------------------------------------------------------
    def ins(self, I):
        op, A = I.op, I.args
        p = op.split('.')
        base = p[0]
        t = p[-1]
        R = self.rd
        W = self.wr
        f16bin = {'add': '+', 'sub': '-', 'mul': '*'}
        if base == 'mov':
            if A[1].strip().startswith('{'):           # pack halves
                lo, hi = self.vec(A[1])
                return W(A[0], '(%s & 0xFFFFu) | (%s << 16)' % (R(lo, 'b16'), R(hi, 'b16')), 'b32') if t == 'b32' \
                    else W(A[0], '(uint64_t(%s) | (uint64_t(%s) << 32))' % (R(lo, 'b32'), R(hi, 'b32')), 'b64')
            if A[0].strip().startswith('{'):           # unpack
                lo, hi = self.vec(A[0])
                if t == 'b32':
                    s = R(A[1], 'b32')
                    return W(lo, '(%s & 0xFFFFu)' % s, 'b16') + ' ' + W(hi, '(%s >> 16)' % s, 'b16')
                s = R(A[1], 'b64')
                return W(lo, 'uint(%s)' % s, 'b32') + ' ' + W(hi, 'uint(%s >> 32)' % s, 'b32')
            return W(A[0], R(A[1], t), t)
        if base == 'cvta':
            return W(A[0], R(A[1], 'u64'), 'u64')
        if base == 'ld' or base == 'st':
            space = p[1]
            vec = [x for x in p if x.startswith('v') and x[1:].isdigit()]
            n = int(vec[0][1:]) if vec else 1
            if base == 'ld':
                dsts = self.vec(A[0]) if n > 1 else [A[0]]
                src = A[1]
            else:
                dsts = self.vec(A[1]) if n > 1 else [A[1]]
                src = A[0]
            size = {'u8': 1, 'u16': 2, 'b16': 2, 'u32': 4, 'f32': 4, 'b32': 4, 's32': 4, 'u64': 8, 'b64': 8}[t]
            rt = {'u8': 'u32', 'u16': 'u16', 'b16': 'b16', 'u32': 'u32', 'b32': 'b32', 's32': 's32', 'f32': 'f32',
                  'u64': 'u64', 'b64': 'b64'}[t]
            out = []
            if space in ('shared', 'local'):
                a = self.saddr(src)
                fn = 'sm' if space == 'shared' else 'lm'
                for i, d in enumerate(dsts):
                    ai = '(%s + %du)' % (a, i * size)
                    if base == 'ld':
                        e = {1: '%s_ld8(%s)', 2: '%s_ld16(%s)', 4: '%s_ld32(%s)'}[size] % (fn, ai)
                        out.append(W(d, 'uintBitsToFloat(%s)' % e if t == 'f32' else e, rt))
                    else:
                        v = R(d, 'b32' if size == 4 else 'b16')
                        out.append({4: '%s_st32(%s, %s);', 2: '%s_st16(%s, %s);'}[size] % (fn, ai, v))
                return ' '.join(out)
            a = self.addr(src)
            if base == 'ld' and n == 4 and size == 4:
                out.append('{ uvec4 _v = g_ld128(%s);' % a)
                for i, d in enumerate(dsts):
                    out.append(W(d, '_v[%d]' % i, 'b32'))
                out.append('}')
                return ' '.join(out)
            for i, d in enumerate(dsts):
                ai = '(%s + uint64_t(%du))' % (a, i * size) if i else a
                if base == 'ld':
                    e = {1: 'g_ld8(%s)', 2: 'g_ld16(%s)', 4: 'g_ld32(%s)', 8: 'g_ld64(%s)'}[size] % ai
                    out.append(W(d, 'uintBitsToFloat(%s)' % e if t == 'f32' else e, rt))
                else:
                    if size == 2:
                        out.append('g_st16(%s, %s);' % (ai, R(d, 'b16')))
                    elif size == 4:
                        out.append('g_st32(%s, %s);' % (ai, R(d, 'b32')))
                    else:
                        raise NotImplementedError(op)
            return ' '.join(out)
        if base == 'tex':
            outs = self.vec(A[0])
            inner = A[1].strip()[1:-1]
            h, coords = inner.split(',', 1)
            cs = self.vec(coords.strip())
            if p[1] == 'base' and p[-1] == 's32':
                e = 'tex_fetch(%s, int(%s), int(%s))' % (R(h, 'u32'), R(cs[0], 's32'), R(cs[1], 's32'))
            elif p[-1] == 'f32':
                e = 'tex_sample(%s, %s, %s)' % (R(h, 'u32'), R(cs[0], 'f32'), R(cs[1], 'f32'))
            else:
                raise NotImplementedError(op)
            return '{ vec4 _t = %s; %s }' % (e, ' '.join(W(o, '_t[%d]' % i, 'f32') for i, o in enumerate(outs)))
        if base == 'tld4':
            comp = 'rgba'.index(p[1])
            outs = self.vec(A[0])
            inner = A[1].strip()[1:-1]
            h, coords = inner.split(',', 1)
            cs = self.vec(coords.strip())
            e = 'tex_gather(%s, %s, %s, %d)' % (R(h, 'u32'), R(cs[0], 'f32'), R(cs[1], 'f32'), comp)
            return '{ vec4 _t = %s; %s }' % (e, ' '.join(W(o, '_t[%d]' % i, 'f32') for i, o in enumerate(outs)))
        if base == 'sust':
            inner = A[0].strip()[1:-1]
            h, coords = inner.split(',', 1)
            cs = self.vec(coords.strip())
            vals = self.vec(A[1])
            if p[1] == 'p':
                v = ['uintBitsToFloat(%s)' % R(x, 'b32') for x in vals] + ['0.0'] * (4 - len(vals))
                return 'surf_store(%s, int(%s), int(%s), vec4(%s));' % (R(h, 'u32'), R(cs[0], 's32'),
                                                                       R(cs[1], 's32'), ', '.join(v))
            assert p[1] == 'b' and p[-2] == 'b32' and len(vals) == 1, op
            return 'surf_store_raw32(%s, int(%s), int(%s), %s);' % (R(h, 'u32'), R(cs[0], 's32'), R(cs[1], 's32'),
                                                                    R(vals[0], 'b32'))
        if base == 'bar':
            return 'barrier();'
        if base == 'shfl':
            d, pd = A[0].split('|')
            return W(d, 'subgroupShuffleXor(%s, %s)' % (R(A[1], 'b32'), R(A[2], 'b32')), 'b32') + ' ' + \
                W(pd, 'true', 'pred')
        if base == 'setp':
            cmp = p[1]
            ty = t
            d = A[0]
            pds = d.split('|')
            if ty == 'f32':
                a, b = R(A[1], 'f32'), R(A[2], 'f32')
            elif ty == 'f16':
                a, b = 'h2f(%s)' % R(A[1], 'b16'), 'h2f(%s)' % R(A[2], 'b16')
            elif ty in ('s32', 's16'):
                sx = 'int(%s)' if ty == 's32' else 'sx16(%s)'
                a, b = sx % R(A[1], ty), sx % R(A[2], ty)
            elif ty in ('u32', 'u16', 'b32', 'b16'):
                a, b = R(A[1], ty), R(A[2], ty)
            else:
                raise NotImplementedError(op)
            ordered = {'eq': '==', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'lo': '<', 'ls': '<=', 'hi': '>',
                       'hs': '>='}
            unordered = {'equ': '!=', 'ltu': '>=', 'leu': '>', 'gtu': '<=', 'geu': '<'}
            if cmp in ordered:
                e = '(%s %s %s)' % (a, ordered[cmp], b)
            elif cmp == 'ne':
                e = '(%s != %s)' % (a, b) if ty != 'f32' and ty != 'f16' else '((%s < %s) || (%s > %s))' % (a, b, a, b)
            elif cmp in unordered:
                e = '(!(%s %s %s))' % (a, unordered[cmp], b)
            else:
                raise NotImplementedError(op)
            if len(A) > 3:
                raise NotImplementedError(op)
            s = W(pds[0], e, 'pred')
            if len(pds) > 1:
                s += ' ' + W(pds[1], '(!%s)' % gname(pds[0]), 'pred')
            return s
        if base == 'set':     # set.gt.u32.f16x2
            assert op == 'set.gt.u32.f16x2', op
            a, b = R(A[1], 'b32'), R(A[2], 'b32')
            return W(A[0], 'set_gt_f16x2(%s, %s)' % (a, b), 'b32')
        if base == 'selp':
            return W(A[0], '(%s ? %s : %s)' % (R(A[3], 'pred'), R(A[1], t), R(A[2], t)), t)
        if t == 'pred':
            if base == 'not':
                return W(A[0], '(!%s)' % R(A[1], 'pred'), 'pred')
            o = {'and': '&&', 'or': '||', 'xor': '!='}[base]
            return W(A[0], '(%s %s %s)' % (R(A[1], 'pred'), o, R(A[2], 'pred')), 'pred')
        if t == 'f32' and base not in ('cvt',):
            a = [R(x, 'f32') for x in A[1:]]
            rz = 'rz' in p
            sat = 'sat' in p
            if base == 'add':
                e = 'add_rz(%s, %s)' % (a[0], a[1]) if rz else '(%s + %s)' % (a[0], a[1])
            elif base == 'sub':
                assert not rz
                e = '(%s - %s)' % (a[0], a[1])
            elif base == 'mul':
                e = '(%s * %s)' % (a[0], a[1])
            elif base == 'fma':
                e = 'fma(%s, %s, %s)' % (a[0], a[1], a[2])
            elif base == 'div':
                e = 'div_(%s, %s)' % (a[0], a[1])
            elif base == 'max':
                e = 'max(%s, %s)' % (a[0], a[1])
            elif base == 'min':
                e = 'min(%s, %s)' % (a[0], a[1])
            elif base == 'neg':
                e = '(-%s)' % a[0]
            elif base == 'abs':
                e = 'abs(%s)' % a[0]
            elif base == 'rcp':
                e = 'rcp_(%s)' % a[0]
            elif base == 'rsqrt':
                e = 'rsq_(%s)' % a[0]
            elif base == 'lg2':
                e = 'log2(%s)' % a[0]
            elif base == 'ex2':
                e = 'exp2(%s)' % a[0]
            else:
                raise NotImplementedError(op)
            if sat:
                e = 'sat(%s)' % e
            return W(A[0], e, 'f32')
        if t == 'f16' and base not in ('cvt',):
            a = ['h2f(%s)' % R(x, 'b16') for x in A[1:]]
            if base in f16bin:
                e = '(%s %s %s)' % (a[0], f16bin[base], a[1])
            elif base == 'fma':
                e = 'fma(%s, %s, %s)' % tuple(a)
            else:
                raise NotImplementedError(op)
            if 'sat' in p:
                e = 'sat(%s)' % e
            return W(A[0], 'f2h(%s)' % e, 'b16')
        if t == 'f16x2' and base not in ('cvt',):
            a = ['h2f2(%s)' % R(x, 'b32') for x in A[1:]]
            if base in f16bin:
                e = '(%s %s %s)' % (a[0], f16bin[base], a[1])
            elif base == 'fma':
                e = 'fma(%s, %s, %s)' % tuple(a)
            elif base == 'abs':
                e = 'abs(%s)' % a[0]
            elif base == 'ex2':
                e = 'exp2(%s)' % a[0]
            else:
                raise NotImplementedError(op)
            if 'sat' in p:
                e = 'sat2(%s)' % e
            return W(A[0], 'f2h2(%s)' % e, 'b32')
        if base == 'cvt':
            # cvt[.rnd][.ftz][.sat].dst.src
            dt, st = p[-2], p[-1]
            rnd = [x for x in p[1:-2] if x in ('rn', 'rz', 'rm', 'rp', 'rni', 'rzi', 'rmi', 'rpi')]
            rnd = rnd[0] if rnd else None
            sat = 'sat' in p
            if st == 'f32' and dt == 'f32':
                f = {'rzi': 'trunc', 'rmi': 'floor', 'rni': 'roundEven', 'rpi': 'ceil', None: ''}[rnd]
                e = '%s(%s)' % (f, R(A[1], 'f32'))
                if sat:
                    e = 'sat(%s)' % e
                return W(A[0], e, 'f32')
            if st == 'f32' and dt in ('s32', 'u32'):
                f = {'rzi': 'trunc', 'rmi': 'floor', 'rni': 'roundEven', 'rpi': 'ceil'}[rnd]
                return W(A[0], 'f2s32(%s(%s))' % (f, R(A[1], 'f32')), 's32')
            if st == 's32' and dt == 'f32':
                return W(A[0], 'float(int(%s))' % R(A[1], 's32'), 'f32')
            if st == 'f32' and dt == 'f16':
                return W(A[0], 'f2h(%s)' % R(A[1], 'f32'), 'b16')
            if st == 'f32' and dt == 'f16x2':
                return W(A[0], '(f2h(%s) | (f2h(%s) << 16))' % (R(A[2], 'f32'), R(A[1], 'f32')), 'b32')
            if st == 'f16' and dt == 'f32':
                return W(A[0], 'h2f(%s)' % R(A[1], 'b16'), 'f32')
            if st == 'f16' and dt == 'f16':
                f = {'rzi': 'trunc', 'rmi': 'floor', 'rni': 'roundEven', 'rpi': 'ceil'}[rnd]
                return W(A[0], 'f2h(%s(h2f(%s)))' % (f, R(A[1], 'b16')), 'b16')
            if st == 'f16' and dt == 's32':
                f = {'rzi': 'trunc', 'rmi': 'floor', 'rni': 'roundEven', 'rpi': 'ceil'}[rnd]
                return W(A[0], 'f2s32(%s(h2f(%s)))' % (f, R(A[1], 'b16')), 's32')
            if st == 's32' and dt == 'f16':
                return W(A[0], 'f2h(float(int(%s)))' % R(A[1], 's32'), 'b16')
            if st == 's32' and dt == 's64':
                return W(A[0], 'uint64_t(int64_t(int(%s)))' % R(A[1], 's32'), 's64')
            if st == 'u32' and dt == 'u64':
                return W(A[0], 'uint64_t(%s)' % R(A[1], 'u32'), 'u64')
            if st == 'u32' and dt == 'u16':
                return W(A[0], '(%s & 0xFFFFu)' % R(A[1], 'u32'), 'u16')
            raise NotImplementedError(op)
        # integer ops
        if t in ('s32', 'u32', 'b32', 's16', 'u16', 'b16'):
            bits16 = t.endswith('16')
            msk = (lambda e: '((%s) & 0xFFFFu)' % e) if bits16 else (lambda e: e)
            a = [R(x, t) for x in A[1:]]
            si = lambda e: ('int(%s)' % e) if not bits16 else 'sx16(%s)' % e
            if base == 'add':
                e = '(%s + %s)' % (a[0], a[1])
            elif base == 'sub':
                e = '(%s - %s)' % (a[0], a[1])
            elif base == 'mul' and p[1] == 'lo':
                e = '(%s * %s)' % (a[0], a[1])
            elif base == 'mul' and p[1] == 'wide':
                if t == 's32':
                    return W(A[0], 'uint64_t(int64_t(int(%s)) * int64_t(int(%s)))' % (a[0], a[1]), 's64')
                if t == 'u32':
                    return W(A[0], '(uint64_t(%s) * uint64_t(%s))' % (a[0], a[1]), 'u64')
                if t == 'u16':
                    return W(A[0], '(%s * %s)' % (a[0], a[1]), 'u32')
                raise NotImplementedError(op)
            elif base == 'mad' and p[1] == 'lo':
                e = '(%s * %s + %s)' % (a[0], a[1], a[2])
            elif base == 'div':
                e = 'uint(%s / %s)' % (si(a[0]), si(a[1])) if t[0] == 's' else '(%s / %s)' % (a[0], a[1])
            elif base in ('min', 'max'):
                e = 'uint(%s(%s, %s))' % (base, si(a[0]), si(a[1])) if t[0] == 's' else \
                    '%s(%s, %s)' % (base, a[0], a[1])
            elif base == 'and':
                e = '(%s & %s)' % (a[0], a[1])
            elif base == 'or':
                e = '(%s | %s)' % (a[0], a[1])
            elif base == 'xor':
                e = '(%s ^ %s)' % (a[0], a[1])
            elif base == 'not':
                e = '(~%s)' % a[0]
            elif base == 'shl':
                e = 'shl32(%s, %s)' % (a[0], a[1])
            elif base == 'shr':
                e = ('shr_s32(%s, %s)' if t[0] == 's' else 'shr_u32(%s, %s)') % (a[0], a[1])
            elif base == 'bfi':
                e = 'bfi32(%s, %s, %s, %s)' % tuple(a)
            else:
                raise NotImplementedError(op)
            return W(A[0], msk(e), t)
        if t in ('s64', 'u64', 'b64'):
            a = [R(x, t) for x in A[1:]]
            if base == 'add':
                e = '(%s + %s)' % (a[0], a[1])
            elif base == 'sub':
                e = '(%s - %s)' % (a[0], a[1])
            elif base == 'shl':
                e = '(%s << uint(%s))' % (a[0], R(A[2], 'u32'))
            elif base == 'and':
                e = '(%s & %s)' % (a[0], a[1])
            else:
                raise NotImplementedError(op)
            return W(A[0], e, t)
        raise NotImplementedError(op)


def translate(text, lsx=16, lsy=16):
    P = parse(text)
    E = Emitter(P)
    bl = blocks(P['items'])
    back = back_edges(bl)
    pd, EXIT = ipdoms(bl, back)
    headers = {}
    for u, v in back:
        assert v not in headers, 'loop with several latches'
        headers[v] = u
        b = bl[u]
        assert b['kind'] == 'cond' and b['succ'][0] == v, 'latch is not a conditional back branch'
    lines = []
    budget = [0]

    def emit_ins(b, ind):
        for I in b['ins']:
            s = E.ins(I)
            if I.pred is not None:
                neg, pr = I.pred
                s = 'if (%s%s) { %s }' % ('!' if neg else '', gname(pr), s)
            lines.append(ind + s)
            budget[0] += 1
            if budget[0] > 400000:
                raise RuntimeError('structuring blew up')

    def cond_of(b):
        neg, pr = b['term'].pred
        return ('!' if neg else '') + gname(pr)

    def region(u, stop, ind, latch=None):
        while u != stop and u != EXIT:
            if u in headers and headers[u] is not None and u != latch and not region.active.get(u):
                L = headers[u]
                region.active[u] = True
                lines.append(ind + 'do {')
                region(u, None, ind + '  ', latch=L)
                lines.append(ind + '} while (loopc_%d);' % u)
                region.loops.add(u)
                region.active[u] = False
                u = bl[L]['succ'][1]       # fallthrough of the latch
                continue
            b = bl[u]
            emit_ins(b, ind)
            if latch is not None and u == latch:
                hdr = b['succ'][0]
                lines.append(ind + 'loopc_%d = %s;' % (hdr, cond_of(b)))
                return
            k = b['kind']
            if k == 'ret':
                lines.append(ind + 'DBG_DUMP(); return;')
                return
            if k in ('fall', 'jump'):
                u = b['succ'][0] if b['succ'] else EXIT
                continue
            # conditional
            tgt, fall = b['succ']
            j = pd[u]
            lines.append(ind + 'if (%s) {' % cond_of(b))
            region(tgt, j, ind + '  ', latch)
            lines.append(ind + '} else {')
            region(fall, j, ind + '  ', latch)
            lines.append(ind + '}')
            u = j
    region.active = {}
    region.loops = set()
    region(0, EXIT, '  ')

    decl = []
    for m in re.finditer(r'\.reg\s+\.(\w+)\s+(%\w+)<(\d+)>', text):
        ty, nm, n = m.group(1), m.group(2), int(m.group(3))
        c = {'pred': '%p', 'b16': '%rs', 'b32': '%r', 'f32': '%f', 'b64': '%rd', 'f64': '%fd'}[ty]
        gt = TYPES[c]
        init = {'bool': 'false', 'uint': '0u', 'float': '0.0', 'uint64_t': 'uint64_t(0)', 'double': '0.0LF'}[gt]
        names = ['%s%d' % (nm, i) for i in range(n)]
        # only declare the ones used
        used = [x for x in names if re.search(re.escape(x) + r'\b', text)]
        for x in used:     # precise: no fma contraction or reassociation (the PTX already says which ops fuse)
            decl.append('  %s%s %s = %s;' % ('precise ' if gt == 'float' else '', gt, gname(x), init))
    for x, c in sorted(E.extra_regs.items()):
        gt = TYPES[c]
        init = {'bool': 'false', 'uint': '0u', 'float': '0.0', 'uint64_t': 'uint64_t(0)'}[gt]
        decl.append('  %s %s = %s;' % (gt, gname(x), init))
    for x in ('%SP', '%SPL'):
        if x in text:
            decl.append('  uint64_t %s = uint64_t(0);' % gname(x))
    for h in sorted(region.loops):
        decl.append('  bool loopc_%d = false;' % h)
    # PTX_DEBUG: every register of the thread named by resource 31 (w = global x, h = global y) to its buffer
    dbg = []
    for i, dl in enumerate(decl):
        m = re.match(r'\s*(?:precise )?(\w+) (\w+) =', dl)
        if not m:
            continue
        ty, n = m.groups()
        e = {'bool': 'uint(%s)', 'uint': '%s', 'float': 'floatBitsToUint(%s)', 'uint64_t': 'uint(%s)'}[ty] % n
        dbg.append('_d.v[%d] = %s;' % (i, e))
    dbg_names = [re.match(r'\s*(?:precise )?\w+ (\w+) =', dl).group(1) for dl in decl
                 if re.match(r'\s*(?:precise )?\w+ (\w+) =', dl)]
    translate.debug_names = dbg_names
    lsz = P['local'] and int(P['local'].group(2)) or 0
    out = ['#version 460',
           '// generated by gpu/tools/ptx2glsl.py from the DLL\'s PTX: not for git',
           '#extension GL_GOOGLE_include_directive : require',
           '#define PTX_SHARED_BYTES %d' % max(E.shared_size, 4),
           '#define PTX_LOCAL_BYTES %d' % max(lsz, 4),
           '#include "ptxrt.glsl"',
           'layout(local_size_x = %d, local_size_y = %d, local_size_z = 1) in;' % (lsx, lsy),
           '#ifdef PTX_DEBUG',
           '#define DBG_DUMP() { Res _r = res_get(31u); if (gl_GlobalInvocationID.x == uint(_r.w) && '
           'gl_GlobalInvocationID.y == uint(_r.h)) { R32A _d = R32A(_r.addr); %s } }' % ' '.join(dbg),
           '#else',
           '#define DBG_DUMP()',
           '#endif',
           'void main() {'] + decl + lines + ['  DBG_DUMP();', '}']
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    lsx = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    lsy = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    g = translate(open(src).read(), lsx, lsy)
    open(dst, 'w').write(g)
    print('%s: %d lines' % (dst, g.count('\n')))
