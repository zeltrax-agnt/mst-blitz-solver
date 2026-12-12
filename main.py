import os

try:
    from _json import make_scanner
except ImportError:  # pragma: no cover - CPython always ships _json
    make_scanner = None


class _ScanCtx:
    # The context object json.decoder.JSONDecoder hands to the C scanner;
    # parse_int=int keeps exact arbitrary-precision integers.
    object_hook = None
    object_pairs_hook = None
    parse_int = int
    parse_float = float
    parse_constant = float
    strict = True
    memo = {}


_SCAN = make_scanner(_ScanCtx()) if make_scanner is not None else None
_TBL = bytes.maketrans(b" \n", b",,")


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(indir)[0]
    with open(indir + "/" + name, "rb") as f:
        data = f.read()
    if _SCAN is not None:
        # The input is plain decimal ints separated by single spaces and
        # newlines, so turning both separators into commas makes it a JSON
        # array, and the C scanner parses ~300k ints far faster than
        # map(int, data.split()) (and importing _json is near-free, unlike
        # the json package).
        body = data.translate(_TBL)
        if body[-1] == 44:  # trailing comma from the final newline
            body = body[:-1]
        it = iter(_SCAN((b"[" + body + b"]").decode(), 0)[0])
    else:
        it = map(int, data.split())
    n = next(it)
    m = next(it)
    if n == 1:
        ans = 0
    elif m < n - 1:
        ans = -1
    else:
        # Pack each edge into one int: weight in the high bits, then u, then v
        # (u, v < 50000 < 2**16), so a plain int sort orders by weight.
        edges = [(w << 32) | (u << 16) | v for u, v, w in zip(it, it, it)]
        if m > 16 * n:
            # Dense graph: Kruskal finishes after scanning a tiny prefix of
            # the sorted edges, so sorting all of them is wasted work. Pick
            # an approximate 8n-th smallest edge from a strided sample,
            # partition around it in one comprehension pass, and sort only
            # the low batch; the high batch is sorted only if the low one
            # did not already connect the graph (still exact either way,
            # since every low edge is lighter than every high edge).
            sample = sorted(edges[:: m // 1024 or 1])
            pivot = sample[int(8 * n / m * len(sample))]
            low = [e for e in edges if e < pivot]
            low.sort()
            batches = (low, None)
        else:
            pivot = 0
            edges.sort()
            batches = (edges,)
        parent = list(range(n))
        size = [1] * n
        total = 0
        taken = 0
        need = n - 1
        ans = -1
        for batch in batches:
            if batch is None:
                if taken == need:
                    break
                batch = [e for e in edges if e >= pivot]
                batch.sort()
            for e in batch:
                uv = e & 4294967295
                u = uv >> 16
                v = uv & 65535
                if u == v:
                    continue
                ru = parent[u]
                if ru != u:
                    while parent[ru] != ru:
                        parent[ru] = parent[parent[ru]]
                        ru = parent[ru]
                    parent[u] = ru
                else:
                    ru = u
                rv = parent[v]
                if rv != v:
                    while parent[rv] != rv:
                        parent[rv] = parent[parent[rv]]
                        rv = parent[rv]
                    parent[v] = rv
                else:
                    rv = v
                if ru == rv:
                    continue
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                total += e >> 32
                taken += 1
                if taken == need:
                    ans = total
                    break
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(outdir + "/" + out_name, "w") as f:
        f.write(str(ans) + "\n")


main()
