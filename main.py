"""Conway's Game of Life simulator (sparse and dense paths).

Contract: read /input/<id>.in (or MAKEFUN_INPUT_DIR, or stdin), write
/output/<id>.out (or stdout). Input: 'R C G wrap' then R lines of '.'
and '#'. After G generations print 'live checksum', where checksum is
the sum over live cells of (row+1)*1000003 + (col+1) modulo 2**64.
A file may hold several such simulations back to back.

Method: sparse grids are simulated with a live-cell set and neighbour
counters; dense grids with one Python int per row and bit-parallel
neighbour counting (ones/twos/fours/eights planes). The representation
is chosen from the initial density. Both honour wrap (torus) exactly,
counting each of the 8 neighbour offsets separately.
"""

import os
import sys

MOD = 1 << 64


def step_sparse(live, R, C, wrap):
    counts = {}
    for (r, c) in live:
        for dr in (-1, 0, 1):
            nr = r + dr
            if wrap:
                nr %= R
            elif nr < 0 or nr >= R:
                continue
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nc = c + dc
                if wrap:
                    nc %= C
                elif nc < 0 or nc >= C:
                    continue
                key = (nr, nc)
                counts[key] = counts.get(key, 0) + 1
    nxt = set()
    for cell, cnt in counts.items():
        if cnt == 3 or (cnt == 2 and cell in live):
            nxt.add(cell)
    return nxt


def _add_plane(ones, twos, fours, eights, p):
    c1 = ones & p
    ones ^= p
    c2 = twos & c1
    twos ^= c1
    c3 = fours & c2
    fours ^= c2
    eights ^= c3
    return ones, twos, fours, eights


def step_dense(rows, R, C, wrap):
    mask = (1 << C) - 1

    def shl(x):
        if wrap:
            return ((x << 1) & mask) | (x >> (C - 1)) if C > 1 else x
        return (x << 1) & mask

    def shr(x):
        if wrap:
            return (x >> 1) | ((x & 1) << (C - 1)) if C > 1 else x
        return x >> 1

    out = [0] * R
    for r in range(R):
        if wrap:
            above = rows[(r - 1) % R]
            below = rows[(r + 1) % R]
        else:
            above = rows[r - 1] if r > 0 else 0
            below = rows[r + 1] if r + 1 < R else 0
        cur = rows[r]
        ones = twos = fours = eights = 0
        for p in (shl(above), above, shr(above),
                  shl(cur), shr(cur),
                  shl(below), below, shr(below)):
            ones, twos, fours, eights = _add_plane(ones, twos, fours,
                                                   eights, p)
        # count==3: ones&twos; count==2: twos&~ones; higher planes zero.
        low = twos & ~fours & ~eights
        born_or_live = low & (ones | cur)
        out[r] = born_or_live & mask
    return out


def simulate(R, C, G, wrap, grid_lines):
    live = set()
    rows = [0] * R
    for r, line in enumerate(grid_lines):
        v = 0
        for c, ch in enumerate(line):
            if ch == "#":
                live.add((r, c))
                v |= 1 << c
        rows[r] = v
    dense_cost = R * C
    use_sparse = len(live) * 8 < dense_cost or len(live) < 2000
    if G == 0:
        pass
    elif use_sparse:
        # Cycle detection: sparse runs are often long, and a repeated
        # state lets us skip whole periods at once.
        seen_states = {}
        gen = 0
        while gen < G and live:
            key = frozenset(live)
            prev = seen_states.get(key)
            if prev is not None and gen > prev:
                period = gen - prev
                skip = (G - gen) // period
                if skip > 0:
                    gen += skip * period
                    seen_states.clear()
                    continue
            if prev is None:
                seen_states[key] = gen
            live = step_sparse(live, R, C, wrap)
            gen += 1
    else:
        for _ in range(G):
            if not any(rows):
                break
            rows = step_dense(rows, R, C, wrap)
        live = set()
        for r, v in enumerate(rows):
            while v:
                lsb = v & -v
                live.add((r, lsb.bit_length() - 1))
                v ^= lsb
    total = 0
    for (r, c) in live:
        total += (r + 1) * 1000003 + (c + 1)
    return f"{len(live)} {total % MOD}"


def solve(data):
    lines = data.decode().splitlines()
    pos = 0
    n = len(lines)
    out = []
    while True:
        while pos < n and lines[pos].strip() == "":
            pos += 1
        if pos >= n:
            break
        parts = lines[pos].split(); pos += 1
        R, C, G, wrap = (int(parts[0]), int(parts[1]), int(parts[2]),
                         int(parts[3]))
        grid = []
        for _ in range(R):
            grid.append(lines[pos].rstrip()); pos += 1
        out.append(simulate(R, C, G, wrap, grid))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        files = []
    if files:
        name = sorted(files)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = solve(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
