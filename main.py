"""Exact minimum set cover, least CPU.

Reads one batch file from /input/<id>.in and writes one answer per
instance to /output/<id>.out, as the make.fun graders require.

Method, per instance:
  * subsets become Python int bitmasks (universe <= 40 elements);
  * empty, duplicate and dominated subsets are dropped (a subset of
    another subset can never help a minimum cover);
  * a greedy cover gives an upper bound, and two lower bounds
    (largest-subset size, and a packing of elements no single subset
    covers two of) give a starting point;
  * then a decision search asks "coverable with k subsets?" for
    k = lower bound, lower bound + 1, ... branching on the uncovered
    element with the fewest covering subsets.  The first k that
    succeeds is the exact minimum.
"""

import os
import sys

sys.setrecursionlimit(10000)


def popcount(x):
    return x.bit_count()


def prepare(u, masks):
    """Dedupe, drop empty/dominated masks.  Returns None if impossible."""
    full = (1 << u) - 1
    uniq = list({m for m in masks if m})
    union = 0
    for m in uniq:
        union |= m
    if union != full:
        return None
    uniq.sort(key=lambda m: -popcount(m))
    keep = []
    for m in uniq:
        dominated = False
        for k in keep:
            if m | k == k:
                dominated = True
                break
        if not dominated:
            keep.append(m)
    return keep


def greedy_upper(full, sets):
    uncovered = full
    count = 0
    while uncovered:
        best = max(sets, key=lambda s: popcount(s & uncovered))
        uncovered &= ~best
        count += 1
    return count


def packing_bound(uncovered, co, order, cap):
    """Elements no single subset covers two of: each needs its own subset.

    Greedy maximal packing, elements whose co-coverage is smallest
    first (that tends to pack more of them).  Stops once past `cap`,
    since the caller only needs to know the bound exceeds it.
    """
    rest = uncovered
    pack = 0
    for e in order:
        if not (rest >> e) & 1:
            continue
        pack += 1
        if pack > cap:
            return pack
        rest &= ~co[e]
        if not rest:
            break
    return pack


def lower_bound(uncovered, co, order, max_size, cap=99):
    need = popcount(uncovered)
    by_size = -(-need // max_size)
    if by_size > cap:
        return by_size
    pack = packing_bound(uncovered, co, order, cap)
    return by_size if by_size > pack else pack


def make_search(by_elem, co, order, max_size):
    """Decision search closure: can `uncovered` be covered in `budget`?"""
    failed = {}  # uncovered mask -> largest budget already known to fail

    def can_cover(uncovered, budget):
        if not uncovered:
            return True
        if budget <= 0:
            return False
        if budget == 1:
            bit = uncovered & -uncovered
            for s in by_elem[bit.bit_length() - 1]:
                if uncovered | s == s:
                    return True
            return False
        if failed.get(uncovered, -1) >= budget:
            return False
        if lower_bound(uncovered, co, order, max_size, budget) > budget:
            failed[uncovered] = budget
            return False

        # Branch on the uncovered element with fewest covering subsets:
        # every cover must pick one of them, so branching is minimal.
        rest = uncovered
        pick_sets = None
        while rest:
            bit = rest & -rest
            cands = by_elem[bit.bit_length() - 1]
            if pick_sets is None or len(cands) < len(pick_sets):
                pick_sets = cands
                if len(cands) <= 2:
                    break
            rest ^= bit

        # Candidate coverage of what is left; drop candidates whose
        # coverage is contained in another candidate's, largest first.
        covs = []
        for s in pick_sets:
            cov = s & uncovered
            covs.append((popcount(cov), cov, s))
        covs.sort(reverse=True)
        maximal = []
        for _size, cov, s in covs:
            if any(cov | kept == kept for kept in maximal):
                continue
            maximal.append(cov)
            if can_cover(uncovered & ~s, budget - 1):
                return True
        if failed.get(uncovered, -1) < budget:
            failed[uncovered] = budget
        return False

    return can_cover


def solve_one(u, masks):
    sets = prepare(u, masks)
    if sets is None:
        return -1
    full = (1 << u) - 1
    if not full:
        return 0

    by_elem = [[] for _ in range(u)]
    for s in sets:
        m = s
        while m:
            bit = m & -m
            by_elem[bit.bit_length() - 1].append(s)
            m ^= bit
    # co[e]: every element some single subset covers together with e.
    co = [0] * u
    for e in range(u):
        m = 0
        for s in by_elem[e]:
            m |= s
        co[e] = m
    max_size = max(popcount(s) for s in sets)
    order = sorted(range(u), key=lambda e: popcount(co[e]))

    upper = greedy_upper(full, sets)
    start = lower_bound(full, co, order, max_size)
    can_cover = make_search(by_elem, co, order, max_size)
    for k in range(start, upper):
        if can_cover(full, k):
            return k
    return upper


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        answers.append(str(solve_one(u, masks)))
    return "\n".join(answers) + "\n"


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        stem = names[0][:-3]
        in_path = os.path.join("/input", names[0])
        out_path = os.path.join("/output", stem + ".out")
    with open(in_path, "rb") as fh:
        data = fh.read()
    result = solve_batch(data)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
