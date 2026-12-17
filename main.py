import os
import sys

# Futoshiki Blitz: Fastest Inequality Grid Solver.
# Free entry ($0.00 verified on detail + API),
# $2 / 3 places, final 2026-12-21 08:00 WIB.
# Contract: /input/<id>.in holds T puzzles
# (1..32); each is 'N K' (4 <= N <= 8), N rows
# of givens (0 = empty), then K constraints
# 'r1 c1 r2 c2' meaning grid[r1][c1] is strictly
# less than grid[r2][c2]. Every row and column
# holds 1..N once; the solution is unique.
# Output the solved grids, space-separated rows,
# to /output/<id>.out. Fastest correct wins.
#
# Solver notes (constraint-propagation method):
# - Bitmask domains: row/col used-masks make a
#   cell's Latin candidates one AND operation.
# - Inequality chains bound each cell before
#   search: lo = 1 + longest less-than chain
#   ending at the cell, hi = N - longest chain
#   starting there. A cell in a chain of length
#   L can never take the L smallest/largest
#   values, so its domain is pre-clipped.
# - MRV branching: always fill the empty cell
#   with fewest candidates (popcount), checking
#   assigned inequality neighbours on placement.
#   Unique solutions + MRV keep the tree tiny.
# Revision: neighbour bounds are folded into the
# candidate mask during MRV scoring itself (not
# after choosing), so a cell squeezed to zero by
# an assigned neighbour fails the branch at once
# instead of being discovered one level deeper.

sys.setrecursionlimit(10000)


def solve_one(n, grid, cons):
    full = (1 << n) - 1
    less = [[] for _ in range(n * n)]    # cells that must exceed i
    greater = [[] for _ in range(n * n)]  # cells that must be below i
    for a, b in cons:
        less[a].append(b)
        greater[b].append(a)

    # Longest chain ending/starting at each cell (DAG: a cycle
    # would make the puzzle unsatisfiable, brief says unique).
    depth_below = [-1] * (n * n)
    depth_above = [-1] * (n * n)

    def below(i):
        if depth_below[i] < 0:
            depth_below[i] = 0
            for j in greater[i]:
                depth_below[i] = max(depth_below[i], below(j) + 1)
        return depth_below[i]

    def above(i):
        if depth_above[i] < 0:
            depth_above[i] = 0
            for j in less[i]:
                depth_above[i] = max(depth_above[i], above(j) + 1)
        return depth_above[i]

    # Domain clip mask per cell from chain bounds.
    clip = [0] * (n * n)
    for i in range(n * n):
        lo = below(i)          # values below lo+1 impossible
        hi = n - above(i)      # values above hi impossible
        mask = 0
        for v in range(lo, hi):
            mask |= 1 << v
        clip[i] = mask

    rows = [0] * n
    cols = [0] * n
    cells = grid[:]
    empties = []
    for i, v in enumerate(cells):
        if v:
            bit = 1 << (v - 1)
            rows[i // n] |= bit
            cols[i % n] |= bit
        else:
            empties.append(i)

    def search(left):
        if not left:
            return True
        # MRV: pick the empty cell with fewest candidates.
        best_i = -1
        best_mask = 0
        best_count = n + 1
        for i in left:
            mask = full & ~rows[i // n] & ~cols[i % n] & clip[i]
            # Assigned neighbours tighten the bound further.
            for j in greater[i]:
                if cells[j]:
                    mask &= ~((1 << cells[j]) - 1)
            for j in less[i]:
                if cells[j]:
                    mask &= (1 << (cells[j] - 1)) - 1
            count = bin(mask).count("1")
            if count == 0:
                return False
            if count < best_count:
                best_count = count
                best_i = i
                best_mask = mask
                if count == 1:
                    break
        rest = [i for i in left if i != best_i]
        r, c = divmod(best_i, n)
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            cells[best_i] = bit.bit_length()
            rows[r] |= bit
            cols[c] |= bit
            if search(rest):
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            cells[best_i] = 0
        return False

    search(empties)
    return cells


def solve(data):
    nums = list(map(int, data.split()))
    pos = 0
    out = []
    for _ in range(nums[pos]):
        pos += 1
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        solved = solve_one(n, grid, cons)
        for r in range(n):
            out.append(" ".join(
                str(solved[r * n + c]) for c in range(n)))
    return "\n".join(out) + "\n"


os.makedirs("/output", exist_ok=True)
for name in os.listdir("/input"):
    if name.endswith(".in"):
        with open("/input/" + name, "rb") as f:
            result = solve(f.read())
        with open("/output/" + name[:-3] + ".out", "w") as f:
            f.write(result)
