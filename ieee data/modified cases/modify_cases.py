"""Build reduced-player versions of a PGLib case (default: case300, 57 players -> 13 ... 56 players).

Builds on calc_demand.py. For every step k = MIN_PLAYERS ... MAX_PLAYERS it
  1. keeps the first k players of a FIXED order (nothing random; each case is the previous one plus one more generator),
  2. sets Pmax = 0 for the players that are not kept (the matching gencost row stays where it is),
  3. multiplies every bus demand Pd by  (capacity of kept players) / (capacity of all players in the original),
  4. writes pglib_opf_case300_ieee_<k>gen.m into OUT_DIR. Everything else, including the header comment, is copied unchanged.
Then every written file is re-read and checked, and (if scipy is installed) tested for feasibility with an LP.
"""
import os, re, sys, math, dataclasses

# ---- settings -------------------------------------------------------------
ORIGINAL_FILE = "ieee data/pglib_opf_case118_ieee.m"
OUT_DIR = "ieee data/modified cases/case118_modified"
OUT_NAME = "pglib_opf_case300_ieee_{k}gen.m"       # {k} = number of players
MIN_PLAYERS = 11
MAX_PLAYERS = 18
# order in which generators are added: "pmax_desc" = largest first (ties: file order), "file" = order of the generator table
ORDER = "pmax_desc"
THIN_MARGIN = 0.05            # warn if the scale is within 5% of the largest feasible scale
# ---------------------------------------------------------------------------

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # repo root (script is in ieee data/modified cases/)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from read_ieee_case import read_case

try:
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def replace_field(line, n, new):
    """Replace the n-th (0-based) field of a MATPOWER data row, keeping all spacing and the trailing '; % comment'."""
    data, sep, comment = line.partition(";")
    a, b = [m.span() for m in re.finditer(r"\S+", data)][n]
    return data[:a] + new + data[b:] + sep + comment


def max_scale(case, pd0):
    """Largest lam such that demand = lam * original Pd can be served by the generators with Pmax > 0 (DC model, same
    constraints as market_constraints.py: capacity, line ratings, angle limits). Returns None if even lam = 0 fails."""
    gens = [g for g, gen in enumerate(case.gen) if gen.Pmax > 0]
    buses = [b.bus_i for b in case.bus]; bidx = {b: i for i, b in enumerate(buses)}
    nG, nB, nL = len(gens), len(buses), len(case.branch)
    it, iff, il = nG, nG + nB, nG + nB + nL; n = il + 1
    Aeq = lil_matrix((nL + nB, n)); beq = np.zeros(nL + nB); Aub = []; bub = []
    bounds = [(0, case.gen[g].Pmax) for g in gens] + [(None, None)] * (nB + nL) + [(0, None)]
    r = 0
    for l, br in enumerate(case.branch):
        if not br.status:
            Aeq[r, iff + l] = 1; r += 1; continue
        tap = br.ratio if br.ratio else 1.0
        sus = case.baseMVA / (br.x * tap); ps = math.radians(br.angle)
        Aeq[r, iff + l] = 1; Aeq[r, it + bidx[br.fbus]] = -sus; Aeq[r, it + bidx[br.tbus]] = sus; beq[r] = -sus * ps; r += 1
        row = np.zeros(n); row[it + bidx[br.fbus]] = 1; row[it + bidx[br.tbus]] = -1
        Aub.append(row); bub.append(math.radians(br.angmax)); Aub.append(-row); bub.append(-math.radians(br.angmin))
        if br.rateA > 0:
            bounds[iff + l] = (-br.rateA, br.rateA)
    for bus in case.bus:
        for k, g in enumerate(gens):
            if case.gen[g].bus == bus.bus_i: Aeq[r, k] = 1
        for l, br in enumerate(case.branch):
            if br.fbus == bus.bus_i: Aeq[r, iff + l] -= 1
            if br.tbus == bus.bus_i: Aeq[r, iff + l] += 1
        Aeq[r, il] = -pd0[bus.bus_i]; r += 1
    c = np.zeros(n); c[il] = -1
    res = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=Aeq.tocsr(), b_eq=beq, bounds=bounds, method="highs")
    return res.x[il] if res.status == 0 else None


orig = read_case(ORIGINAL_FILE)
players = [g for g, gen in enumerate(orig.gen) if gen.Pmax > 0]            # generator table order
order = sorted(players, key=lambda g: (-orig.gen[g].Pmax, g)) if ORDER == "pmax_desc" else list(players)
total_cap = sum(orig.gen[g].Pmax for g in players)
orig_pd = {b.bus_i: b.Pd for b in orig.bus}
lines = open(ORIGINAL_FILE).readlines()
asd = dataclasses.asdict
os.makedirs(OUT_DIR, exist_ok=True)

print(f"{ORIGINAL_FILE}: {len(players)} players, capacity {total_cap:.0f} MW, demand {sum(orig_pd.values()):.1f} MW, order = {ORDER}")
print(f"{'players':>7} {'capacity':>9} {'scale':>7} {'demand':>9} {'max scale':>9} {'margin':>7}  status")
for k in range(MIN_PLAYERS, MAX_PLAYERS + 1):
    kept = set(order[:k])
    frac = sum(orig.gen[g].Pmax for g in kept) / total_cap                   # capacity based

    out, block, gi = [], None, 0
    for line in lines:
        s = line.strip()
        if s.startswith("mpc.bus = ["): block = "bus"
        elif s.startswith("mpc.gen = ["): block = "gen"
        elif block and s.startswith("];"): block = None
        elif block and s and not s.startswith("%"):
            fields = s.split(";")[0].split()
            if block == "bus":
                line = replace_field(line, 2, f"{orig_pd[int(fields[0])] * frac:.4f}")       # Pd
            else:
                assert int(fields[0]) == orig.gen[gi].bus, "generator rows are out of order"
                if gi in players and gi not in kept:
                    line = replace_field(line, 8, "0")                                       # Pmax
                gi += 1
        out.append(line)
    path = os.path.join(OUT_DIR, OUT_NAME.format(k=k))
    with open(path, "w") as f:
        f.writelines(out)

    # re-read and check: only Pmax of removed players and Pd of the buses may differ from the original
    new = read_case(path)
    assert sum(g.Pmax > 0 for g in new.gen) == k, "wrong number of players"
    assert all({**asd(a), "Pmax": 0} == {**asd(b), "Pmax": 0} for a, b in zip(new.gen, orig.gen))
    assert all(a.Pmax in (0, b.Pmax) for a, b in zip(new.gen, orig.gen))
    assert [asd(x) for x in new.branch] == [asd(x) for x in orig.branch]
    assert [asd(x) for x in new.gencost] == [asd(x) for x in orig.gencost]
    assert all({**asd(a), "Pd": 0} == {**asd(b), "Pd": 0} for a, b in zip(new.bus, orig.bus))
    cap = sum(g.Pmax for g in new.gen); dem = sum(b.Pd for b in new.bus)
    assert abs(dem - frac * sum(orig_pd.values())) < 1e-2 * len(new.bus)

    if HAVE_SCIPY:
        lam = max_scale(new, orig_pd)
        margin = None if lam is None else (lam - frac) / lam
        status = "INFEASIBLE" if lam is None or frac > lam else ("OK" if margin >= THIN_MARGIN else "thin margin")
        print(f"{k:>7} {cap:>9.0f} {frac:>7.4f} {dem:>9.1f} {('-' if lam is None else f'{lam:.4f}'):>9} "
              f"{('-' if margin is None else f'{100 * margin:.1f}%'):>7}  {status}")
    else:
        print(f"{k:>7} {cap:>9.0f} {frac:>7.4f} {dem:>9.1f}   (feasibility not checked: install scipy)")

print(f"\nwrote {MAX_PLAYERS - MIN_PLAYERS + 1} files to {OUT_DIR}")
