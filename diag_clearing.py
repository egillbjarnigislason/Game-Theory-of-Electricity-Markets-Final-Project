"""Diagnose Gurobi "sub-optimal" failures in the market clearing (market_clear.runModel -> status 'other').

Replays the market clearings main.py does for one case, in the same order and with the same random bids
(random.seed(10), same H_subset), up to and including the first golden-search step:
    C(a_star), then for every a in H: C(a) and the w = 1 replacements, then the replacements at omega_1 and omega_2.
Every joint bid is solved twice with Gurobi (Threads 4, as in the jobs):
    plain : the model exactly as market_constraints.build_constraints builds it (all bus angles free)
    ref   : the same model with the reference bus angle fixed to 0 (type-3 bus of the case file)
For the first failures it saves the Gurobi log and tries other settings on the failing problem.

usage, from the repo root:
    python -u diag_clearing.py "ieee data/modified cases/case300_modified/pglib_opf_case300_ieee_16gen.m" [max_solves]
Output: printed summary, plus logs in diag_out/<case name>/
"""
import math
import os
import random
import sys
import time

import pyomo.environ as pyo

from read_ieee_case import read_case
from market_constraints import build_constraints

ALTERNATIVES = [
    {"NumericFocus": 3},
    {"BarHomogeneous": 1},
    {"Method": 1},            # dual simplex on the QP, no barrier
]
MAX_DETAILED = 5              # failures per model that get a saved log and the alternative settings


def bid_sequence(case, subset_size=10):
    """The joint bids main.py clears, in main.py's order (identical setup code, so identical random numbers)."""
    random.seed(10)
    players = [g for g, gen in enumerate(case.gen) if gen.Pmax > 0]
    min_a, min_b = 10 ** -3, 10 ** -3
    max_a = max(0.7, 10 * max([case.gencost[g].params[-3] for g in players]))
    max_b = max(120, 10 * max([case.gencost[g].params[-2] for g in players]))
    omega_left = min_b / min([case.gencost[g].params[-2] for g in players if case.gencost[g].params[-2] > 0])
    omega_right = max_b / max([case.gencost[g].params[-2] for g in players if case.gencost[g].params[-2] > 0])
    H_subset = set([tuple([(random.uniform(min_a, max_a), random.uniform(min_b, max_b)) if g in players else (min_a, min_b)
                           for g in range(len(case.gen))]) for i in range(subset_size)])
    a_star = tuple([tuple([case.gencost[g].params[-3], case.gencost[g].params[-2]]) for g in range(len(case.gen))])

    def replace(a, i, w):
        a = list(a); a[i] = tuple(w * v for v in a_star[i]); return tuple(a)

    golden = (math.sqrt(5) - 1) / 2
    om1 = omega_right - golden * (omega_right - omega_left)
    om2 = omega_left + golden * (omega_right - omega_left)
    seq = [("a_star", a_star)]
    H = list(H_subset)
    for h, a in enumerate(H):
        seq.append((f"H[{h}]", a))
        seq += [(f"H[{h}] gen {i} at w=1", replace(a, i, 1.0)) for i in players]
    for name, w in (("omega_1", om1), ("omega_2", om2)):
        for h, a in enumerate(H):
            seq += [(f"H[{h}] gen {i} at {name}={w:.4f}", replace(a, i, w)) for i in players]
    seen, out = set(), []
    for label, a in seq:                       # main.py caches results, so a repeated bid is not solved again
        if a not in seen:
            seen.add(a); out.append((label, a))
    return out, players


def solve(m, a, options=None, logfile=None):
    m.obj = pyo.Objective(expr=sum(a[g][0] * m.x[g] ** 2 + a[g][1] * m.x[g] for g in m.G), sense=pyo.minimize)
    solver = pyo.SolverFactory("gurobi")
    solver.options["Threads"] = 4
    for k, v in (options or {}).items():
        solver.options[k] = v
    if logfile:
        solver.options["LogFile"] = logfile
    try:
        results = solver.solve(m, load_solutions=False)
        status = str(results.solver.termination_condition)
        message = str(results.solver.message or "")
    except Exception as error:                 # e.g. pyomo refusing an 'aborted' result
        status, message = "error", str(error)[:120]
    m.del_component(m.obj)
    return status, message


def main():
    case_file = sys.argv[1]
    max_solves = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    case = read_case(case_file)
    name = os.path.splitext(os.path.basename(case_file))[0]
    out_dir = os.path.join("diag_out", name)
    os.makedirs(out_dir, exist_ok=True)

    seq, players = bid_sequence(case)
    seq = seq[:max_solves]
    ref_buses = [b.bus_i for b in case.bus if b.type == 3]
    ref = ref_buses[0] if ref_buses else case.bus[0].bus_i
    models = {"plain": build_constraints(case), "ref": build_constraints(case)}
    models["ref"].theta[ref].fix(0)
    print(f"{name}: {len(players)} players, {len(seq)} distinct joint bids to clear, reference bus for 'ref' = {ref}", flush=True)

    fails = {"plain": [], "ref": []}
    start = time.time()
    for n, (label, a) in enumerate(seq, 1):
        for key, m in models.items():
            status, message = solve(m, a)
            if status != "optimal":
                fails[key].append(label)
                print(f"  [{key}] solve {n} ({label}): '{status}' {message}", flush=True)
                if len(fails[key]) <= MAX_DETAILED:
                    log = os.path.join(out_dir, f"{key}_fail{len(fails[key])}.log")
                    solve(m, a, logfile=log)
                    tried = [f"{opts} -> {solve(m, a, opts)[0]}" for opts in ALTERNATIVES]
                    other = "ref" if key == "plain" else "plain"
                    tried.append(f"same bid on the '{other}' model -> {solve(models[other], a)[0]}")
                    print(f"      log: {log}\n      " + "\n      ".join(tried), flush=True)
        if n % 100 == 0:
            print(f"  ... {n}/{len(seq)} done, {time.time() - start:.0f} s, failures plain {len(fails['plain'])}, ref {len(fails['ref'])}", flush=True)

    print(f"\nSUMMARY {name}: {len(seq)} clearings in {time.time() - start:.0f} s")
    for key in models:
        print(f"  {key:>5}: {len(fails[key])} non-optimal" + (f" (first: {fails[key][0]})" if fails[key] else ""))


if __name__ == "__main__":
    main()
