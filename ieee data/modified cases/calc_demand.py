import os, sys

# ---- set this: the modified case whose demand should be overwritten ----
MODIFIED_FILE = "ieee data/modified cases/pglib_opf_case162_ieee_dtc_11gen.m"
ORIGINAL_FILE = "ieee data/pglib_opf_case162_ieee_dtc.m"
# -------------------------------------------------------------------------

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # repo root (script is in ieee data/modified cases/)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from read_ieee_case import read_case

orig = read_case(ORIGINAL_FILE)
red = read_case(MODIFIED_FILE)

# capacity based: fraction of the original generator capacity that is still on
frac = sum(g.Pmax for g in red.gen if g.Pmax > 0) / sum(g.Pmax for g in orig.gen if g.Pmax > 0)
orig_pd = {b.bus_i: b.Pd for b in orig.bus}          # always scale the ORIGINAL demand, so re-running gives the same result

# overwrite the Pd column (3rd column of mpc.bus) in the modified file
lines, in_bus = [], False
for line in open(MODIFIED_FILE):
    s = line.strip()
    if s.startswith("mpc.bus = ["):
        in_bus = True
    elif in_bus and s.startswith("];"):
        in_bus = False
    elif in_bus and s and not s.startswith("%"):
        data, comment = line.split(";", 1)
        cols = data.split()
        cols[2] = f"{orig_pd[int(cols[0])] * frac:.4f}"
        line = "\t" + "\t ".join(cols) + ";" + comment
    lines.append(line)
open(MODIFIED_FILE, "w").writelines(lines)

new = read_case(MODIFIED_FILE)
cap, dem = sum(g.Pmax for g in new.gen), sum(b.Pd for b in new.bus)
print(f"frac {frac:.4f}: demand {sum(orig_pd.values()):.2f} -> {dem:.2f} MW, capacity {cap:.1f} MW, ratio {cap / dem:.2f}")
if cap < dem:
    print("WARNING: capacity is below demand, the market will be infeasible")