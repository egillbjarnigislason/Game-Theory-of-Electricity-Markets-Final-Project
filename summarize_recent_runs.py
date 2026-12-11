"""Summarize the runs in runs/ from a given date on (default 2026-12-08): one row per run.

Reads, per run folder  runs/<jobid>_<YYYY-MM-DD>_<case name>/ :
  result.txt            header (node, CPU, case, soft limit, start), C(a*), epsilon, iterations, bounds, status
  iteration_bounds.csv  per-iteration bounds (only completed iterations)
  oracle_gurobi.log     separation-oracle solves; for a solve that never finished: its last bound, incumbent, nodes, hours
  job_out/<jobid>.out   (if present) EXTRA_ARGS, LSF end reason, run time, max memory
and the case itself (buses, branches, generators, players, demand, capacity) via read_ieee_case.read_case.
pandapower cases (e.g. "iceland") need pandapower installed; otherwise those columns stay empty.

usage, from the repo root:   python summarize_recent_runs.py [--since 2026-12-08] [--out runs_recent_summary.csv]
"""
import argparse
import csv
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from read_ieee_case import read_case

FOLDER = re.compile(r"^(\d+)_(\d{4}-\d{2}-\d{2})_(.+)$")


def num(pattern, text, last=False, cast=float):
    hits = re.findall(pattern, text, re.M)
    if not hits:
        return None
    value = hits[-1] if last else hits[0]
    try:
        return cast(value)
    except ValueError:
        return None


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def case_info(case_arg, cache={}):
    if case_arg in cache:
        return cache[case_arg]
    info = {}
    if case_arg:
        try:
            case = read_case(case_arg)
            players = [g for g in case.gen if g.Pmax > 0]
            info = dict(buses=len(case.bus), branches=len(case.branch), generators=len(case.gen), players=len(players),
                        demand_MW=round(sum(b.Pd for b in case.bus), 1), capacity_MW=round(sum(g.Pmax for g in players), 1))
        except Exception as error:                      # e.g. pandapower not installed
            info = dict(case_read_error=str(error)[:80])
    if case_arg and os.path.isfile(case_arg):
        info["source"] = "modified" if "modified cases" in case_arg else "PGLib file"
    elif case_arg:
        info["source"] = "pandapower"
    cache[case_arg] = info
    return info


def oracle_info(log):
    """Status of the last separation-oracle solve in oracle_gurobi.log."""
    blocks = log.split("Optimize a model")
    out = dict(oracle_solves=len(blocks) - 1)
    if len(blocks) < 2:
        return out
    last = blocks[-1]
    finished = bool(re.search(r"^(Optimal solution found|Optimization achieved user objective limit|Time limit reached|"
                              r"Model is infeasible|Solve interrupted|Interrupt request received)", last, re.M))
    out["last_oracle_finished"] = finished
    out["oracle_root_bound"] = num(r"Root relaxation: objective ([-\d.e+]+)", last)
    progress = []
    for line in last.splitlines():
        t = line.split()
        if len(t) >= 8 and t[-1].endswith("s") and re.fullmatch(r"[\d.]+s", t[-1]) and t[0].lstrip("H*").isdigit():
            progress.append(t)
    if progress:
        t = progress[-1]
        out["oracle_nodes"] = int(t[0].lstrip("H*"))
        out["oracle_hours"] = round(float(t[-1][:-1]) / 3600, 2)
        try:
            out["oracle_last_bound"] = float(t[-4])
        except ValueError:
            pass
        incumbents = [p[-5] for p in progress if p[-5] != "-"]
        out["oracle_incumbent"] = incumbents[-1] if incumbents else "none"
    return out


def summarize(folder):
    m = FOLDER.match(os.path.basename(folder))
    job, date, name = m.groups()
    res = read(os.path.join(folder, "result.txt"))
    row = dict(job=job, date=date, run=name)

    head = re.search(r"^Job \d+ on (\S+), cores=(\d+), case='([^']*)', soft limit=([\d.]+)s(?:, started (.*))?$", res, re.M)
    if head:
        row.update(node=head.group(1), cores=int(head.group(2)), case=head.group(3), soft_limit_s=float(head.group(4)),
                   started=head.group(5) or "")
    cpu = re.search(r"^CPU model: (.*?)(?:, instruction set.*)?$", res, re.M)
    row["cpu"] = cpu.group(1) if cpu else ""
    row["gurobi"] = num(r"^Gurobi Optimizer version (\S+)", res, cast=str) or ""
    row.update(case_info(row.get("case")))

    jo = read(os.path.join("job_out", f"{job}.out"))
    if jo:
        row["extra_args"] = num(r'^EXTRA_ARGS="([^"]*)"', jo, cast=str) or ""
        row["lsf_end"] = ("completed" if "Successfully completed" in jo else
                          "run limit (killed)" if "TERM_RUNLIMIT" in jo else
                          "killed by user" if "TERM_OWNER" in jo else
                          "memory limit (killed)" if "TERM_MEMLIMIT" in jo else
                          "exited" if "Exited with" in jo else "")
        row["lsf_run_time_s"] = num(r"Run time :\s+([\d.]+) sec", jo)
        row["lsf_max_mem_MB"] = num(r"Max Memory :\s+([\d.]+) MB", jo)

    C = num(r"^C\(a_star\):\s+([-\d.e+]+)", res)
    eps = num(r"^epsilon:\s+([-\d.e+]+)", res)
    row.update(C_a_star=C, epsilon=eps)
    row["iterations_started"] = len(re.findall(r"^Iteration:\s+\d+", res, re.M))
    row["iterations_done"] = num(r"^Iterations:\s+(\d+)", res, cast=int)
    row["golden_search_s_first"] = num(r"^Golden search finished in\s+([\d.]+)", res)
    row["omega_last"] = num(r"Optimal omega:\s+([-\d.e+]+)", res, last=True)
    row["p_lower_last"] = num(r"Optimal p:\s+([-\d.e+]+)", res, last=True)
    row["poa_bound_oracle"] = num(r"^poa_bound \(using oracle upper bound\):\s+([-\d.e+]+)", res)
    row["poa_bound_epsilon"] = num(r"^poa_bound \(using epsilon\):\s+([-\d.e+]+)", res)
    row["main_finished_s"] = num(r"^Main algorithm finished in\s+([\d.]+)", res)
    row["clearing_retries"] = res.count("[market clearing retried")
    tb = re.findall(r"^(\w*Error: .*)$", res, re.M)
    row["error"] = tb[-1][:120] if "Traceback" in res and tb else ""

    rows = list(csv.DictReader(open(os.path.join(folder, "iteration_bounds.csv")))) if os.path.isfile(
        os.path.join(folder, "iteration_bounds.csv")) else []
    row["csv_iterations"] = len(rows)
    best = min((float(r["best_upper_bound"]) for r in rows if r.get("best_upper_bound") not in (None, "", "nan")), default=None)

    row.update(oracle_info(read(os.path.join(folder, "oracle_gurobi.log"))))
    # bound for an oracle solve that never finished: p of that iteration + oracle bound / C(a*)  (a valid upper bound)
    if row.get("last_oracle_finished") is False and row.get("oracle_last_bound") is not None and C and row["p_lower_last"]:
        stuck_bound = row["p_lower_last"] + row["oracle_last_bound"] / C
        best = stuck_bound if best is None else min(best, stuck_bound)
    row["upper_bound_best"] = best
    row["lower_bound_p"] = row["p_lower_last"]

    if row["error"]:
        status = "crashed"
    elif "Time limit reached before convergence" in res:
        status = "soft time limit"
    elif row["poa_bound_oracle"] is not None or row["poa_bound_epsilon"] is not None:
        status = "converged"
    elif row.get("last_oracle_finished") is False:
        status = "stopped in oracle" if row.get("lsf_end") else "in oracle (killed or still running)"
    else:
        status = "incomplete (killed or still running)"
    row["status"] = status
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-08", help="first run date to include, YYYY-MM-DD")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs_recent_summary.csv")
    args = ap.parse_args()

    folders = sorted(f for f in glob.glob(os.path.join(args.runs, "*"))
                     if os.path.isdir(f) and FOLDER.match(os.path.basename(f)) and FOLDER.match(os.path.basename(f)).group(2) >= args.since)
    rows = [summarize(f) for f in folders]
    if not rows:
        print(f"no run folders dated {args.since} or later in {args.runs}/")
        return
    columns = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    fmt = lambda v, d=4: "" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
    print(f"{'job':<9}{'date':<11}{'run':<36}{'players':>8}{'buses':>6}{'iters':>6}  {'lower p':>8}{'upper':>8}  status")
    for r in rows:
        print(f"{r['job']:<9}{r['date']:<11}{r['run'][:35]:<36}{fmt(r.get('players')):>8}{fmt(r.get('buses')):>6}"
              f"{fmt(r.get('iterations_started')):>6}  {fmt(r.get('lower_bound_p')):>8}{fmt(r.get('upper_bound_best'), 3):>8}  {r['status']}")
    print(f"\n{len(rows)} runs -> {args.out}  ({len(columns)} columns)")


if __name__ == "__main__":
    main()
