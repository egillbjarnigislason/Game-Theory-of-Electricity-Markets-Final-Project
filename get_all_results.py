"""Collect one summary row for every run folder under ``runs/``."""

import argparse
import csv
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from read_ieee_case import read_case


ROOT = Path(__file__).resolve().parent
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?inf|nan)"
FIELDS = ("Case", "Num Generators", "PoA bound", "Running Time")
SUMMARY_FIELDS: tuple[str, ...] = (
    "Run Name",
    *FIELDS,
    "Status",
    "Iterations",
    "Final Violation",
    "Wall Time (s)",
    "CPU Time (s)",
    "Peak Memory (MB)",
    "CCE PoA",
    "Joint Actions",
    "Gurobi Best Bound",
    "Gurobi PoA bound",
    "PoA p",
    "C(a_star)",
    "PoA Bound Source",
)
ITERATION_FIELDS: tuple[str, ...] = (
    "Run Name",
    "iteration",
    "elapsed_s",
    "omega",
    "lower_bound_p",
    "val",
    "oracle_bound",
    "iteration_upper_bound",
    "best_upper_bound",
)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def case_name_for(run_dir: Path, result: str) -> str:
    match = re.search(r"^Case loaded:\s*(\S+)", result, flags=re.MULTILINE)
    if match:
        return match.group(1)

    name = re.sub(r"^\d+_", "", run_dir.name)
    return re.sub(r"^\d{4}-\d{2}-\d{2}_", "", name)


def generator_count(case_name: str, case_dir: Path) -> int | None:
    case_files = list(case_dir.rglob(f"{case_name}.m"))
    if case_files:
        case = read_case(case_files[0])
        return sum(generator.Pmax > 0 for generator in case.gen)

    match = re.search(r"_(\d+)gen$", case_name)
    if match:
        return int(match.group(1))

    return None


def poa_bound(result: str) -> float | None:
    matches = re.findall(
        rf"^\s*poa_bound\b.*?:\s*{NUMBER}",
        result,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    return float(matches[-1]) if matches else None


def job_log_text(job_out_dir: Path, run_dir: Path) -> str:
    job_id = re.match(r"(\d+)_", run_dir.name)
    if job_id:
        job_log = job_out_dir / f"{job_id.group(1)}.out"
        if job_log.is_file():
            return read_text(job_log)
    return ""


def number_from(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return float(match.group(1)) if match else None


def last_number_from(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return float(matches[-1]) if matches else None


def integer_from(pattern: str, text: str) -> int | None:
    value = number_from(pattern, text)
    return int(value) if value is not None else None


def gurobi_best_bound(run_dir: Path) -> float | None:
    log_path = run_dir / "oracle_gurobi.log"
    if not log_path.is_file():
        return None

    events: list[tuple[int, str]] = []
    for line_number, line in enumerate(read_text(log_path).splitlines()):
        summary = re.search(
            rf"Best objective\s+[^,]+,\s*best bound\s+{NUMBER}",
            line,
            flags=re.IGNORECASE,
        )
        if summary:
            events.append((line_number, summary.group(1)))
            continue

        fields = line.split()
        if (
            len(fields) >= 9
            and fields[0].isdigit()
            and fields[1].isdigit()
            and re.fullmatch(r"\d+(?:\.\d+)?s", fields[-1])
        ):
            events.append((line_number, fields[-4]))

    for _, value in reversed(events):
        if not re.fullmatch(NUMBER, value, flags=re.IGNORECASE):
            continue
        try:
            bound = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid Gurobi bound {value!r} in {log_path}") from exc
        if bound.is_finite():
            exponent = bound.as_tuple().exponent
            if not isinstance(exponent, int):
                raise ValueError(f"Invalid exponent in Gurobi bound {value!r}")
            rounding_unit = Decimal(1).scaleb(exponent)
            return float(bound + 2 * rounding_unit)
    return None


def reference_poa_inputs(runs_dir: Path) -> dict[str, tuple[float, float, str]]:
    references: dict[str, tuple[bool, float, float, str]] = {}
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        result_path = run_dir / "result.txt"
        if not result_path.is_file():
            continue
        result = read_text(result_path)
        case_name = case_name_for(run_dir, result)
        costs = re.findall(r"^\s*C\(a_star\):\s*" + NUMBER, result, flags=re.MULTILINE)
        p_values = re.findall(r"Optimal p:\s*" + NUMBER, result)
        if not costs or not p_values:
            continue

        candidate = (
            poa_bound(result) is None,
            float(costs[-1]),
            float(p_values[0]),
            run_dir.name,
        )
        current = references.get(case_name)
        if current is None or candidate[0] < current[0]:
            references[case_name] = candidate

    return {
        case_name: (cost, p, run_name)
        for case_name, (_, cost, p, run_name) in references.items()
    }


def running_time(result: str, job_output: str) -> float | None:
    match = re.search(
        rf"Main algorithm finished in\s*{NUMBER}\s*seconds",
        result,
        flags=re.IGNORECASE,
    )
    if match:
        return float(match.group(1))
    return number_from(rf"Run time\s*:\s*{NUMBER}\s*sec", job_output)


def run_status(result: str, job_output: str, bound: float | None) -> str:
    if "Time limit reached before convergence" in result or "TERM_RUNLIMIT" in job_output:
        return "time limit"
    if "TERM_MEMLIMIT" in job_output:
        return "memory limit"
    if "Traceback (most recent call last):" in result:
        return "failed"

    exit_status = re.search(r"main\.py exited with status\s+(\d+)", job_output)
    job_exit = re.search(r"Exited with exit code\s+(\d+)", job_output)
    if (exit_status and int(exit_status.group(1)) != 0) or (
        job_exit and int(job_exit.group(1)) != 0
    ):
        return "failed"
    if bound is not None:
        return "converged"
    if (
        "Successfully completed" in job_output
        or (exit_status and int(exit_status.group(1)) == 0)
        or "Main algorithm finished in" in result
    ):
        return "completed (no bound)"
    return "incomplete"


def read_iteration_rows(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / "iteration_bounds.csv"
    if not path.is_file():
        return []

    with path.open(newline="", encoding="utf-8") as file:
        return [
            {
                "Run Name": run_dir.name,
                **{field: row.get(field, "") or "" for field in ITERATION_FIELDS[1:]},
            }
            for row in csv.DictReader(file)
        ]


def collect_rows(
    runs_dir: Path, case_dir: Path, job_out_dir: Path
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    rows: list[dict[str, object]] = []
    all_iterations: list[dict[str, str]] = []
    input_references = reference_poa_inputs(runs_dir)
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        result_path = run_dir / "result.txt"
        if not result_path.is_file():
            print(f"Skipping {run_dir}: no result.txt", file=sys.stderr)
            continue

        result = read_text(result_path)
        job_output = job_log_text(job_out_dir, run_dir)
        iterations = read_iteration_rows(run_dir)
        all_iterations.extend(iterations)

        case_name = case_name_for(run_dir, result)
        count = generator_count(case_name, case_dir)
        if count is None:
            print(f"Generator count unavailable for {run_dir}", file=sys.stderr)

        reported_bound = poa_bound(result)
        iteration_count = integer_from(r"^Iterations:\s*(\d+)", result)
        if iteration_count is None:
            iteration_count = (
                len(re.findall(r"^\s*Iteration:\s*\d+", result, flags=re.MULTILINE))
                or len(iterations)
                or None
            )

        violation = last_number_from(r"^\s*Val:\s*" + NUMBER, result)
        if violation is None and iterations:
            violation = number_from(NUMBER, iterations[-1].get("val", ""))

        cost_values = re.findall(
            r"^\s*C\(a_star\):\s*" + NUMBER, result, flags=re.MULTILINE
        )
        cost = float(cost_values[-1]) if cost_values else None
        p = last_number_from(r"Optimal p:\s*" + NUMBER, result)
        if p is None:
            for iteration in reversed(iterations):
                p = number_from(NUMBER, iteration.get("lower_bound_p", ""))
                if p is not None:
                    break

        reference_run = None
        reference = input_references.get(case_name)
        if reference and cost is None:
            cost = reference[0]
            reference_run = reference[2]
        if (
            reference
            and p is None
            and len(re.findall(r"^\s*Iteration:\s*\d+", result, flags=re.MULTILINE)) == 1
        ):
            p = reference[1]
            reference_run = reference[2]

        solver_bound = gurobi_best_bound(run_dir)
        gurobi_poa_bound = (
            p + solver_bound / cost
            if p is not None and solver_bound is not None and cost is not None and cost > 0
            else None
        )
        bound = reported_bound if reported_bound is not None else gurobi_poa_bound
        if reported_bound is not None:
            bound_source = "result.txt"
        elif gurobi_poa_bound is not None:
            bound_source = "Gurobi best bound"
            if reference_run:
                bound_source += f"; p/C(a_star) from same-case run {reference_run}"
        elif not (run_dir / "oracle_gurobi.log").is_file():
            bound_source = "unavailable: no Gurobi log"
        elif solver_bound is None:
            bound_source = "unavailable: no finite Gurobi bound"
        elif p is None or cost is None:
            bound_source = "unavailable: missing p or C(a_star)"
        else:
            bound_source = "unavailable"

        rows.append(
            {
                "Run Name": run_dir.name,
                "Case": case_name,
                "Num Generators": count,
                "PoA bound": bound,
                "Running Time": running_time(result, job_output),
                "Status": run_status(result, job_output, reported_bound),
                "Iterations": iteration_count,
                "Final Violation": violation,
                "Wall Time (s)": number_from(
                    rf"Run time\s*:\s*{NUMBER}\s*sec", job_output
                ),
                "CPU Time (s)": number_from(
                    rf"CPU time\s*:\s*{NUMBER}\s*sec", job_output
                ),
                "Peak Memory (MB)": number_from(
                    rf"Max Memory\s*:\s*{NUMBER}\s*MB", job_output
                ),
                "CCE PoA": number_from(
                    rf"^\s*CCE poa_bound\b.*?:\s*{NUMBER}", result
                ),
                "Joint Actions": integer_from(
                    r"Number of joint actions .*?:\s*(\d+)", result
                ),
                "Gurobi Best Bound": solver_bound,
                "Gurobi PoA bound": gurobi_poa_bound,
                "PoA p": p,
                "C(a_star)": cost,
                "PoA Bound Source": bound_source,
            }
        )
    return rows, all_iterations


def format_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def print_table(rows: list[dict[str, object]]) -> None:
    widths = {
        field: max(
            len(field),
            *(len(format_cell(row[field])) for row in rows),
        )
        for field in FIELDS
    }
    print(" | ".join(field.ljust(widths[field]) for field in FIELDS))
    print("-+-".join("-" * widths[field] for field in FIELDS))
    for row in rows:
        print(" | ".join(format_cell(row[field]).ljust(widths[field]) for field in FIELDS))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize run outcomes and export per-iteration bounds."
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--case-dir", type=Path, default=ROOT / "ieee data")
    parser.add_argument("--job-out-dir", type=Path, default=ROOT / "job_out")
    parser.add_argument("--output", type=Path, default=ROOT / "runs_summary.csv")
    parser.add_argument(
        "--iterations-output", type=Path, default=ROOT / "runs_iterations.csv"
    )
    args = parser.parse_args()

    rows, iterations = collect_rows(args.runs_dir, args.case_dir, args.job_out_dir)
    print_table(rows)

    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} runs to {args.output}")
    unfinished_count = sum(row["Status"] != "converged" for row in rows)
    estimated_count = sum(
        row["Status"] != "converged" and row["Gurobi PoA bound"] is not None
        for row in rows
    )
    print(
        f"Calculated Gurobi-based PoA bounds for {estimated_count} "
        f"of {unfinished_count} non-converged runs."
    )

    with args.iterations_output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ITERATION_FIELDS)
        writer.writeheader()
        writer.writerows(iterations)
    print(f"Saved {len(iterations)} iteration rows to {args.iterations_output}")


if __name__ == "__main__":
    main()