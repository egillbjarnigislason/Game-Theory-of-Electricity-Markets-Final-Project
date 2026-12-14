"""Plot recorded PoA bounds against the number of players in each run."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FormatStrFormatter,
    FuncFormatter,
    LogLocator,
    MultipleLocator,
)


ROOT = Path(__file__).resolve().parents[1]
MAX_PLAYERS = 20
MAX_POA_BOUND = 5
EXCLUDED_CASES = {"case_ieee30", "case57"}
PANDAPOWER_LABEL_OFFSETS = {
    "case5": ((-7, 8), "right"),
    "case6ww": ((7, 7), "left"),
    "case9": ((7, 7), "left"),
    "case14": ((7, 8), "left"),
    "case30": ((-7, 12), "right"),
    "case39": ((7, 12), "left"),
    "case57": ((7, -12), "left"),
    "case24_ieee_rts": ((-30, 35), "right"),
    "case_illinois200": ((8, -12), "left"),
    "case145": ((7, -12), "left"),
}
ALL_RUN_LABEL_OFFSETS = {
    "case5": ((20, 55), "left"),
    "case14": ((30, 75), "left"),
    "case30": ((20, 25), "left"),
    "case39": ((25, 40), "left"),
}
COLORS = {
    "PGLib case14": "#2E86DE",
    "PGLib case30": "#1ABC9C",
    "PGLib case57": "#F0A500",
    "PGLib case118": "#168A3B",
    "PGLib case118 (modified)": "#65A765",
    "PGLib case162": "#6C4CE2",
    "PGLib case162 (modified)": "#9A83E8",
    "PGLib case300": "#C62828",
    "PGLib case300 (modified)": "#E64B55",
    "PGLib case24": "#1593A5",
    "PGLib case73": "#8C6D31",
    "Pandapower cases": "#555555",
}


def series_name(case: str) -> str:
    if not case.startswith("pglib_opf_"):
        return "Pandapower cases"

    match = re.match(r"pglib_opf_case(\d+)_", case)
    if not match:
        return "Pandapower cases"

    number = match.group(1)
    if number in {"118", "162"}:
        base_case = case in {
            "pglib_opf_case118_ieee",
            "pglib_opf_case162_ieee_dtc",
        }
        suffix = "" if base_case else " (modified)"
    elif number == "300":
        suffix = "" if case == "pglib_opf_case300_ieee" else " (modified)"
    else:
        suffix = ""
    return f"PGLib case{number}{suffix}"


def recent_player_counts(csv_path: Path) -> dict[str, float]:
    if not csv_path.is_file():
        return {}

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"case", "players"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{csv_path} is missing columns: {', '.join(sorted(missing))}"
            )
        return {
            row["case"]: float(row["players"])
            for row in reader
            if row.get("case") and row.get("players")
        }


def read_points(
    csv_path: Path,
    recent_csv_path: Path,
    max_players: float | None = MAX_PLAYERS,
    max_bound: float | None = MAX_POA_BOUND,
) -> dict[str, list[dict[str, object]]]:
    required = {"Case", "Num Generators", "PoA bound", "Status"}
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    fallback_players = recent_player_counts(recent_csv_path)

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{csv_path} is missing columns: {', '.join(sorted(missing))}"
            )

        for row in reader:
            if row["Case"] in EXCLUDED_CASES:
                continue
            try:
                player_value = row["Num Generators"] or fallback_players.get(
                    row["Case"]
                )
                players = float(player_value)
                bound = float(row["PoA bound"])
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(players)
                or not math.isfinite(bound)
                or players <= 0
                or bound <= 0
                or (max_players is not None and players > max_players)
                or (max_bound is not None and bound > max_bound)
            ):
                continue

            grouped[series_name(row["Case"])].append(
                {
                    "case": row["Case"],
                    "players": players,
                    "bound": bound,
                    "final": row["Status"].strip().lower() == "converged",
                    "run": row.get("Run Name", ""),
                }
            )

    if not grouped:
        raise ValueError(
            f"No rows with a positive player count and PoA bound in {csv_path}"
        )
    return grouped


def plot_bounds(
    csv_path: Path,
    recent_csv_path: Path,
    output_path: Path,
    all_runs: bool = False,
) -> None:
    grouped = read_points(
        csv_path,
        recent_csv_path,
        max_players=None if all_runs else MAX_PLAYERS,
        max_bound=None if all_runs else MAX_POA_BOUND,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 7))
    plotted_bounds = []
    plotted_players = []
    for label in COLORS:
        points = grouped.get(label)
        if not points:
            continue

        by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
        for point in points:
            by_case[point["case"]].append(point)

        for case, runs in by_case.items():
            converged_runs = [run for run in runs if run["final"]]
            representative_runs = converged_runs or runs
            player_counts = {run["players"] for run in runs}
            if len(player_counts) != 1:
                raise ValueError(f"Case {case} has inconsistent player counts")

            players = runs[0]["players"]
            bound = math.fsum(run["bound"] for run in representative_runs) / len(
                representative_runs
            )
            plotted_bounds.append(bound)
            plotted_players.append(players)
            ax.scatter(
                players,
                bound,
                s=70,
                marker="o",
                facecolors=COLORS[label] if converged_runs else "white",
                edgecolors=COLORS[label],
                linewidths=1.8,
                zorder=3,
            )
            if label == "Pandapower cases":
                offset, alignment = PANDAPOWER_LABEL_OFFSETS.get(
                    case, ((7, 6), "left")
                )
                if all_runs:
                    offset, alignment = ALL_RUN_LABEL_OFFSETS.get(
                        case, (offset, alignment)
                    )
                annotation_options = (
                    {
                        "arrowprops": {
                            "arrowstyle": "-",
                            "color": "#777777",
                            "linewidth": 0.6,
                        }
                    }
                    if all_runs and max(abs(offset[0]), abs(offset[1])) > 14
                    else {}
                )
                ax.annotate(
                    case,
                    (players, bound),
                    xytext=offset,
                    textcoords="offset points",
                    ha=alignment,
                    va="center",
                    fontsize=8,
                    color="#333333",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.8,
                        "pad": 1,
                    },
                    **annotation_options,
                )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=COLORS[label],
            markeredgecolor=COLORS[label],
            label=label,
        )
        for label in COLORS
        if grouped.get(label)
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.77, 0.98),
        frameon=False,
        title="Case",
    )
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=8,
                markerfacecolor="#555555",
                markeredgecolor="#555555",
                label="Converged",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=8,
                markerfacecolor="white",
                markeredgecolor="#555555",
                label="Interim bound",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.77, 0.02),
        frameon=False,
        title="Run status",
    )

    ax.set_xlim(
        0,
        math.ceil(max(plotted_players) * 1.05) if all_runs else MAX_PLAYERS + 0.5,
    )
    top_padding = 1.15 if all_runs else 1.05
    ax.set_ylim(1, max(1.05, max(plotted_bounds) * top_padding))
    ax.xaxis.set_major_locator(MultipleLocator(10 if all_runs else 1))
    if all_runs:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("Number of players")
    ax.set_ylabel("PoA bound")
    title = "PoA bounds for all runs" if all_runs else (
        "PoA bounds by number of players (players <= 20, bound <= 5)"
    )
    ax.set_title(title)
    ax.grid(axis="y", which="major", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(
        0.1,
        0.015,
        "One dot per case: mean converged bound when available, otherwise mean interim "
        "bound. Filled = converged; open = interim. Runs without a bound are omitted.",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 0.74, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "runs_summary.csv")
    parser.add_argument(
        "--recent-input", type=Path, default=ROOT / "runs_recent_summary.csv"
    )
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="include all runs with a valid player count and PoA bound",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output_path = args.output or ROOT / "results" / (
        "poa_bounds_all_runs.pdf" if args.all_runs else "poa_bounds.pdf"
    )
    plot_bounds(args.input, args.recent_input, output_path, all_runs=args.all_runs)
    print(f"Saved PoA bound plot to {output_path}")


if __name__ == "__main__":
    main()
