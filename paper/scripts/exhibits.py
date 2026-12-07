"""Build the paper exhibits from archived summaries, benchmark sets and recipe DAGs."""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
LOG = (ROOT / "notes/paper_log.md").read_text()
METHOD = (ROOT / "notes/method_explained.md").read_text()
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
BLUE, ORANGE = "#174B68", "#AC4D24"


def experiment(number):
    return LOG.split(f"### E-{number} (", 1)[1].split("\n### ", 1)[0]


def save(fig, name):
    fig.savefig(PAPER / "figs" / (name + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def table(name, columns, headers, rows, evidence):
    body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    header = " & ".join(headers) + r" \\ \midrule"
    (PAPER / "tables" / (name + ".tex")).write_text(
        f"% Generated from {evidence}\n"
        rf"\begin{{tabular}}{{{columns}}}\toprule"
        + "\n"
        + header
        + "\n"
        + body
        + "\n"
        + r"\bottomrule\end{tabular}"
        + "\n"
    )


def joint_mixture_row(instances):
    with (PAPER / "data/joint-mixtures.csv").open() as source:
        rows = list(csv.DictReader(source))
    expected = {
        x["instance_id"] for x in instances if x["metadata"]["cell"] == "mixture-many-multi-limited"
    }
    assert len(rows) == len(expected) and {r["id"] for r in rows} == expected
    result = [r"\quad Joint mixtures", len(rows)]
    for cutoff in (60, 900):
        column = f"search_{cutoff}"
        ratios = np.array([int(r[column]) / int(r["best_planner"]) for r in rows if r[column]])
        counts = (sum(ratios < 1), sum(ratios == 1), sum(ratios > 1))
        sample = np.random.default_rng(0).choice(ratios, (10_000, len(ratios)))
        lo, hi = np.quantile(sample.mean(axis=1), [0.025, 0.975])
        result.extend((" / ".join(map(str, counts)), f"{ratios.mean():.3f} [{lo:.3f}, {hi:.3f}]"))
    return result


def beam_comparison():
    with (PAPER / "data/j4-cutoffs.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 6
    assert {(int(r["width"]), int(r["seconds"])) for r in rows} == {
        (w, t) for w in (1, 4, 16) for t in (60, 900)
    }
    body = []
    for r in rows:
        assert (
            sum(int(r[k]) for k in ("lower", "tied", "higher"))
            == int(r["pairs"])
            == int(r["solved"])
        )
        interval = f"[{float(r['lo']):.4f}, {float(r['hi']):.4f}]"
        body.append((r["width"], r["seconds"], r["solved"], f"{float(r['mean']):.4f}", interval))
    table(
        "beam",
        "rrrrr",
        ("Width", "CPU s", "Solved", "Mean", r"95\% CI"),
        body,
        "J4, j4-cutoffs.csv",
    )


def benchmarks():
    summary = (PAPER / "data/b1-summary.txt").read_text()
    stages = {
        "s1": "Single dilution",
        "s2": "Single mixture",
        "s3": "Repeated demand",
        "s4": "Multiple targets",
        "s5": "Limited storage",
        "heldout": "Held-out combination",
    }
    readings = {}
    for cutoff in (60, 900):
        section = summary.split(f"Our method at {cutoff} s\n")[1].split("\n\n")[0]
        for line in section.splitlines():
            row = [cell.strip() for cell in line.strip("|").split("|")]
            if row[1] == "fluid":
                readings[(row[0], cutoff)] = row
    rows = []
    for key, label in stages.items():
        name = f"test_{key}_v1"
        instances = json.loads((ROOT / f"benchmarks/{name}.json").read_text())["instances"]
        n = len(instances)
        early, late = (readings[name, cutoff] for cutoff in (60, 900))
        for entry in (early, late):
            assert int(entry[3]) + sum(map(int, entry[7].split("/"))) == n
        rows.append((label, n, early[7], early[8], late[7], late[8]))
        if key == "s5":
            rows.append(joint_mixture_row(instances))
    table(
        "stages",
        "lrrrrr",
        (
            "Instance set",
            "$n$",
            "W/T/L (60 s)",
            "Mean [95\\% CI]",
            "W/T/L (900 s)",
            "Mean [95\\% CI]",
        ),
        rows,
        "E-91, b1-summary.txt and joint-mixtures.csv",
    )
    references = {
        "dfm": ("DFM", "kundu2022factor"),
        "facda": ("FacDA", "kundu2022factor"),
        "generic": ("Generic", "poddar2022generic"),
        "dfmm": ("DFMM", "kundu2022dfmm"),
        "mrcm": ("MRCM", "liang2019mrcm"),
        "emrcm": ("e-MRCM", "liang2020multitarget"),
        "nfsp": ("NFSP", "dinh2014flow"),
        "mtwm": ("MTWM", "kundu2023mixing"),
        "robust": ("Robust aliquot", "poddar2020robust"),
        "mtmd": ("MTMD", "shalu2018demand"),
        "ddmt": ("DDMT", "poddar2021demand"),
        "tvoda": ("TVODA", "kundu2022factor"),
        "wspm": ("WSPM", "li2017wspm"),
        "dong": ("Dong", "dong2024trees"),
        "fukui": ("Fukui", "fukui2024reuse"),
        "simop": ("SIMOP", "bera2021simop"),
    }
    rows = []
    for line in summary.split("Against each published method")[1].splitlines():
        if not line.startswith("|"):
            continue
        key, goal, own, n, wtl, ratio, median, _, decision = (
            cell.strip() for cell in line.strip("|").split("|")
        )
        if own != "yes":
            continue
        assert sum(map(int, wtl.split("/"))) == int(n)
        name, cite = references[key]
        outcome = "Small subset" if int(n) < 10 else {"beats": "Lower", "level": "Mixed"}[decision]
        rows.append((name + rf"~\cite{{{cite}}}", goal, n, wtl, ratio, median, outcome))
    assert len(rows) == len(references)
    table(
        "specialists",
        "llrrrrl",
        ("Method", "Objective", "Pairs", "W/T/L", "Mean [95\\% CI]", "Median", "Outcome"),
        rows,
        "E-91, b1-summary.txt",
    )


def time_comparison():
    section = " ".join(experiment(108).split("Stopped early,")[1].split())
    rows = re.findall(r"(\d+) s (\d+) / (\d+) / (\d+), (\d+)", section)
    assert len(rows) == 4 and all(sum(map(int, row[1:])) == 564 for row in rows)
    table("mtda_time", "rrrrr", ("CPU s", "Lower", "Equal", "Higher", "No plan"), rows, "E-108")


def removal_comparison():
    record = " ".join(experiment(114).split())
    chain = re.search(r"\(no chain\) ([\d.]+) \[([\d.]+), ([\d.]+)\]", record)
    mrcm = re.search(r"No MRCM .*? ([\d.]+)% dearer \[([\d.]+), ([\d.]+)\]", record)
    tree = re.search(r"on the (\d+) it finishes, identical cost", record)
    rows = [
        ("Backward chain", chain[1], f"[{chain[2]}, {chain[3]}]"),
        ("MRCM tree", f"{1 + float(mrcm[1]) / 100:.3f}", f"[{mrcm[2]}, {mrcm[3]}]"),
        ("Split tree", "1.000", f"Only {tree[1]} pairs"),
    ]
    table("removals", "lrl", ("Removed", "Mean ratio", r"95\% CI or coverage"), rows, "E-114")


def sweeps():
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.1), layout="constrained")
    for ax, num, settings, ref, xlabel in [
        (axes[0], 110, [32, 64, 128, 256, 512, 1024, 2048], 256, "Simulations per move"),
        (axes[1], 117, [0.5, 1, 1.5, 3, 8], 1.5, "Exploration constant"),
    ]:
        section = " ".join(experiment(num).split("curve's best")[0].split())
        vals = []
        for x in settings:
            if x == ref:
                vals.append((1.0, 1.0, 1.0))
            else:
                match = re.search(rf"(?<![\d.]){x}:? ([\d.]+) \[([\d.]+), ([\d.]+)\]", section)
                vals.append(tuple(map(float, match.groups())))
        y, lo, hi = zip(*vals, strict=False)
        ax.errorbar(
            range(len(y)),
            y,
            yerr=(
                [v - l for v, l in zip(y, lo, strict=False)],
                [h - v for h, v in zip(hi, y, strict=False)],
            ),
            fmt="o-",
            color=BLUE,
            capsize=2,
            lw=1.2,
            ms=3,
        )
        ax.set_xticks(range(len(y)), settings, rotation=40 if num == 110 else 0)
        ax.axhline(1, color="0.5", lw=0.7, ls="--")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Mean cost / default")
    part = METHOD.split("**Chain depth inside the method, cost at the same 900 s**")[1]
    ratio_line = next(l for l in part.splitlines() if l.startswith("| all |"))
    ys = [float(re.search(r"[\d.]+", v)[0]) for v in ratio_line.split("|")[2:-1]]
    ax = axes[2]
    ax.plot(range(1, 6), ys, "o-", color=ORANGE, lw=1.2, ms=3)
    ax.axhline(1, color="0.5", lw=0.7, ls="--")
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Maximum chain depth")
    ax.set_ylabel("Cost ratio at 900 s")
    for ax in axes:
        ax.grid(axis="y", alpha=0.16)
    save(fig, "sweeps")


def recipes():
    # Each box is one mix. Text on its first line gives units of S, R or B
    # or units taken from an earlier labeled mix. The DAGs follow method report B.2.
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.6), layout="constrained")
    plans = [
        ("Split tree", [("A", "3 S + 5 R", 0.50, 0.79), ("T", "1 A + 1 B", 0.50, 0.20)], [(0, 1)]),
        (
            "Backward chain",
            [
                ("A", "2 S + 2 R", 0.50, 0.82),
                ("C", "3 A + 1 R", 0.50, 0.50),
                ("T", "1 C + 1 B", 0.50, 0.17),
            ],
            [(0, 1), (1, 2)],
        ),
        (
            "MRCM tree",
            [
                ("A", "1 S + 1 R", 0.24, 0.82),
                ("C", "2 A + 2 B", 0.24, 0.50),
                ("D", "1 R + 1 B", 0.77, 0.50),
                ("T", "3 C + 1 D", 0.50, 0.16),
            ],
            [(0, 1), (1, 3), (2, 3)],
        ),
    ]
    costs = re.findall(r"\| (?:split tree|chain|MRCM tree) \|.*?\*\*(\d+)\*\* \|", METHOD)
    assert len(costs) == 3
    for ax, (title, nodes, edges), cost in zip(axes, plans, costs, strict=False):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.set_title(f"{title}   ·   cost {cost}", fontsize=9)
        for u, v in edges:
            ax.annotate(
                "",
                xy=nodes[v][2:],
                xytext=nodes[u][2:],
                arrowprops={"arrowstyle": "->", "shrinkA": 15, "shrinkB": 15, "color": BLUE},
            )
        for name, label, x, y in nodes:
            ax.text(
                x,
                y,
                f"{name}\n{label}",
                ha="center",
                va="center",
                fontsize=7.5,
                bbox={
                    "boxstyle": "round,pad=.3",
                    "facecolor": "#E4EEF1" if name == "T" else "white",
                    "edgecolor": BLUE,
                    "linewidth": 0.8,
                },
            )
    save(fig, "recipes")


if __name__ == "__main__":
    benchmarks()
    beam_comparison()
    time_comparison()
    removal_comparison()
    recipes()
    sweeps()
