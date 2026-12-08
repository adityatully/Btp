"""Prepare Q&A tables from the report and generated paper tables."""

import re
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
results = (root / "report/chapters/05_results.tex").read_text()
for label, name in [("tab:suites", "suites"), ("tab:opt", "optimum")]:
    start = results.index(r"\begin{tabular", results.index(r"\label{" + label + "}"))
    match = re.search(r"\\end\{tabularx?\}", results[start:])
    (out / (name + ".tex")).write_text(results[start : start + match.end()] + "\n")
rows = []
for line in (root / "paper/tables/stages.tex").read_text().splitlines():
    cells = line.split(" & ")
    if len(cells) == 6 and "W/T/L" not in line:
        rows.append(" & ".join([cells[0], cells[1], cells[3], cells[5]]))
(out / "stage-ratios.tex").write_text(
    r"\begin{tabular}{lrrr}\toprule Set & Cases & 60 s [95\% CI] & 900 s [95\% CI] \\ \midrule"
    + "\n"
    + "\n".join(rows)
    + "\n"
    + r"\bottomrule\end{tabular}"
    + "\n"
)
