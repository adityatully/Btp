# End-sem report: how we write it

B.Tech. Project-I end-semester report, due **10 December 2026**: 15–20 pages, NSUT format.
The slides come later, from the finished report.

## Who does what

| Who | Role |
|---|---|
| Codex | Drafts each chapter from `notes/end_sem_report_sourcebook.md`. |
| Claude | Reviews every drafted chapter against the sourcebook, `notes/paper_log.md` and the data files; edits directly and has the final say on content and numbers. |
| User | Fills the front page, reads the PDF, edits for voice. |

One writer at a time: Codex finishes a chapter, then Claude reviews it. Two tools editing
the folder at once can lose changes (the pre-commit hook stashes unstaged files).

## Build

```bash
make          # builds main.pdf with Tectonic
make watch    # rebuilds on every save; open main.pdf in Skim to see changes live
```

## Files

- `main.tex`: preamble and chapter order. Times font, 12 pt, A4, 1.5 spacing.
- `frontpage.tex`: NSUT front page. Red `\todo{...}` marks what the user must fill.
  Put the logo at `figs/nsut_logo.png` and it appears.
- `chapters/00_abstract.tex` … `06_conclusion.tex`: one file per mandated section. Each
  section names its sourcebook section and evidence IDs in a comment, and shows a grey
  `\pending{...}` marker until it is written.
- Figures: `../paper/figs/` (paired-plans, recipes, sweeps) and `figs/` for report-only figures.
- Tables: `\input{../paper/tables/stages}` etc. Generated from the data; never retype them.
- References: `../paper/refs.bib`, cited with `\cite{key}` (keys in sourcebook section 10).

## Drafting rules (from the sourcebook, D-105 to D-107)

1. **Claim (D-105).** The method is tree search over our own planner. Nothing claims RL. RL gets
   a full section on what we tried and why it failed (3.6 setup, 5.7 results).
2. **Scope (D-106).** No routing, grid execution, scheduling or makespan results. Routing
   appears once, as a future-work line. Hardware: the RTX A5000 workstation only.
3. **Framing (D-107).** The planner and the search are one method. Published methods lead the
   results; the planner comparison is "what the search adds on top of our planner". No
   search-versus-planner win/loss counts in the abstract or headline.
4. **Numbers.** Every number keeps a comment with its evidence ID, e.g. `% E-91`. Take numbers
   from the sourcebook or `paper/tables/`; never from memory or the old progress reports
   without checking the log.
5. **Wording to avoid:** sourcebook 3.3 and section 17 (past corrections).
6. **Writing:** plain English, short sentences, active voice. Each section starts with its
   point. The supervisor learns visually: lead with a figure where one exists.
7. **Done means:** `make` builds with no errors, and the chapter has no `\pending` left.
8. Before printing: `grep -rn 'pending\|todo' chapters frontpage.tex` finds nothing, and
   `\nocite{*}` is removed from `main.tex`.

## Page budget

| Chapter | Pages |
|---|---:|
| Front page, contents, abstract | 3 |
| 1 Introduction | 2 |
| 2 Literature survey | 3 |
| 3 Objectives and methodology | 4–5 |
| 4 Simulation platform | 1 |
| 5 Results and discussion | 4–5 |
| 6 Conclusion and future work | 1 |
| References | 1–2 |

## Review log

Claude records each review in `REVIEW.md`: what was checked, what was changed, and why.
`REVIEW.md` also lists **suggested additions** with a status column: build only rows marked
*approved*.
