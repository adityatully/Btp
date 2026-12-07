# Planning Multitarget Sample Preparation Under Demand and Storage Constraints on MEDA Biochips

[Read the manuscript](main.pdf) · [Edit the LaTeX](main.tex) · [Writing and submission plan](writing-plan.md)

The manuscript uses the IEEEtran journal class for a regular IEEE TCAD submission. Start with the abstract in `main.tex`, then edit the files in `sections/` in the order listed there. Run `make -C paper` from the project root after each edit. Skim can reload the PDF when the file changes. In an extracted source archive, run `tectonic main.tex` in the directory containing `main.tex`.

## Evidence behind the manuscript

| Material | Record | What can be checked locally |
|---|---|---|
| Frozen method and benchmark | D-83, E-91, commit `6161ea9` | Compare the six instance files in `benchmarks/test_*_v1.json` with the [archived benchmark summary](data/b1-summary.txt). That extract preserves all three objectives, both cutoffs and the individual comparator results. |
| Original-protocol comparisons | E-85, E-86, E-96, E-108 | The published protocol designs, reconstructed input sets and worked-example checks are in `benchmarks/` and `notes/lit_bench/`. The MTDA experiment records the version at `aa672d5`. |
| Evidence for reuse | E-78, E-80, E-100 | The selected development example and paired intervention have different denominators from the frozen benchmark. The selection rule appears beside each result in the text. |
| Recipe graph and development sweeps | E-105 through E-119 | The [method report](../notes/method_explained.md) gives the recipe arithmetic and sweep curves. The 110 fixed development IDs are in [subset_v1.json](../notes/ablation/subset_v1.json). The equal-time chain-depth correction is E-115. |
| Joint-constraint mixtures | E-91, E-124 | The [15 instance costs](data/joint-mixtures.csv) come from the fluid rows in `outputs/bench/b1_v3_all.jsonl`. An empty cost means that no incumbent existed at the cutoff. The generator checks subset membership against the benchmark metadata. |
| Same-planner search comparison | J4, E-124 | The [archived summaries](data/j4-cutoffs.csv) pair repeat 0 of the tree search (`db0d921`) and each beam width (`4e8738c`) on the fixed 110 IDs in `outputs/ablation/night1.jsonl`. Each ratio divides beam cost by tree-search cost at the same CPU cutoff. |
| Paired-plan figure | E-78, E-80 | The [figure script](scripts/paired_plans.py) replays both reconstructions, validates their mixing graphs and checks the final costs against the archived example. |
| Learned guidance | E-46, E-49, E-51, E-54, E-82 | Compare value errors with sibling cost gaps, then check cost at equal planning time. |

Experiment IDs refer to the [project evidence log](../notes/paper_log.md). The exhibit generator reads saved aggregate results and verifies the main table counts against the local instance files. To regenerate the figures and tables, run `make -C paper figs`, then rebuild the PDF. The original per-instance search traces for the reported large runs are on the experiment machine. The packaged LaTeX uses the rendered vector figures and table sources directly.

## First technical review

1. **Check the opening claim against the example.** The search introduces a mixture that the evaluated standalone planners did not produce. The claim concerns the choice of intermediate in these plans. Prior work already establishes intermediate reuse on MEDA.
2. **Review the four- and five-fluid e-MRCM comparison.** The paired reimplementation and the printed paper table answer different questions. The largest discrepancy is in the five-fluid, five-target case. Preserve both results in revisions and check the original price and target conventions before strengthening this claim.
3. **Review timing and feasibility together.** At 900 seconds, the depth-five variant returns a plan on 98 of 110 problems. The apparent cost advantage is conditional on those completed pairs. The rotary-mixer comparison likewise needs both the native mix counts and the MEDA cost.
4. **Complete the author information for the chosen submission route.** The author block is empty by request. Review the AI-use acknowledgment against the authors’ actual workflow.
