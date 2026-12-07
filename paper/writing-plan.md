# Writing plan for the MEDA sample-preparation paper

Working draft for discussion with Tom, 5 December 2026. Suggested title: **Planning Multitarget Sample Preparation Under Demand and Storage Constraints on MEDA Biochips**.

## Submission goal

Write a full IEEE TCAD regular paper. The current [TCAD instructions](https://ieee-ceda.org/publications/tcad/tcad-paper-submissions) allow 14 two-column pages and require room for author biographies at revision. Aim for about 12 pages including references in the first complete draft. Direct submission is the working assumption. D-103 leaves the route open.

The October deadline sheet also lists ESWEEK. Its [journal track](https://esweek.hosting2.acm.org/author-information/) offers a TCAD route. The March dates I could verify were for 2026. Treat March 2027 as an estimate until the new call gives an abstract deadline, paper deadline, scope and page limit. If Tom wants a short conference paper instead, [NEWCAS lists 1 February 2027](https://ieee-newcas.org/2027). That version would center on the shared-intermediate example, one benchmark table and one removal experiment. Decide on one route before submission.

## Argument to test against the evidence

A planner that prepares one target group at a time can miss a mixture worth making for later use. Our method searches over individual legal chip moves. A storage-aware planner finishes each partial plan, so a move can earn its cost through savings several mixes later. On the frozen tests, this improves mean plan cost over the standalone planner across the tested stages. The advantage depends on the problem, the objective and the CPU time available.

Build the contributions around three questions:

1. **What can we express?** A single mixing graph must deliver the requested number and volume of droplets at each target composition, subject to variable-ratio mixing and a limit on droplets held on chip. Define tolerance, storage accounting and the objective before comparing methods.
2. **What does searching add?** Show a saved intermediate, trace exactly where its volume goes, then measure how much the completed plan changes if the planner takes over immediately before or after that move.
3. **When is the extra computation worthwhile?** Compare with the standalone planner and published methods under matched objectives. Show time to first plan, cost achieved by the reporting deadline and cases where a specialist or the planner does better.

## How the local literature shapes the draft

The collection is in `~/Downloads/sample prepration/`. Its 28 PDFs include duplicate copies. Match citations by title and DOI. Use the [coverage audit](../notes/lit_bench/coverage_audit.md) and [original objectives](../notes/lit_bench/objectives.md) to build a comparison table with columns for platform, allowed mix, target count, demand, storage and objective.

| Read together | What to take into the manuscript |
|---|---|
| Liang et al., *Multi-Target Sample Preparation Using MEDA Biochips* and the earlier MRCM paper | Introduce variable-volume mixing and costly reactants. Credit the MRCM recipe inside our planner. Use the TCAD paper's multi-target protocol to explain how a comparison on a published workload differs from a fresh test set. |
| Kundu and Roy, *Multi-target Fluid Mixing in MEDA Biochips*, and Fukui and Yamashita, *An Efficient Cost Reduction Method By Reusing Intermediate Droplets* | Establish that sharing and reuse already exist on MEDA. Ask which additional compositions a search finds, which later operations consume them, and how often published plans also contain them. |
| Shalu et al., *Demand-Driven Single- and Multitarget Mixture Preparation*, and Poddar et al., *Demand-Driven Multi-Target Sample Preparation on Resource-Constrained Digital Microfluidic Biochips* | Introduce repeated demand and constrained storage using these precedents. Specify the mixing model of each before stating the combined MEDA problem. Reserve any “first” claim for a checked coverage table. |
| Dinh et al., the network-flow paper, and Kamal et al., the MTDA paper | Use the first for the scope of an optimality claim on a restricted model. Use the second to show how the same plan comparison changes when a rotary mixer counts one multi-input operation. |

## Section and exhibit plan

| Section | What the reader should see | Evidence |
|---|---|---|
| Introduction and prior work | A two-plan figure for `val_emrcm-0007`. The search makes four units of composition (1,2,1)/4 and uses them in three later mixes. Label costs 147 and 734. Identify it as a selected single-target mixture from method-v2 development. Follow it with the literature coverage table. | E-78, literature audit |
| Problem and method | Use the same two-unit target (3/16, 5/16, 1/2) for three side-by-side recipe DAGs. Label edge volumes and leftovers. Explain the split tree, chain and MRCM constructions from the pictures. Show how four target orders use these recipes. One further panel shows a search move, a completed plan at its leaf and retention of the cheapest whole plan seen. | [Method report](../notes/method_explained.md), parts A–C. Frozen architecture D-83. |
| Experimental design | Give the instance counts, objectives, applicability rules and time budgets. Identify development sweeps, frozen tests and reconstructed paper protocols. Include both native-method outcomes and adapted comparisons. Show a proved optimum only on the subset with a certificate. | D-69, D-83, [benchmark plan](../notes/benchmark_plan.md) |
| Main results | Table of stage and held-out results at 60 and 900 CPU seconds. Show coverage, wins/ties/losses, cost ratios and uncertainty. B1 has 605 problems and three goals. At 900 s the own-goal verdicts for the original 16 methods are 12 wins, three level, one insufficient. Include the e-MRCM printed-table discrepancy at four and five fluids. | E-85, E-86, E-91, E-96 |
| Published-protocol case study | Give MTDA its own row or panel. On 564 reconstructed protocol instances the 900 s MEDA comparison is 553 wins, 11 ties, zero losses. Alongside it show native rotary-mixer counts and CPU time. MTDA uses fewer native mixes in 18 of 60 rows and runs in a median 0.006 s. | E-107, E-108 |
| Why search helps | Pair the illustrated case with the before/after intervention. On 46 of 59 selected validation problems, one move explains at least half the gain under the same finisher. In the frozen B1 novelty check, 904 of 1,012 qualifying wins retain an intermediate absent from the compared published plans. State the selection rule and the missed 90% threshold. | E-78, E-80, E-100 |
| Ablations and limits | Put the removal table and equal-time curves in the main paper. Include long-plan search depth, outcomes on hard mixtures and which decisions the planner made after the last searched move. | E-81, E-82, E-96, E-106–E-119 |
| Why the final search uses a uniform prior | Compare prediction errors against sibling gaps, then compare learned and uniform guidance at the same CPU cutoff. | E-46, E-49, E-51, E-54, E-82 |

### Which ablations earn space

- **Recipe removal table.** Include planner-only and full-search columns. In full search, removing the chain raises mean cost by 6.1%, removing MRCM raises it by 13.4%, and removing the split tree leaves 77 of 110 problems without a plan. Give failure counts their own column. Explain direct delivery and a one-mix correction as simple cases. E-109, E-113, E-114.
- **Equal-time chain-depth plot.** Plot depths 1–5 with cost at 900 s, time to first plan and number solved. Depth 4's cost ratio is 0.983 relative to depth 3. Depth 5's 0.979 covers only 98 of 110 problems. Those denominators explain why the frozen method uses depth 3. E-115.
- **Search budget plots.** For 32–2,048 simulations per move, plot both cost and moves committed. Add the exploration-constant sweep at 256 simulations. These are two one-dimensional sweeps. Give cost over CPU time a separate panel with 60 s and 900 s marked. Larger problems still improved from 600 to 900 s. E-110, E-112, E-117.
- **Target-order comparison.** Four orders were 4.2% above the best of 36 in the larger standalone-planner cases. Adding orders inside the timed search left fewer leaves evaluated and slightly dearer plans. Report both experiments together. E-109, E-111.
- **Compact decision table.** Cover repeatability and tie order, finisher switching, split-tree limits, blend partners, MRCM effort and the verdict threshold. Give each row its tested range, outcome and experiment ID. Property definitions and literature conventions get a citation or an argument. The manuscript reports the archived J4 beam-search study on all 110 development instances. J3 and J8 are outside this revision. [Decision summary](../notes/justification_onepage.md)

## Drafting calendar

These are proposed internal review dates.

| Date | Deliverable for review |
|---|---|
| 5–11 Dec | Agree with Tom on the working claim, venue route and exhibit list. Pair each exhibit with its experiment ID, run file, method version and metric. Check the closest-paper citations against the PDFs. |
| 12–18 Dec | Draft the problem and method in LaTeX. Review the recipe DAGs and the first search figure in Skim. A reader should be able to follow one droplet from its inputs to its later uses. |
| 19 Dec–3 Jan | Build the main benchmark and ablation exhibits from frozen records. Check denominators, time cutoffs and original-paper metrics. Write each result paragraph against its finished exhibit. |
| 4–10 Jan | Finish the related work, limitations and conclusion. Revisit the first-page abstract and introduction against the finished exhibits. Give Tom a complete PDF for technical review. |
| 11–24 Jan | Revise the argument and figures, reconcile all numbers with the run records, check citations and fit the venue format. Aim for a submission-ready journal draft on 24 Jan. If the chosen route is NEWCAS, use this week for the short version and leave the remaining days before 1 Feb for review. |

**Drafting order (updated 5 December).** Write in manuscript order, beginning with the title, abstract and introduction. Use the sample-preparation papers above to guide the opening and check every quantitative claim against the experiment record. Review the rendered pages in Skim as each section takes shape. Continue with the problem formulation, then introduce the three recipe DAGs in the method section. The calendar above gives target dates for review; revise each section in place as the later exhibits are completed.

**Manuscript status, 5 December.** The [complete draft](main.pdf) now includes the three recipe graphs, development sweep plots, frozen benchmark comparisons, rotary-mixer time cutoffs and recipe removal results. The [editing guide](README.md) maps each exhibit to its evidence and lists the highest-priority technical review questions. The proposed dates above can now be used for revision. Per-instance traces remain on the experiment machine, including `outputs/ablation/night1.jsonl`, `outputs/bench/b1_v3_all.jsonl` and `outputs/mtda/b2c.jsonl`. The complete main benchmark summary was recovered from the archived session and is preserved in `data/b1-summary.txt`.

**Revision, 6 December.** The draft now shows the two plans for the opening example, the joint-constraint mixture subset at both cutoffs, the J4 comparison, and the closest prior formulations. The source archive includes the corresponding figures and tables. Author information is reserved for the authors.
