# MEDA Design Automation — Codebase Specification

Version 0.69 · 2026-12-21

Changes in 0.69 (F-23) cover the search error in 10.5 and record checks in 12.3.
RE6 catches `SearchNoStartError` and rejects contradictory method results on write,
restart and summary of runs with an identity. RE5 resolves the ordered list of methods
once per invocation and shares it with workers and record checks.

Changes in 0.68 (second review of 0.67, F-22): `scripts/stage_ab.py` (12.3) checks every
record on write and on restart: an RE6 record needs a known status (`run`, `impossible`,
`unsupported`), a reason when it skips the methods, and method statuses that agree with their
costs; every producer with a plan needs its DAG. A malformed record (one this runner never
writes) stops a restart and is refused on write; an incomplete one (a producer or a DAG
missing) is run again. RE6's `no_start` is read from the search's own refusal, so the root is
planned once, inside the timed search. `main` resolves RE5's methods once and passes the list
on; `scripts/` joins the import path at most once. Scripts only; no library change.

Changes in 0.67 (review of 0.66, F-21): `scripts/stage_ab.py` (12.3) resolves RE5's methods
once (left out = `all` = every published method; an unknown name stops the run before any
write) and records the resolved list in the run identity; a record missing an expected
producer is incomplete on resume and refused on write. RE6 calls a mixer size `impossible`
only when no pure stock satisfies the target by the output rule's tolerance test; `no_start`
only when the search's plan-length cap cannot be sized, every other error surfaces. Recovery
backups never overwrite one another. Scripts only; no library change.

Changes in 0.66 (review of the Stage A runner, D-113): `scripts/stage_ab.py` (12.3) resumes a
problem only when all its rows are on file (per mode, budget and M), checks that a restart is
the same run (commit, sets, limit, costs by content, options with defaults), redoes incomplete
problems and an unfinished last line after keeping a copy of the file, and refuses duplicate,
conflicting or damaged records. RE6 records why a mixer size has no plan (`impossible`,
`unsupported`) and each method's own status; the search runs even when the planner fails. The
graph `signature` also tells which of two equal intermediates fed which target. Scripts only;
no library change.

Changes in 0.65 (Stage A experiments, plan 9.5, D-110): `scripts/stage_ab.py` runs the Stage A
experiments RE1-RE6 with one command each (12.3); RE7 is `scripts/graph_report.py` on their
records. Scripts only; no library change.

Changes in 0.64 (graph report, Stage B, plan 9.4, D-110): `meda.analysis.graph_report` (12.4)
reads a finished, validated graph and reports what it needs from a chip: structure (depth,
intermediates, fan-out, sharing, mix sizes), mixer modules from the grid platform's mixer
library and the peak mixer area at full speed, and four storage numbers (inventory and live
peak in construction order, the minimum one-at-a-time peak, full-speed peak, volume and waiting
time). `scripts/graph_report.py` makes one table for a set. Nothing else changes.

Changes in 0.63 (exact search without the chip, plan 9.3, D-110): exact search (10.2) leaves the
step out of its key when the instance has no step limit, and takes `seeds`, extra incumbent
plans that must replay to success (the cheapest of them and the constructions bounds the
search). `solvers.base.without_discards(instance, plan)` (10.1) turns a plan made under the
limits into the same graph for the chip-free problem, so a storage-limited optimum can seed the
chip-free search. Chip-free optima on `tiny_exact_v1` equal the stored ones (paper log E-128).

Changes in 0.62 (library search, plan 9.2, D-111): our method (method-v3, D-79) is a library
solver, `meda.solvers.search.SearchSolver` (10.5), on `core.rules` directly: no environment,
encoding or network, so chip-free problems can be searched. Same search as
`scripts/search_check.py` with `bench.METHOD` (flat-prior PUCT, C_PUCT 1.5, 256 simulations per
move, tree kept across moves, `switch` leaf finisher, first plan, 900 s CPU cap); the options
experiments rejected are left out. With no step limit the solver caps plan length itself
(`max_plan_length`, default 4 × the first plan's length) and counts how often it binds.
`scripts/search_equivalence.py` checks it against the old script under the old limits. The old
script and every stored result are unchanged.

Changes in 0.61 (chip-free sample preparation, paper log D-110): the sample-preparation problem
can be posed without the execution limits that the 2026-12-10 review placed in scheduling.
`ChipLimits.storage_capacity` and `Instance.step_limit` may be null, meaning no limit (5.2,
5.3). With no storage limit no mix is refused for room and `Discard` is not a legal action
(5.6): a discard only sends a leftover to waste earlier, at the same cost. With no step limit
actions close only when all demand is met and there is no truncation (5.8).
`Instance.without_execution_limits()` gives the chip-free problem; a DAG's `step` is then only
construction order and the `STORAGE` check is skipped (7.1, 7.3). The learning environment
still needs both limits and refuses an instance without them (9.1); a schedule of a chip-free
plan takes its storage from the platform (14.2). No default physical assumption changes: every
chip config and benchmark keeps its limits, which stay available as the constrained baseline.

Changes in 0.60: action-driven healthy-chip routing and per-tick comparison with
the A* reference on saved calls (14.8).

Changes in 0.59 (E-123): tick-by-tick reference replay for saved routing calls (14.8).

Changes in 0.58 (E-122): enable equal-half routing on the default 60 x 60 platform.
Grid-time and router-call sweeps leave it off at other sizes unless explicitly overridden.
Saved benchmark calls retain their recorded platform flags.

Changes in 0.57 (split fix, E-121): a split counts only if each half can wait at its goal
corner from its arrival until the merge, clear of every other body and active region (14.8).
Before, A* checked a half only up to its arrival, so a half that came early could be passed
by a droplet routed before it (coe9 pilot, val_s4-001). Plain trips are unchanged.

Changes in 0.56 (splitting on the way, D-102, plan 8.6 part 2b): `GridPlatform.splits` (default
false, so no default physical assumption changes yet); with it, A* may make a trip of an
even-volume droplet as two equal halves that leave from the corners of its footprint and merge
at the goal (14.8), and the checker checks splits (14.10). New body role "piece" (the halves,
negative ids). `RouteResult.paths[i]` of a split trip is the merged droplet's path from the
merge.

Changes in 0.55 (routing benchmark, plan 8.6 step 4): `pipeline/route_bench.py` saves the
router calls of executor runs (`RecordingRouter`, `RouteCall`; 14.8), so a learned router can
be scored on the same calls as A*. No contract change; no default physical assumption changes.

Changes in 0.54 (MTDA coverage, paper log D-99): `test_mtda_v2` replaces `test_mtda_v1` (never
run): it adds Fig. 15's N = 2, z = 8 cells, Fig. 16(a)'s tolerant cells (10 real CFs at epsilon
0.01, 0.001, 0.0001, M = 10) and the paper's Fig. 3, 5, 7 and Table 5(a), 564 problems. MTDA
moves a tolerant target that rounds to a pure fluid to the next accuracy level, as CFapprox
does (before: not applicable). No default physical assumption changes.

Changes in 0.53 (MTDA joins the published methods, 10.4; paper log D-97, L-23): `mtda.py`,
Kamal et al.'s multi-target dilution for an N-segment mixer (TODAES 2020), read as one MEDA mix
of N <= M units. `PaperGraph.early_outputs` (default off, so no other method's plan changes):
a graph that sets it outputs a target as soon as it is made and discards an intermediate after
its last use, as MTDA's chip does. New set `test_mtda_v1` (B2(c), MTDA's own experiments,
storage 64); the search raises the env's `N_pad` to the chip's storage, like `T_pad` (memory
settings). No default physical assumption changes.

Changes in 0.52 (bug fix, found on val_s5-040 in the 0.51 pilot): a remainder left in place by
a take is its parent shrunk (14.10), so it keeps every spacing exemption its parent had
(`exempt_until(..., bodies)` in the router and the run validator). Before, the remainder was a
new body whose window restarted at the take and could end sooner (a smaller footprint), so a
second take cut short the window of a part already on its way; the validator then rejected a
run the router had planned. No default physical assumption changes.

Changes in 0.51 (the Dijkstra check, paper log D-93, E-99): turns and diagonals follow
Nakamura et al. 2026. **Default physical assumptions changed:** (1) a turn pivots about one of
the droplet's four corners (`GridPlatform.turn_anchors`; 1 x 2: one half stays, the other goes
above or below it), and, like a move, holds the old footprint for `morph_ticks` - 1 ticks, then
lands (the 0.50 turn box and top-left pivot are gone); (2) a droplet may not move diagonally
from where a dead cell lies next to one of its cells in a cardinal direction (`near_dead`; was:
only a dead cell orthogonally in the move's way). The run validator checks both (14.10 rule 1).
With these, our A* finds the optimum of the paper's graph on its five chips and on 40 random
ones (`tests/pipeline/nakamura_reference.py`).

Changes in 0.50 (turning, paper log D-92, plan 8.6 step 2 part 2a): **default physical
assumption changed.** The router may turn a droplet that is not square (h x w -> w x h) at a
fixed anchor in `morph_ticks` ticks (its longer side; Nakamura et al. 2026), holding the turn
box (the square of its longer side) mid-turn; it must arrive in its own shape (`turns: true`;
`false` = 0.49). Router contract (14.8): `RouteResult` gains `shapes`, a footprint per tick for
a droplet that turns; `Body` gains the same (`shape_at`, `rects_from`); placement, the
executor's look-ahead and the run validator read footprints per tick; rule 1 checks turns;
`trip_floor` allows turns. Split and merge on the way stay out (Q-153).

Changes in 0.49 (shape-dependent speed, paper log D-90, L-21): **default physical assumption
changed.** A move now takes `GridPlatform.move_ticks(shape, direction)` ticks (14.8): horizontal
= the droplet's width, vertical = its height, diagonal = the longer side (`move_rule: extent`,
`diagonal_rule: max`; `sum` = width + height). `move_rule: uniform` gives back M11's one tick
per move for every shape (E-90-E-93 ran with it). The router holds a droplet's anchor until a
move lands; the search horizon and the split exemption window scale with the slowest move; `free_distances` and
`FreeRouter` weigh moves the same way; the run validator checks the speed (14.10 rule 1).
No shape change or split yet (doc §8 constraints 2-3; D-90 part 2).

Changes in 0.48 (routing gap, paper log D-89): `FreeRouter` in 14.8, a measuring stick that
gives every droplet a shortest path on the empty chip and ignores every other droplet and
module; `run_metrics` gains `trip_floor` (14.10). No change to the router contract or to any
default.

Changes in 0.47 (M11 design, paper log D-88, L-19): section 14 gains the grid harness design:
chip geometry and layout, any chip size, unit-cell convention (14.6), the published MEDA mixer
library (14.7), module placement (14.7), the space-time A* router behind the fixed
router contract (14.8), the executor that runs list scheduling on the grid with real travel
(14.9), and the run validator and metrics (14.10); the `Router` protocol in 14.5 is filled in;
milestone M11 gets its acceptance criteria (16); new rows in 15. Built in the same version
(E-90): `pipeline/geometry.py`, `router.py`, `placement.py`, `executor.py`, `run_check.py`,
`configs/platform/meda_grid.yaml`; the opgraph's droplets gain `volume` and `takes`. Details
settled while building: the edge band is 4 cells; ports half west, half north; inputs are in
their module at the mix's first tick; pieces of one droplet are exempt from spacing while they
separate; spacing is judged against t - 1, t, t + 1. M10 numbers are unchanged.

Changes in 0.46 (M10 built, paper log E-83): `meda.pipeline` gains `platform.py`, `opgraph.py`,
`schedule.py` and `schedule_ilp.py` and `configs/platform/meda_default.yaml` (14.2-14.5). Three
details settled while building: a dispense ends exactly when its consumer starts, so dispensed
droplets are never stored (14.3); without detection an output is a zero-tick `DELIVER` (14.3);
list scheduling starts an op only if the ops left can still run one at a time in plan order
within storage (14.4), after `val_s5-006` (capacity 2) deadlocked without it.

Changes in 0.45 (execution harness design, paper log D-84): section 14 becomes the design of the
execution harness (`meda.pipeline`): platform model, operation graph, list scheduler with
storage and detector changeover, schedule validator and metrics, exact ILP check (14.1-14.5);
milestones M10-M12 (16); new rows in 15. Design only; no code yet. Sample-prep code and every
reported number are unchanged.

Changes in 0.44 (method-v3 frozen, paper log D-83): no code change. Method-v3 (0.43,
`bench.METHOD`) is the paper's method for the final runs: the flat-prior search alone, 256
simulations per move, 900 s of CPU time, A3's `switch` leaf finisher (our sharing planner,
greedy, with MRCM's trees as extra recipes while fast enough), the plain sharing pass's plan
before the root. No final lookahead finish. The 4 planner runs are baselines (ablations of our
own planner), not part of the method. On s4-s5 the search is depth-limited (E-81) and is dearer
than the best of the 4 runs on a few problems; no published method beats it there (E-51, E-75).

Changes in 0.43 (method-v3, paper log D-79): `scripts/bench.py`'s `METHOD` is method-v3: the
flat-prior search alone (the 4 planner runs are reported as baselines, not part of the method;
`ours_at` reads the search's trace alone; `METHOD_V1` records are read as before), A3's
`switch` finisher, CPU-time budgets, and `first_plan`: before the root, the plain sharing
pass's plan from the empty chip is the trace's first entry (`search_check.Search(first_plan=)`;
the root's own finish still sets the score's scale, so the search is unchanged). Every bench
record holds the search's novel reused intermediates (`ours.novel`, `novel_check`'s test).
`bench.py reuse=<records>` takes each problem's answer key from earlier records and runs only
the published methods they lack.

Changes in 0.42 (paper log D-78): every time budget and timing in `scripts/search_check.py`
(the search's deadline and trace, the leaf finishers' switch and share timings, planner and
published-method timings in `bench.py` and `novel_check.py`) is CPU time used by the process
(`search_check.CLOCK = time.process_time`), not wall time. `bench.py` records `"clock": "cpu"`
in `method`. Records from before 0.42 are wall time.

Changes in 0.41 (pilot A3, paper log D-75, E-72, E-73): `scripts/search_check.py` gains the
`switch` leaf finisher (`SwitchFinish`): greedy MRCM at every leaf (v1) until MRCM's leaf
finishes, the root's left out, average more than 20 s over at least 3 leaves, then the
`tiered` finisher with MRCM's cache. Run by `bench.py finisher=switch` (`switch_mean`,
`switch_min_leaves`). Method-v1 is unchanged.

Changes in 0.40 (pilot A2, paper log D-74, E-69): `scripts/search_check.py` gains the `tiered`
leaf finisher (`TieredFinish`): every leaf gets the plain sharing pass and, while greedy MRCM
has used at most half the search's time, MRCM as well; the cheaper answer counts. Run by
`bench.py finisher=tiered` (`tier_share`). Method-v1 is unchanged.

Changes in 0.39 (leaf-finisher pilot, paper log D-72, Q-142): tier 1 development gains
`val_emrcm_v1` (e-MRCM's protocol at N = 3-5, fresh draws; `make_benchmark.py:build_emrcm_val`,
the builder now takes the cells and seed). `scripts/search_check.py` gains the `auto` leaf
finisher (greedy MRCM until one finish is slower than 2 s, the root's 60 s, then the plain
sharing pass),
run by `bench.py finisher=auto`. `SamplePrepEnv.step_action(action)` steps an `Action` given
directly (checked by `apply`; D-73) for the search's planner jumps (`bench.py jumps=k`: the
planner's k cheapest next delivery groups per open target as single moves). Method-v1 is
unchanged.

Changes in 0.38 (literature coverage, paper log L-16 to L-18, Q-141): Dong's splitting trees
(`dong.py`), Fukui's droplet reuse (`fukui.py`) and SIMOP (`simop.py`) join the published
methods (10.4). `dfmm.best_graph` is DFMM's graph for a bare ratio (Fukui builds D_n with it).

Changes in 0.37 (literature coverage, paper log L-12 to L-15, Q-141): MTCS/MTR/MTMD (`mtmd.py`),
MTC/DDMT (`ddmt.py`), TVODA (`tvoda.py`) and WSPM (`wspm.py`) join the published methods (10.4).
`mtwm.solve` takes an edge rule and a reagent-first objective (TVODA's).

Changes in 0.36 (literature coverage, paper log L-9 to L-11, Q-141): STWM and MTWM (`mtwm.py`)
and robust split-less dilution (`robust.py`) join the published methods (10.4). `nfsp._Model`
gains `run` (the raw `milp` result) and a time limit per solve, which MTWM uses with a node cap.

Changes in 0.35 (paper benchmark B3, paper log D-71): `dmfb_sweep_v1` is built (8.4): every
n/2^d, d = 4..8, on `dmfb_m2` with `max_denominator` 2^d (the DMFB accuracy level, not the
reduced target's denominator). Its checks against NFSP's fluid optimum are fixed in D-71.

Changes in 0.34 (paper benchmark B2, paper log D-70): tier 3 gains `test_emrcm_v1`, e-MRCM's
own experiments rebuilt from its protocol (8.4); `litbench_paper_v1` is the tier 3 set for the
FacDA, Generic, DFMM and MRCM papers. NFSP's experiments (1:1, M = 2) belong to tier 2.

Changes in 0.33 (paper benchmarks, paper log D-67, D-68): tier 1 gains the paper test sets
`test_s1_v1` … `test_s5_v1` and `test_heldout_v1` (8.4): fresh draws of track2_v1's stages,
never used to tune anything; the val sets become development sets and are not reported as
results. The benchmark plan and its rules are in `notes/benchmark_plan.md`.

Changes in 0.32 (stronger finisher, paper log D-64): `share.finish_from` takes `lookahead`
(default 0) and `mrcm` (a per-problem MRCM cache, default None), as `share_plan` does; with the
defaults every completion is unchanged. The search check's `strong` leaf finisher uses
`lookahead=3` with MRCM's tree (E-58's planner).

Changes in 0.31 (planner check, paper log D-61): the sharing pass takes `mrcm` (off by
default): a fifth recipe per delivery group, MRCM's cheapest tree for the exact aim with the
pool's droplets offered as free children (`share.mrcm_droplet`, e-MRCM's sharing). With it off
every plan is unchanged. `paper_finish.MrcmFinish` now builds its trees with the same helpers.

Changes in 0.30 (multi-target literature baselines, 10.4; plan 6.3, L-6 to L-8): e-MRCM
(`emrcm.py`) and NFSP (`nfsp.py`) join the published methods. `PaperGraph` gains `roots`: the
node each delivered droplet comes from, so a method can make several targets and droplets;
`emit` turns a chip-rule break into `NotApplicable`. MRCM's search takes `narrow` (off by
default; e-MRCM's Eq. 11 reading). New dependency `scipy` (HiGHS) for NFSP's ILP (section 3).

Changes in 0.29 (literature baselines, 10.4; plan 2.4, D-36; numbered 0.28 on branch
`claude/lit-bench-b3e8e4` before the merge): five published single-target methods are implemented from their papers, each reproducing a worked example or table of its
paper: DFM and FacDA (`facda.py`, no longer a stub), DFMM (`dfmm.py`), Generic (`generic.py`)
and MRCM (`mrcm.py`). They share `paper_graph.py`: the paper's n-input mixing graph, replayed
as chains of 2-input mixes; a method that does not take a problem raises `NotApplicable` with
the reason. No new dependency: FacDA's SMT call and MRCM's ILP are exhaustive searches over the
same integer variables. New frozen sets `litbench_s1_v1`, `litbench_s2_v1` (fresh stage-1/2
draws) and `litbench_paper_v1` (the papers' own problems); `scripts/lit_bench.py` runs them.

Changes in 0.28 (planner-free hint ablation, 9.3; paper log E-31, Q-105): the env config gains
`hint_source` (optional, default `planner`, unchanged behaviour). With `problem`, no planner is
called for hints: the recipe columns carry the fewest mixes along a pure-fluid chain of depth
up to 4 (`hints.EXACT_DEPTH`, the aim itself at 0), a fact of the problem's arithmetic, instead
of the distance along the tree's and the sharing pass's recipes; the chain columns are
unchanged. `HintTables.recipe_left` now takes the droplet's volume. `scripts/imitation_check.py`
takes `hints=planner|problem`.

Changes in 0.27 (teacher moves on identical droplets, 11.4; paper log F-16): the candidate list
offers one move per class of identical droplets, while a teacher's plan names a particular
droplet. Demonstrations now match a teacher action the list does not hold by canonical key and
keep a uid map, so the teacher's later actions follow the twin the env used
(`imitation.UidMap`). Stage 1–2 demonstrations are unchanged; stages 3–5 no longer crash.

Changes in 0.26 (warm start in PPO, 11.4): `train.init_from` starts a fresh PPO run from saved
weights (the copy test's network), and the PPO config gains `imitation_coef`, `imitation_steps`,
`imitation_batch`, `imitation_problems`: an imitation term on teacher demonstrations whose
weight falls linearly to 0 (off by default). Old PPO checkpoints need the four new keys.

Changes in 0.25 (finish from here; paper log E-16, E-18, E-19, D-32): (1) the truncation /
dead-end penalty is computed by `cost_to_finish` chosen in `configs/env` (5.8, 10.3): `share`
(new default) = the cheaper of the sharing pass started from the current state, reusing every
droplet on chip (`share.finish_from`, `SharingCostToFinish`), and the constructions' rebuild;
`construction` = the old rebuild only. The rebuild charged 2–25× the real cost to finish along
the teacher's own plans (E-18), so building an intermediate earned no credit at truncation.
(2) Ten **hint columns** on the candidate row (9.3, D_cand 17 → 27): one-hots of the fewest mixes
from a Mix result to an open target along the tree's and the sharing pass's recipe, and along
a pure-fluid chain (`solvers.hints`, injected into the env like `cost_to_finish`). (3) The
imitation teacher is the sharing pass by default (11.4). Old checkpoints do not load into the
new network (input width changed).

Changes in 0.24 (teacher study, paper log E-17): a new baseline, the **sharing pass**
(`baselines/share.py`, 10.4), builds the targets on one chip, keeps leftovers in a pool and
reuses them across targets; it is never dearer than `cheapest_construction` and reaches the
proved optimum on 51 of 65 small problems (the construction: 34). `PlanBuilder` gains
`reuse(composition, need)` (10.1), which returns None, so the constructions are unchanged; the
split tree asks it before building each piece. `cheapest_construction`, the failure penalty
and the stored answer keys are unchanged.

Changes in 0.23 (training approach; from the pilot 2 diagnosis, paper log E-11, E-14, D-30,
D-31): an imitation warm start is planned (11.4, *Imitation warm start*): the network first
copies `cheapest_construction` on stages 1–2 only, where it is near-optimal, and the imitation
term then fades to 0 under PPO so RL can override the teacher. An imitation-only copy test
comes first. No interface changes yet.

Changes in 0.22 (training signal; found by the 2026-10-22 pilot, which learned to give up): (1)
the truncation / dead-end penalty is `failure_penalty_factor` (env config, default 2) times the
construction's cost to finish (5.8). At 1, a deliberately failed episode cost only 1.03–1.33×
the best known plan on the stage validation sets, so any finished plan worse than that earned
less than failing; a slow test now requires failing to cost at least 1.8× the best known plan.
(2) Step-limit rule `depth_support` (8.1), used by `track2_v1`: the depth base also counts
(required fluids − 1) mixes per delivery, and the limit is floored at 2× the witness length.
Under `depth`, 13 of 40 stage-2 validation problems allowed exactly the witness plan. The
`_v2` sets are rebuilt with these limits (same problems and best known). (3) A regime whose
stage count × `max_stage_fraction` exceeds 1 is refused, since forced promotions could leave the
last stages untrained (5 × 0.3); the default is now 0.2 (8.3).

Changes in 0.21 (grading): the exact-search bound (10.2) was not admissible on tolerant targets
(it counted each target's exact shares, though a droplet within tolerance may hold up to ε less
of a fluid; a 51% ± 2% target bounded at 66.26 against an optimum of 66). The bound now uses
`share - tolerance`, rounds each fluid's draws up to whole units, and adds waste and mix terms;
it is consistent. The answer keys of the `track2_v1` sets change, so they are rebuilt as
`val_s1_v2` … `val_s5_v2` and `heldout_combo_v2` (same instances, same best known; 8.4); the
design points at them. The `_v1` files stay frozen (the 2026-10-22 pilot ran on them; promotion
uses the gap to best known, which is unchanged).

Changes in 0.20 (training speed): the workers collector, `train.collector=workers` (11.4): each
worker process owns one env and a frozen copy of the policy for a whole rollout (synchronous
on-policy PPO with decentralised actors), with version-stamped rollouts, a learner-side check of
the collected log-probabilities and values, per-env sampling generators saved in checkpoints,
and the old collector (`lockstep`) kept as the default. Env steps about 20% cheaper with
identical outputs (9.4). Resuming on CUDA no longer moves RNG states to the GPU (13).

Changes in 0.19: `scripts/regime_report.py --at-step N|common` grades unfinished or stopped runs
at one shared validation round, from `metrics.jsonl` and the last checkpoint's regime state, so
the comparison can stop early at equal env steps (8.3).

Changes in 0.18 (stage design and training regimes, chosen by the user on 2026-10-22): the stage
design `track2_v1` over the constraint cells, five stages that each add one constraint, one
held-out cell, final stage shares (8.3); the gradient target structure (8.1); `MixtureSource`
and the three regimes `sequential` / `expanding` / `mixed` with a promotion rule on validation
sets (8.3); validation sets `val_s1_v1`..`val_s5_v1` and `heldout_combo_v1` (8.4);
`train.source=regime` and the `stages` / `regime` config groups (13); the regime comparison and
its decision rule, `scripts/regime_report.py` (8.3). M8 (b) moves to `val_s1_v1` (16).

Changes in 0.17 (documentation only): grading references for the benchmark tiers (8.4) from the
Track 2 experiments E1–E3: constraint cells and the precise frontier, what each reference proves,
measured interval widths and bound tightness, the options to strengthen grading, and comparison
with k-input mixes. Tier 5's prerequisites are marked met.

Changes in 0.16 (documentation only): the Track 2 input ranges fixed by the user on 2026-10-20
are recorded in 1.3 (training ranges and probe values, storage meaning, target volume, fixed
64 / 8 / 1 costs, two-input mixes); 1.7 lists only the decisions still open; 1.6 drops the
mixture-fallback limit (resolved in 0.12).


Changes in 0.15 (capability ceilings removed before the stage design; no stage, regime or
benchmark chosen): the split tree picks a recipe that fits the chip's storage (an exact peak),
adds a **blend** of two built droplets, searches under a deterministic budget, and builds a
tolerant target at the coarsest reachable composition within its tolerance (10.4). The
generator draws accuracy per target from a range (only M-smooth D for exact targets), support
size from a range, tolerance from a list, droplet volume up to each instance's M, and sets
`max_denominator` per problem; it can hold out ratios as well as problems, and the depth bound
of a tolerant target uses the coarsest composition within it (8.1). `GeneratorSource` and
`train.source=generator` train PPO from a generator (13). The truncation penalty's cache is
keyed by target content, so it no longer grows per instance (10.3). Rollouts store each env's
observation trimmed and pad per minibatch (11.4). Env padding defaults cover the 1.3 ranges
(9.2). `configs/costs/geometric.yaml`: the fixed 64 / 8 / 1 profile chosen for the MEDA stages
(6.3); PPO's `reward_scale` keeps its returns near unit scale (11.4). `tree` gets a plot colour
(a producer since 0.12, it crashed `evaluate_cli`'s plots).


Changes in 0.14: droplet volume per target ranges up to M, not M/2 (1.3; M/2 had no physical
reason, only the split tree's limit). The split tree gains a **dilute-up** step, one mix of a
built droplet with a pure fluid, so it builds droplets of any volume up to M (10.4); plans it
already built are unchanged. The generator witness and the truncation penalty get this for free.


Changes in 0.13: the step limit is sized by default from the problem alone (`depth` rule,
8.1): 4 × the sum over deliveries of (mix-depth bound + 1), optionally with a multiple drawn
per instance; the five existing stages keep the version-1 `witness` rule explicitly.

Changes in 0.12 (critical path for mixtures): the split-tree construction (10.4) builds every
reachable target over any number of fluids and any M; the truncation penalty takes the cheaper
of naive and tree per target (`ConstructiveCostToFinish`, renamed from `NaiveCostToFinish`;
10.3); the generator witness falls back to the tree, so mixtures can be drawn at a chosen
accuracy, and `witness_source` names the construction (8.1); exact search seeds its
branch and bound with the cheaper construction (10.2); `tree` is an `evaluate_cli` producer.

Changes in 0.11 (M8, mechanical part of the 0.10 redesign): observation v2 and network v2 are
built and v1 is removed (9.2, 9.3, 11.4). The env config keys are now `F_pad`, `T_pad`,
`N_pad`, `L_pad`, `volume_ref`, `count_ref` (9.2); `reset` refuses an instance whose truncation
penalty cannot be computed (9.1). Network v2 as built: relation biases are linear maps of the
pair facts with no constant term, one set per layer; the Transformer layer is written out over
`scaled_dot_product_attention`, because `nn.TransformerEncoderLayer` handles a per-head float
mask differently in eval mode (11.4). Generators may draw M, storage capacity and droplet
volume per instance (8.1); `problem_hash` ignores the chip's name (8.4). `evaluate` writes the
input-axis columns of 1.3 (12.2). M8 acceptance (a), (c) and (d) met on v2 (16). Stage design,
regime and benchmarks are unchanged and still wait for the user (8.3).

Changes in 0.10 (draft, under review): section 1 rewritten around the agent goal: one policy
for any problem and chip in a stated input space (1.1), the problem class (1.2), which
parameters are inputs with suggested ranges (1.3), the design rules that follow and where the
current observation breaks them (1.4), the claim and how it is measured (1.5), known limits
(1.6) and open decisions (1.7). The earlier goals are kept as infrastructure goals (1.8).
Then, specified but not built: observation v2 (9.2, 9.3: fluid tokens, composition fraction
matrices, droplet-target and candidate-target pair matrices, volumes on a relative and an
absolute scale, M and storage capacity in `globals`, typed operands in `cand_index`; v1 kept as
9.2a until replaced) and network v2 (11.4: usage-informed fluid embeddings, compositions as
fraction-weighted sums, relation-biased attention, no parameter shaped by any count). Rule 2.9
covers fluid order; 8.3 marked for redesign against 1.3; M8 gains acceptance (d) (one network
across F, T, M and storage) and an ordered remainder, with the general mixture fallback on the
critical path (16); v2 tests (17.2, 17.5); two supervisor questions (15).

Changes in 0.9 (M8, in progress): env `snapshot` / `restore` / `observe` for exact resume, and
the `SAME_STEP` autoreset requirement on vector envs (9.1). The parts of M8 that do not depend on
the stage design are built: network, masked policy, rollout and GAE, trainer, checkpoints,
logging (11.4); `meda.train agent=ppo` on frozen instances (13); acceptance (a) and (c) met (16).

Changes in 0.8 (M7): the evaluation harness is built. `dag_metrics` with exact definitions and
the list-schedule config (12.1); `Producer`, `evaluate`, the gap columns and where each is
filled (12.2); `InstanceReference.lower_bound` now exists, written to JSON only when set (8.4);
`evaluate_cli` takes `eval.producers` (12.2, 13); `meda.train` grades tabular Q through
`evaluate` and writes `results.parquet` + `summary.md` instead of `results.json` (13); M7
acceptance as met (16). Then: exact search returns a proved lower bound and its best plan on
timeout (10.2); `val_stage1_v2`, the same 8 instances with 3 proved optima and 5 intervals
(8.4); M8 acceptance (b) measured on it as a gap to the best known cost (16).

Changes in 0.7 (planning before M7; no code yet): benchmark tiers 0–6 and their claim rules
(8.4); an optional `lower_bound` on `InstanceReference` and `SolveResult` (8.4, 10.1); exact
search returns a proved lower bound on timeout, and the branch-and-bound pruning is now in the
code (10.2); `Curriculum(..., exclude=)` and `problem_hash` close the train/benchmark leak (8.3, 8.4); interval gaps `gap_to_lower_bound`,
`gap_to_best_known` and `bound_ratio` (12.2); tier labels and wall time in reports (12.3).
`val_stage1_v1` timeout findings recorded (8.4).

Changes in 0.6 (M5, M6): branch-and-bound exact search and the `include_step` key (10.2); the
cost-to-finish fallback and its scope (10.3); bitscan delegating to the naive construction and
the facda stub (10.4); `tiny_exact_v1` regenerated at a matched accuracy level (8.4); tabular Q
step size, prior and `bind` (11.3); the `meda.train` entry point (13); corrected expectations
for hand-checked cases 2 and 3, which minimise mixes rather than cost (17.3); M5 and M6
acceptance as actually met, including the M = 8 instance where the table breaks (16).

Changes in 0.5 (M4): `GeneratorConfig` fields and the feasibility witness every instance carries
(8.1); recipes (8.2); `Curriculum` and the fifth stage config `dilution_single` (8.3); the
benchmark file format, canonical `instance_hash` and `exclude` holdouts (8.4); `naive.py` and
`PlanBuilder` moved to M4, which needs them (10.1, 10.4, 16); `configs/chip/meda_m4.yaml`;
`env.T_max` raised to 12 to cover `mixture_multi`.

Changes in 0.4 (M3): env constructor, episode-end semantics and info keys (9.1); observation
dtypes and row layout (9.2); exact feature definitions (9.3); Mix sources listed in canonical
order (5.6); `SolveResult` fields and the `failed` status (10.1); `dilution_grid` (8.1); the
`slow` test marker (17).

Changes in 0.3 (M2): DAG builder, validator modes and check names, JSON `format` key (7.1–7.4).

Changes in 0.2 (M1): exact rational cost weights (6.3); `Output` may take from a reservoir and
uses `Source` (5.5); partial-take rule applies to outputs and equivalent actions are listed once
(5.6); shared id counter for droplet uids and DAG node ids (5.4, 7.1); `check_legal`,
`terminal_status`, `replay` (5.7, 5.8); `unit_volume` is informational (5.2).

This document specifies the research codebase for RL-based design automation of MEDA
(Micro-Electrode-Dot-Array) digital microfluidic biochips. The first and current target is
the **sample-preparation agent**: given fluids and target mixtures for many experiments,
produce one mixing DAG (with shared intermediates) that meets every target at low cost.
Later stages (scheduling, routing, washing, and a full-chip cost oracle) get their own
packages; their place is reserved here but they are not built yet.

Read sections 1–5 before writing any code. Implement in the milestone order of section 16.

---

## 1. Goals and non-goals

*2026-10-19, updated 2026-10-21. The ranges of 1.3 were fixed by the user on 2026-10-20 from
the literature survey (PLATFORM_PARAMS.md), taking the widest range the literature supports,
since generalisation is the argument. The observation and network meet 1.4 (see the status
note there); the stage design and its validation sets cover 1.3 since 0.18 (8.3, 8.4).*

### 1.1 The goal
**One trained policy that takes a sample-preparation problem and the chip's limits as input
and returns a valid, low-cost mixing DAG within milliseconds, for any problem in the stated
input space, without retraining.** No property of the agent may tie it to a particular chip or
problem size, such as "works for M = 4" or "at most 8 fluids". Within the trained ranges it
should be near the best known plan; beyond them its behaviour is measured and reported.

### 1.2 Problem class
In the field's vocabulary (BASELINES.md 1.3): **MTMD mixture preparation on MEDA with a storage
limit**, with the chip's limits as inputs.
- **Multi-target (MT):** the targets of all concurrent experiments are merged into one target
  set and prepared with one mixing DAG that may share intermediates across experiments.
- **Multi-demand (MD):** a target may need several droplets of the same composition.
- **Mixture:** a target is a ratio over N ≥ 2 fluids (dilution is the case N = 2 with a buffer).
- **MEDA:** k:l mixing with k + l ≤ M, and partial takes of a droplet's volume.
- **Storage limit:** the droplets waiting on chip are bounded.

This conjunction is the gap no published method covers (BASELINES.md 1.2): no MEDA method takes a
demand vector, almost none has a storage limit, and none has all five.

### 1.3 Inputs the agent must take
**Inputs** vary per problem, are visible in the observation, are varied in training, and get a
held-out test axis. **Platform config** is fixed per chip and asked of the supervisor (section 15).
The design is for MEDA k:l mixing; M = 2 (DMFB, 1:1) is only a correctness check, and no range
or default is chosen with 1:1 mixing in mind.

| Parameter | Kind | Training range | Probed beyond training |
|---|---|---|---|
| Max mix volume M | input | 3–10 | 2 (sanity check), 12, 16 |
| Number of fluids F, and each fluid's kind (sample / reagent / buffer) | input | 2–6 (baseline comparisons at F ≤ 5) | 7, 8, 10 |
| Exact targets (ε = 0): accuracy D | input | D M-smooth (every prime factor ≤ M), up to 256 | 512 |
| Tolerant targets: any ratio within ε | input | ε ∈ {0.001, 0.005} (FacDA's setting), trained alongside exact targets | smaller ε |
| Target ratio vectors (support up to F fluids) | input | drawn by a weighted mix of samplers (8.1): exact grid, ε-tolerant, structured experiments | ratios never trained on (ratio-level holdout) |
| Number of targets T (all experiments merged) | input | 1–10 | 20 |
| Demand per target | input | 1–4 | 6 |
| Droplet volume per target | input | 1 to M (above M/2 one mix serves one delivery) | — |
| Storage capacity S | input | 2–16 and unbounded, with many draws where it binds | tighter or unseen values |
| Intermediate cap `max_denominator` | per problem (8.1) | set per problem, not a chip property | — |
| Min mix volume, min droplet volume, partial take allowed | platform config | min mix 2, min droplet 1, partial takes allowed | — |
| Cost weights (sample, reagent, buffer, mix, waste) | platform config, fixed | 64 / 8 / 1, mix 1, waste 1 (`costs/geometric.yaml`, 6.3) | — |

Notes on the table:
- **Storage** counts every non-reservoir droplet on chip, the mix result included. The
  literature's "k storage units" counts only parking cells; their k is roughly our k + 2, and
  comparisons state that mapping.
- **Target volume** is demand × droplet volume (each ≤ M), with the split fixed by the
  generator. A total-volume target that the agent splits itself (TVODA's setting) is a later
  extension that needs a core change.
- **Cost weights** stay fixed; weights as an input is later multi-objective work (6.5).
- **Mixes** take two inputs for the agent; more inputs are for baseline reproduction only.

Out of scope for this agent (later pipeline stages, section 14): routing, droplet positions,
contamination and washing, completion time, detection, split error (phase 2), mixes with more
than two inputs.

### 1.4 Design rules that follow
1. **Every count is a set, never a column.** Fluids, targets, droplets and candidate actions
   are rows (tokens); relations between them are pairwise features. One set of weights reads
   any F, T and number of droplets. Padding sizes are memory settings, never part of the
   network's weights.
2. **Every input of 1.3 the strategy depends on is explicit in the observation:** M, storage
   capacity, droplet volume, tolerance.
3. **Features mean the same thing at every size and on every chip:** relative quantities
   (nearest-target distance, fractions, counts satisfied) instead of indexed ones, and a volume
   scale that does not redefine "one unit" per chip (which scaling transfers best is to be
   measured).
4. **Size-free aggregation:** attention and mean/max pooling, LayerNorm; no sums over a count.
5. **The environment stays the referee** (rule 2.1): every plan is legal by construction on any
   input, so a weak decision costs more but never breaks a rule.

*Status (0.11):* observation v2 (9.2, 9.3) and network v2 (11.4) follow rules 1–4 and are
built; acceptance (d) of M8 tests them (16). The stage design draws every input of 1.3 (8.3).

### 1.5 The claim and how it is measured
> One policy, no retraining: valid plans on any input; near the best known cost across the
> trained ranges; measured behaviour beyond them.

- Reported as **curves of gap against each axis of 1.3** (M, F, T, demand, storage, accuracy),
  inside and beyond the trained range, with success rate and inference time, not only as one
  table per benchmark set.
- Gaps follow section 12.2: to a proved optimum where exact search finishes, otherwise to the
  interval [lower bound, best known].
- On each published method's own input class, the agent is compared with that method (tiers 2–3
  of 8.4). The full conjunction of 1.2 is the frontier (tier 5), where no published method
  applies directly.

### 1.6 Known practical limits (measured, not assumed away)
- **Training coverage:** reliability is earned only where training varied the inputs.
- **Action space growth:** candidates grow with M and with droplets on chip (pairs × volume
  splits), so `L_pad`, memory and decision difficulty grow at large M.
- **Grading weakens with size:** exact search proves optima only on small instances, and the
  [lower bound, best known] intervals widen on larger ones.
- **Exact search proves optima only on small problems:** measured in `notes/track2` (Track 2
  experiment E2), larger benchmarks are graded by [lower bound, best known] intervals.
- **Exact-integer bounds in the encoder:** denominators are kept below 2^20 (9.3); much finer
  accuracy would need that revisited.

### 1.7 Open decisions
Settled on 2026-10-20 (1.3): storage in droplets, exact and tolerant targets both trained,
`max_denominator` a per-problem bound, partial takes allowed, costs fixed at 64 / 8 / 1.
Still open:
1. The target platform's realistic M, mixer footprint and reservoir count, whether the router
   can serve as a cost oracle, and real assay cost weights (supervisor). The architecture is not
   limited by the answer; the headline results are centred on it.
2. Training regime: settled by the comparison experiment of 8.3 (stages, held-out cell and
   validation sets were chosen on 2026-10-22).
3. Whether limited storage (2–16, uniform) binds often enough: the naive and tree plans
   exceed the drawn capacity in 1 of 180 draws (8.3), so only plans that share would feel it.
   Measure on trained agents; a range skewed toward small capacities is the fallback.
4. Optional extensions: total-volume targets, non-pure stock fluids, a hard budget on sample
   volume, cost weights as an input (preference conditioning, 6.5).

### 1.8 Infrastructure goals
These carry the agent goal and are built (M0–M7):
1. An **exact rules engine** for MEDA sample preparation: integer volumes, exact rational
   compositions, k:l mixing with k + l ≤ M, storage limits. No floating point in the rules.
2. A **Gymnasium-compatible environment** on top of it, with action masking, for training
   RL agents over a distribution of problems.
3. A **problem generator** (the start-state distribution p(s₀)) and **versioned benchmark sets**.
4. **Reference solvers**: an exact search for small instances (the "answer key") and classical
   baselines behind one interface.
5. **Agents**: random, tabular Q-learning (tiny instances), PPO with a permutation-invariant
   set encoder and masked candidate scoring. Room for MCTS / AlphaZero-style search later.
6. An **evaluation harness** that compares any agent or baseline on any benchmark set with the
   same metrics.
7. A **shared mixing-DAG format** that every solver and agent outputs, and that later stages
   (scheduler, router) will consume.

### Non-goals (for now)
- No grid, droplet positions, routing, electrode degradation, contamination or runtime faults
  inside the sample-prep environment. Those belong to later packages.
- No hardware interface.
- No hyperparameter-tuning framework beyond config overrides.

---

## 2. Hard design rules (apply everywhere)

1. **The environment does all arithmetic. The network only scores.** Compositions, volumes,
   feasibility, costs and resulting states are computed exactly in `meda.core`. Networks never
   compute a ratio.
2. **No floats in `meda.core`.** Compositions are exact rationals (integer numerators over a
   common integer denominator). Floats appear only when building observations for networks.
3. **No `torch` (or any ML library) import in `meda.core`, `meda.generators`, `meda.solvers`.**
   These must be usable by classical code and tests without a GPU.
4. **Hard constraints are enforced by masking, never by reward penalties.** An illegal action
   must be impossible to select.
5. **Core state is immutable and hashable; transitions are pure functions.**
   `apply(state, action) -> (next_state, step_cost)` with no hidden side effects. This is
   required for exact search, tabular methods, MCTS and caching.
6. **Determinism.** Same instance + same action sequence → same states and costs, bit for bit.
   All randomness goes through a passed-in `numpy.random.Generator`.
7. **Every solver and agent outputs the same `MixingDAG` format** (section 7), validated by the
   same validator.
8. **Every open physical assumption is a config value**, not a constant in code (section 15).
9. **Permutation invariance.** Fluid order, droplet order and target order carry no meaning.
   Canonical ordering is used only for hashing and for stable candidate indexing. No network
   weight may belong to a particular fluid, droplet or target position (1.4).

---

## 3. Technology stack

Python 3.11 or newer. Use the latest stable releases at setup time; pin them in the lock file.

| Purpose | Library | Notes |
| --- | --- | --- |
| Environment manager | `uv` | `pyproject.toml` + `uv.lock`. Plain pip also works |
| Arrays | `numpy` | Observations, vectorised features |
| Exact arithmetic | Python `int` / `math.gcd` | Arbitrary precision; no `fractions.Fraction` in hot paths (slow) |
| Env API | `gymnasium` (1.x) | `reset`, `step`, `Dict` observation, `Discrete` action |
| Deep learning | `torch` | CUDA build matching the workstation driver (RTX A5000) |
| Config | `hydra-core`, `omegaconf` | Composable YAML configs, command-line overrides, multirun sweeps |
| Logging | `tensorboard` | Default |
| Experiment tracking | `wandb` | Optional, off by default |
| Results | `pandas`, `pyarrow` | Results tables as Parquet |
| Plots | `matplotlib` | |
| Integer programs | `scipy` (`optimize.milp`, HiGHS) | Literature baselines whose paper solves an ILP (NFSP, 10.4). Never in `meda.core` or the env |
| DAG utilities | `networkx` | Validation, topological order, critical path. Not used in the env hot path |
| Console | `rich`, `tqdm` | |
| Tests | `pytest`, `hypothesis` | Property-based tests for conservation and exactness |
| Lint / format | `ruff` | |
| Types | `mypy` (or `pyright`) | Strict on `meda.core` |
| Hooks | `pre-commit` | ruff + mypy + pytest -q on core |
| Optional baseline trainer | `sb3-contrib` (`MaskablePPO`) | Works because the action is `Discrete` + mask (section 9). The main PPO is in-house |
| Optional speed-up (later) | `numba` | Only after profiling shows a need |

Why an in-house PPO (CleanRL style) and not only Stable-Baselines3: the policy must score a
variable list of candidate actions using pointer-style gathers from a set encoder. That is
simpler to write and debug in a short, single-purpose implementation. `MaskablePPO` is kept as
an optional cross-check.

---

## 4. Repository layout

```
meda-da/
├── CLAUDE.md                  # rules for Claude Code (short; points here)
├── SPEC.md                    # this document
├── README.md                  # how to install, run, test
├── pyproject.toml
├── uv.lock
├── .pre-commit-config.yaml
├── .gitignore                 # outputs/, wandb/, .venv/, __pycache__/, *.ckpt
├── configs/
│   ├── config.yaml            # Hydra root: defaults list
│   ├── chip/                  # physical limits (section 5.2)
│   │   ├── meda_m8.yaml
│   │   └── dmfb_m2.yaml       # 1:1 mixing only, for comparison with DMFB literature
│   ├── costs/
│   │   └── default.yaml       # cost weights (section 6.5)
│   ├── stages/                # stage designs over constraint cells (8.3)
│   ├── regime/                # training regimes: sequential, expanding, mixed (8.3)
│   ├── generator/             # p(s0) definitions (section 8)
│   │   ├── tiny_dilution.yaml
│   │   ├── dilution_multi.yaml
│   │   ├── mixture_single.yaml
│   │   └── mixture_multi.yaml
│   ├── env/
│   │   └── sample_prep.yaml   # padding sizes, step limit, observation options
│   ├── agent/
│   │   ├── random.yaml
│   │   ├── tabular_q.yaml
│   │   └── ppo.yaml
│   ├── train/
│   │   └── default.yaml
│   └── eval/
│       └── default.yaml
├── benchmarks/                # versioned instance sets (section 8.4), JSON
│   └── README.md
├── src/meda/
│   ├── __init__.py
│   ├── core/                  # exact rules; no ML imports
│   │   ├── composition.py     # exact rational composition vectors
│   │   ├── fluids.py          # Fluid, FluidKind
│   │   ├── chip.py            # ChipLimits
│   │   ├── problem.py         # Target, Experiment, Instance
│   │   ├── state.py           # Droplet, PrepState (immutable, hashable)
│   │   ├── actions.py         # Mix, Output, Discard (+ canonical keys)
│   │   ├── rules.py           # legal_actions(), apply(), is_terminal()
│   │   ├── costs.py           # CostWeights, StepCost, cost accounting
│   │   ├── dag.py             # MixingDAG, builder, validator, JSON I/O
│   │   └── noise.py           # NoiseModel interface (phase 2); NoNoise default
│   ├── envs/
│   │   ├── sample_prep_env.py # Gymnasium env
│   │   ├── encoding.py        # state -> padded numpy observation; candidate features
│   │   └── wrappers.py        # episode stats, curriculum hook, preference weights
│   ├── generators/
│   │   ├── sampler.py         # random instances from a generator config
│   │   ├── synthetic.py       # forward-built instances with a known feasible plan
│   │   ├── stages.py          # stage design over cells; MixtureSource
│   │   ├── regime.py          # training regimes: stage shares and promotion
│   │   ├── curriculum.py      # v1 ladder's staged difficulty schedule
│   │   └── benchmark_io.py    # read/write versioned benchmark files
│   ├── solvers/
│   │   ├── base.py            # Solver protocol
│   │   ├── exact_search.py    # uniform-cost / A* over canonical states
│   │   ├── fallback.py        # cheap cost-to-finish estimate (truncation penalty)
│   │   └── baselines/
│   │       ├── naive.py       # each target built independently
│   │       ├── tree.py        # split tree: every reachable target, any number of fluids
│   │       ├── share.py       # sharing pass: the constructions plus reuse across targets
│   │       ├── bitscan.py     # 1:1 binary dilution (DMFB classic)
│   │       ├── paper_graph.py # published methods' n-input graphs, replayed as 2-input mixes
│   │       ├── facda.py       # DFM and FacDA, MEDA dilution (Kundu et al. 2022)
│   │       ├── dfmm.py        # DFMM, MEDA mixture (Kundu & Roy 2022)
│   │       ├── generic.py     # Generic sample preparation (Poddar et al. 2022)
│   │       └── mrcm.py        # MRCM, cost-weighted MEDA mixture (Liang et al. 2019)
│   ├── agents/
│   │   ├── base.py            # Agent protocol
│   │   ├── random_agent.py
│   │   ├── tabular_q.py
│   │   ├── ppo/
│   │   │   ├── networks.py    # set encoder, candidate scorer, value head
│   │   │   ├── policy.py      # masked categorical over candidates
│   │   │   ├── rollout.py     # buffer, GAE
│   │   │   ├── collector.py   # workers collector: one env and a policy copy per process
│   │   │   └── ppo.py         # update loop
│   │   └── mcts/              # reserved; AlphaZero-style search (milestone 9)
│   ├── analysis/
│   │   ├── dag_metrics.py     # proxy and structural metrics of a DAG (section 12)
│   │   ├── evaluate.py        # run solver/agent on a benchmark -> results table
│   │   ├── compare.py         # tables: gaps to optimum and to baselines
│   │   └── plots.py
│   ├── pipeline/              # execution harness (section 14)
│   │   ├── interfaces.py
│   │   ├── platform.py        # counts and durations (M10)
│   │   ├── opgraph.py         # DAG -> operations (M10)
│   │   ├── schedule.py        # list scheduler, validator, metrics (M10)
│   │   └── schedule_ilp.py    # exact check, small graphs (M10)
│   ├── utils/
│   │   ├── seeding.py
│   │   ├── logging.py
│   │   └── checkpoint.py
│   ├── train.py               # Hydra entry point for training
│   └── evaluate_cli.py        # Hydra entry point for evaluation
├── scripts/
│   ├── profile_env.py         # env steps per second
│   ├── make_benchmark.py      # build and freeze a benchmark set
│   └── regime_report.py       # compare regime runs, apply the decision rule (8.3)
├── tests/
│   ├── core/
│   ├── envs/
│   ├── generators/
│   ├── solvers/
│   ├── agents/
│   └── analysis/
├── notebooks/                 # exploration only; never imported by src/
└── outputs/                   # Hydra run directories (gitignored)
```

---

## 5. Domain model (`meda.core`)

### 5.1 Fluids and compositions

**Fluid** (`fluids.py`), frozen dataclass:
- `id: int` — index 0..F−1 within an instance.
- `name: str`
- `kind: FluidKind` — `SAMPLE`, `REAGENT`, `BUFFER`.

**Composition** (`composition.py`): an exact point on the probability simplex over the F fluids
of an instance.
- Stored as `num: tuple[int, ...]` (length F, all ≥ 0) and `den: int` (> 0), with
  `sum(num) == den` and `gcd(*num, den) == 1` (canonical, reduced form).
- Constructors: `pure(fluid_id, F)`, `from_ints(num, den)` (reduces), `from_ratio(parts)`
  (e.g. `(2, 1, 1)` → 2/4, 1/4, 1/4).
- `mix(c1, k, c2, l) -> Composition`: exact `(k·c1 + l·c2) / (k + l)`, reduced.
- `linf_distance(c1, c2) -> Rational`: max over fluids of |c1_f − c2_f|, returned as an exact
  `Rational`. Never a float.
- `Rational` (same module): reduced fraction with positive denominator; `+ − ×`, comparisons,
  `Rational.parse` for config values (int, `"a/b"`, decimal string, or float read through its
  shortest decimal repr, so `0.1` → 1/10). `float(r)` exists only for observations and rewards.
- `to_float_array() -> np.ndarray`: only for observations.
- Hashable and totally ordered (for canonical sorting).

### 5.2 Chip limits

**ChipLimits** (`chip.py`), frozen, loaded from `configs/chip/*.yaml`:

| Field | Meaning | Default (meda_m8) |
| --- | --- | --- |
| `max_mix_volume` (M) | Largest volume one mix may produce: k + l ≤ M | 8 |
| `min_mix_volume` | Smallest mix volume | 2 |
| `unit_volume` | Volume unit (all volumes are integers in this unit). Informational: the core only counts units | 1 |
| `min_droplet_volume` | Smallest droplet allowed after any take or split | 1 |
| `allow_partial_take` | A mix may take k < v units from a droplet of volume v (the rest stays as a droplet) | true |
| `storage_capacity` | Max number of non-reservoir droplets on chip after any action; null = no limit (0.61) | 10 |
| `max_denominator` | Mixes whose result denominator exceeds this are illegal (sets the accuracy level) | 256 |
| `allow_same_composition_merge` | Allow merging two droplets of equal composition (volume consolidation) | false |

`dmfb_m2.yaml` sets `max_mix_volume: 2`, `min_mix_volume: 2` (1:1 only) for comparison with
DMFB methods.

**No storage limit (0.61, D-110).** `storage_capacity: null` poses sample preparation without a
chip: how many droplets wait at once is then a property of the schedule (Stage B reports it),
not a rule of the plan. `has_storage_limit` tells the two apart and `without_storage_limit()`
returns the same mixing model with none. Every chip config keeps its limit.

### 5.3 Problem instance

**Target** (`problem.py`), frozen:
- `id: int`
- `experiment_id: int`
- `composition: Composition` — the desired ratio vector.
- `tolerance: Rational` — satisfied if `linf_distance(droplet, target) ≤ tolerance`.
- `droplet_volume: int` — volume of each delivered droplet, in units.
- `demand: int` — number of droplets required.

**Instance**, frozen:
- `instance_id: str`
- `fluids: tuple[Fluid, ...]`
- `targets: tuple[Target, ...]`
- `chip: ChipLimits`
- `step_limit: int | None` — most actions a plan may take; null = no limit (0.61, D-110).
- `metadata: dict` — generator name, seed, generator version, optional known upper bound.
- `without_execution_limits()` — the chip-free problem (0.61): the same fluids, targets and
  mixing model with no storage limit and no step limit; `has_execution_limits` says whether
  either is set. Removing them only adds options, so a plan legal under the limits stays legal
  once its discards are dropped.
- JSON round-trip (`to_json`, `from_json`); compositions stored as `{"num": [...], "den": d}`.

### 5.4 State

**Droplet**, frozen:
- `uid: int` — unique within an episode, assigned in creation order (stable ids for the DAG).
- `composition: Composition`
- `volume: int`
- `dag_node: int` — the DAG node that produced it.

**Reservoirs** are not droplets in the state. Each fluid f is an implicit source with unlimited
volume and composition `pure(f)`. Actions refer to a reservoir by `Source.reservoir(f)` and to a
droplet by `Source.droplet(uid)`. Reservoirs never count toward storage.

**PrepState**, frozen and hashable:
- `droplets: tuple[Droplet, ...]` — kept sorted canonically (by composition, then volume,
  then uid).
- `remaining_demand: tuple[int, ...]` — per target.
- `step: int`
- `next_uid: int`
- **Ids:** droplet uids and DAG node ids share one counter, `next_uid`. Reservoir f is DAG node
  f, so `next_uid` starts at F. Every new MIX, OUTPUT or WASTE node takes the next value; a
  droplet made by a Mix has `uid == dag_node`. A droplet reduced by a partial take keeps its uid
  and node.
- `canonical_key() -> tuple` — multiset of `(composition, volume)` (uids dropped) +
  `remaining_demand`. Two states with the same key are the same decision situation. Used by
  exact search, tabular Q and caches. `step` is excluded unless the step limit is binding;
  provide `canonical_key(include_step: bool)`.

### 5.5 Actions

Three action types (`actions.py`), frozen dataclasses:

1. **Mix(a: Source, k: int, b: Source, l: int)** — take k units from source a and l units from
   source b, merge and mix. Creates one new droplet of volume k + l and composition
   `mix(c_a, k, c_b, l)`. A taken droplet's remaining volume (v − k) stays on chip as the same
   droplet with reduced volume; if it becomes 0, the droplet is removed.
2. **Output(src: Source, t: target_id)** — deliver `droplet_volume(t)` units of `src` to target
   t. `src` is a droplet, or a reservoir when the target is that pure fluid within tolerance.
   Decrements `remaining_demand[t]` by 1. Remainder stays on chip (or is removed if 0).
3. **Discard(d: uid)** — send the whole droplet d to waste.

Each action has a `canonical_key()` that does not use droplet uids (it uses the referenced
droplets' `(composition, volume)` plus k, l, target). Tabular methods key on this, never on a
list index.

Not included in v1 (add only by changing this spec): explicit `Split`, explicit `Dispense`
(dispensing is implicit in taking from a reservoir), `Store` (storing is implicit: any droplet
on chip is stored).

### 5.6 Legality (`rules.legal_actions(state, instance) -> tuple[Action, ...]`)

A **Mix(a, k, b, l)** is legal iff all hold:
- a ≠ b (as sources); a reservoir may not be mixed with the same reservoir.
- k ≥ 1, l ≥ 1, `min_mix_volume ≤ k + l ≤ max_mix_volume`.
- For a droplet source with volume v: k ≤ v, and if k < v then `allow_partial_take` is true and
  v − k ≥ `min_droplet_volume`.
- The result composition's denominator ≤ `max_denominator`.
- Storage after the action ≤ `storage_capacity` (count: existing droplets − droplets fully
  consumed + 1). Not checked when `storage_capacity` is null (0.61).
- If `chip.allow_same_composition_merge` is false (default), the result must differ in
  composition from both sources (no pure merges of equal compositions). Set it to true if plans
  need to combine two small droplets of the same composition into a larger one.
- Symmetry: Mix(a, k, b, l) and Mix(b, l, a, k) are the same action. Enumerate only the
  canonical one: sources in canonical key order, where droplet keys `("D", composition,
  volume)` sort before reservoir keys `("R", fluid_id)`; for two identical droplets, k ≤ l.

An **Output(src, t)** is legal iff `remaining_demand[t] > 0`, droplet volume ≥ `droplet_volume(t)`,
and `linf_distance(c_src, c_t) ≤ tolerance(t)`. Taking fewer units than the droplet holds follows
the same partial-take rule as Mix (`allow_partial_take`, remainder ≥ `min_droplet_volume`).
Output directly from a reservoir is allowed if the target is a pure fluid within tolerance.

A **Discard(d)** is legal for any droplet on chip when the chip has a storage limit. With no
storage limit (0.61) it is never legal and never listed: it only sends a leftover to waste
earlier, at the same cost, so it cannot make a plan cheaper (leftovers go to waste at the end).

No action is legal once all demand is met or `step == step_limit` (with a null step limit, only
once all demand is met).

**Equivalent actions are listed once.** Two droplets with the same `(composition, volume)` make
actions with the same canonical key; only the one using the smaller uid is enumerated (`apply`
still accepts the other, with the same canonical result).

**Order of the returned tuple is canonical and deterministic** (Output actions first, then Mix,
then Discard; each group sorted by canonical key). The environment's candidate index i refers to
position i.

Legality is defined once, by predicates shared by `legal_actions` and `check_legal(state,
action, instance)`, which raises `IllegalActionError` naming the instance, the step and the
violated rule.

### 5.7 Transition (`rules.apply(state, action, instance) -> tuple[PrepState, StepCost, DagDelta]`)

- Pure function. Raises `IllegalActionError` if the action is not legal (assert in debug, always
  in tests).
- Returns the next state, the cost breakdown of this step (section 6), and the DAG nodes/edges
  this action adds (section 7).
- `step` increases by 1 for every action.
- On success, every droplet left on chip goes to WASTE in the same step; the returned state has
  no droplets.
- `replay(instance, actions) -> (final_state, total_cost, deltas)` applies a plan from the
  initial state (tests, solvers).
- `DagDelta` holds the MIX/OUTPUT/WASTE nodes and edges the action adds. Edges from reservoir f
  use node id f; RESERVOIR nodes themselves are added by the DAG builder (M2).

### 5.8 Termination

- **Success:** all `remaining_demand` are 0. Droplets still on chip become waste (charged in the
  final step's cost).
- **Truncation:** `step == step_limit` without success. Never happens with a null step limit
  (0.61); a solver that searches such a problem sets its own bound on plan length. The final cost adds a truncation penalty
  = `failure_penalty_factor × cost_to_finish(state, instance)` (section 10.3;
  `failure_penalty_factor` and the `cost_to_finish` kind in `configs/env`; factor an integer ≥ 1,
  default 2; kind `share`, default, or `construction`). **Since 0.25 (`share`)** the cost to
  finish is the cheaper of a completion from the current state that reuses the droplets on chip
  and the rebuild, so a half-built intermediate lowers the charge. The guarantee is then per
  state: being cut off costs the factor times a completion that really exists from there, so
  finishing yourself pays whenever your own finish is under factor × the planner's
  (`tests/envs/test_failure_penalty.py`). A whole failed episode can now cost less than the best
  known plan, when its moves were good (E-19: 247 against 475 on val_s1-008). **Under
  `construction`** (0.22–0.24) the rest of this item holds. With factor 1 an
  unfinished plan is never cheaper than finishing *by the construction*, but it can be cheaper
  than finishing with a worse plan: on the stage validation sets a deliberately failed episode
  cost only 1.03–1.33× the best known plan, and the 2026-10-22 pilot learned to finish only
  problems where it beat the construction. With factor 2, failing costs at least 1.8× the best
  known plan on every stage-1–3 validation problem (`tests/envs/test_failure_penalty.py`), so a
  finished plan is preferred unless it is roughly twice the construction's cost.
- **Dead end:** no legal action and not success. Treat as truncation (same penalty). Track the
  rate in evaluation; a high rate means masking or generation needs work.
- `rules.terminal_status(state, instance) -> TerminalStatus | None` returns `SUCCESS`,
  `TRUNCATED` or `DEAD_END` (checked in that order); `is_terminal` is `terminal_status(...) is
  not None`.

### 5.9 Noise hook (phase 2; implement interface only)

`NoiseModel.apply(rng, mix_result: Droplet, a, k, b, l) -> Droplet`. `NoNoise` returns the input
unchanged and is the default. A later `SplitErrorNoise` will perturb taken volumes. When any
noise model other than `NoNoise` is active, the env must report `info["stochastic"] = True` and
exact search is disabled.

---

## 6. Costs and reward

### 6.1 Cost components per step (`StepCost`, all exact integers or rationals)
- `reagent_by_fluid: tuple[int, ...]` — units taken from each reservoir in this step.
- `mix_ops: int` — 1 for a Mix, else 0.
- `waste_volume: int` — units sent to waste in this step (Discard, final leftovers).
- `outputs: int` — droplets delivered.

### 6.2 Episode totals
Sum of step costs, plus derived totals: total reagent, sample volume (fluids of kind SAMPLE),
total waste, total mixes.

### 6.3 Scalar cost
```
cost = Σ_f w_fluid[kind(f)] · reagent_by_fluid[f]  +  w_mix · mix_ops  +  w_waste · waste_volume
```
Weights from `configs/costs/default.yaml`:
```yaml
w_fluid: {SAMPLE: 10.0, REAGENT: 2.0, BUFFER: 0.5}
w_mix: 1.0
w_waste: 1.0
```
These defaults are placeholders: the sample is the scarcest fluid. Make every weight overridable.
The MEDA stages use `configs/costs/geometric.yaml` (chosen 2026-10-20): sample 64, reagent 8,
buffer 1, mix 1, waste 1, e-MRCM's geometric scheme with the buffer kept above 0 (a free
fluid gives degenerate plans). `default.yaml` stays, because the stored optima of the existing
frozen sets use it.

Weights are **exact rationals** (`CostWeights`, parsed with `Rational.parse`; YAML may use ints,
decimals such as `0.5`, or strings such as `"1/3"`). The scalar cost is therefore an exact
`Rational`, and exact search compares plan costs without rounding. Negative weights are rejected
(search needs nonnegative edge costs).

### 6.4 Reward
`reward_t = −float(cost_t)` (the float is made from the exact rational cost, in the env only). γ = 1 (episodes always end).
The return is minus the total plan cost, so maximising return minimises cost.

### 6.5 Preference-conditioned option (multi-objective, later)
If `env.preference_conditioning: true`, each episode samples a weight vector w from a
configured distribution, the reward uses w, and w is appended to the observation globals.
Default false.

### 6.6 No shaping in v1
No distance-to-target shaping (it can punish building shared intermediates). If shaping is
added later, it must be potential-based: `F = Φ(s′) − Φ(s)` with Φ defined in one place.

---

## 7. Mixing DAG format (`core/dag.py`)

The single output format for every agent and solver, and the input format for later stages.

### 7.1 Nodes
| Field | Type | Meaning |
| --- | --- | --- |
| `id` | int | Unique in the DAG. Reservoir f has id f; other ids come from the state's `next_uid` counter (5.4) |
| `type` | enum | `RESERVOIR`, `MIX`, `OUTPUT`, `WASTE` |
| `fluid_id` | int or null | For `RESERVOIR` |
| `target_id` | int or null | For `OUTPUT` |
| `composition` | `{num, den}` | Composition of the fluid at this node |
| `volume` | int | Volume drawn in total (RESERVOIR), produced (MIX), delivered (OUTPUT) or wasted (WASTE) |
| `step` | int | Action index that created the node (for ordering); first use for a RESERVOIR. Without execution limits (0.61) only the construction order: the graph's meaning is its edges |

One `RESERVOIR` node per fluid that is used. One `MIX` node per Mix action. One `OUTPUT` node per
Output action. One `WASTE` node per Discard and per leftover droplet at the end.

`MixingDAG.from_deltas(instance, deltas, totals, producer)` joins the `DagDelta`s of an episode
(in order) and adds the RESERVOIR nodes. `totals` is the producer's reported `StepCost` sum.

### 7.2 Edges
`{src, dst, volume}` — `volume` units flow from node src to node dst.

### 7.3 Validator (`validate(dag, instance, complete=True) -> ValidationReport`)
The report lists `DagError(check, message)` items; `report.ok`, `report.failed_checks`, and
`report.raise_if_invalid()` (raises `DagValidationError` naming the instance). With
`complete=False` (a truncated or dead-end episode) demand may be unmet and MIX droplets may still
be on chip; every other check is unchanged.

`STRUCTURE` is checked first (unique ids, edges between existing nodes, no edge into a reservoir
or out of an OUTPUT/WASTE, OUTPUT/WASTE have exactly one parent, `fluid_id`/`target_id` set
exactly for RESERVOIR/OUTPUT, ids below F only for reservoirs). If it fails, nothing else runs.
Then, each a separate `DagCheck`:
1. `ACYCLIC` (if it fails, nothing else runs).
2. `VOLUME_CONSERVATION`: for every MIX node, inflow = its volume, and its volume = total
   outflow; OUTPUT/WASTE inflow = volume; RESERVOIR outflow = its drawn volume.
3. `COMPOSITION`: each MIX node's composition equals the exact volume-weighted mix of its
   inputs; OUTPUT/WASTE equal their parent; RESERVOIR is the pure fluid.
4. `MIX_LIMITS`: every MIX node volume within `[min_mix_volume, max_mix_volume]`; exactly two
   distinct parents in v1; not two equal compositions unless `allow_same_composition_merge`;
   denominator ≤ `max_denominator`.
5. `OUTPUT_TOLERANCE`: every OUTPUT node's composition within tolerance of its target and its
   volume equals the target's droplet volume.
6. `DEMAND`: number of OUTPUT nodes per target equals its demand.
7. `TOTALS`: reported totals (reagent by fluid, mixes, waste, outputs) match totals recomputed
   from the DAG.
8. `STORAGE`: replaying nodes in `(step, id)` order, the droplets on chip after each step never
   exceed `storage_capacity`. Skipped when `storage_capacity` is null (0.61).
9. `TAKE` (same replay): a node only uses droplets already on chip; a take that leaves a
   remainder needs `allow_partial_take` and a remainder ≥ `min_droplet_volume`; a WASTE node
   takes the whole droplet.

### 7.4 I/O
`to_json(path)`, `from_json(path)`, `to_dict()`/`from_dict()`, `to_networkx()` (networkx is
imported lazily; analysis only). The JSON header has `format: "meda-mixing-dag/1"`,
`instance_id`, `producer` (solver or agent name + checkpoint) and the totals; `from_dict` rejects
any other format.

---

## 8. Problem generation: p(s₀) (`meda.generators`)

### 8.1 Random sampler (`sampler.py`)
`sample_instance(cfg: GeneratorConfig, chip, rng, weights=None, exclude=None) -> Instance`.
`GeneratorConfig.from_dict` reads one `configs/generator/*.yaml` and validates it; unknown keys
are an error. Fields:
- `num_fluids`: how many of each kind (`samples`, `reagents`, `buffers`), each a fixed count or
  a `[low, high]` range drawn per instance. Fluid 0 is always a SAMPLE.
- `num_experiments`, `targets_per_experiment`, `demand`, `walk_mixes`: `[low, high]` ranges.
- `composition_sampler`: one of
  - `dirichlet_snapped`: sample on the simplex over `support_size` fluids, then snap to
    `accuracy_denominator` by largest-remainder rounding, every share at least one unit (so the
    support size is exact). Fluid 0 is always in the support.
  - `reachable_walk`: compositions produced by random legal mixes from the reservoirs
    (`generators.synthetic`), so they are reachable under the chip limits. Redrawn until the
    support really has `support_size` fluids, since a short walk can leave one unused.
  - `fixed_list`: explicit `fixed_compositions` (for tests).
- `target_structure` (0.18): one name or a list drawn from per instance (repeat to weight):
  `independent` (the default: each target from the composition sampler) or `gradient`, a
  linear dilution gradient: one exact denominator D the instance's M can reach (with at least
  T distinct shares), sample shares evenly spaced inside (0, D). Only for plain dilutions
  (`dirichlet_snapped`, support 2, one sample and one buffer). Recorded as
  `metadata["target_structure"]`; enters the config hash only when not `independent`.
- `support_size`: how many fluids are nonzero in a target (dilution = 2: one sample + buffer);
  a fixed value or a `[low, high]` range drawn per target (capped at the instance's F).
  `reachable_walk` takes a fixed value.
- `accuracy_denominator`: a fixed D, or a `[low, high]` range drawn per target (0.15). From a
  range, an exact target (tolerance 0) draws only D whose prime factors are at most the
  instance's M, so every M gets non-dyadic grids it can reach (12 = 2²·3 at M >= 3, 120 at
  M >= 5); a tolerant target may draw any D.
- `tolerance`: a value, or a list drawn from per target (e.g. `[0, "1/200", "1/1000"]`). A
  tolerant target need not be reachable; the witness builds the coarsest reachable composition
  within it (10.4).
- `max_denominator` (optional): the bound on any droplet's denominator for this problem (1.7:
  a property of the problem, not the chip), replacing the chip config's value. A tolerance of
  1/1000 needs grids finer than 256.
- `droplet_volume`: a fixed value or a `[low, high]` range, drawn per target; `[low, M]` ends at
  each instance's own M (1.3: 1 to M, with M drawn per instance). A draw above the
  instance's M raises (no droplet could be delivered); `tolerance`.
- `max_mix_volume`, `storage_capacity` (optional, `[low, high]`): chip inputs drawn per instance
  (1.3). The instance's chip is the configured chip with these two fields replaced and named
  `<chip>-M<m>-S<s>`; the platform constants (min mix and droplet volume, partial take,
  `max_denominator`) stay as configured. Unset, the chip's own values are used.
  A fixed value draws no randomness, and these keys enter the config hash only when set, so
  every config that does not use them samples and hashes exactly as before. An accuracy
  denominator must suit every M in the range (8.3); a draw the naive witness cannot build raises
  naming the instance.
- `step_limit`: an absolute value, or `null` to size it by `step_limit_rule`:
  - `depth` (the default): `ceil(step_limit_multiple × base)`, where base is, summed over every
    delivery, its target's **mix-depth bound** plus one output. The bound is the fewest mix
    levels any plan needs, `ceil(log_M D)` for reduced denominator D (a mix of at most M units
    multiplies a denominator by at most M), so the budget comes from the problem alone and not
    from how good a construction is. Default multiple 4: measured, the witness is at most 2.7 ×
    base (median 1.6–1.9) across the five stages and ranged and mixture settings, so 4 gives
    about the old budget. A limit below the witness length is raised to it and flagged
    (`step_limit_raised_to_witness`); `step_limit_base` and the multiple used are recorded too.
  - `depth_support` (`track2_v1`, 0.22): as `depth`, but each delivery counts at least
    (required fluids − 1) mixes, a fluid being required when its share exceeds the tolerance
    (each mix joins two droplets), and the limit is floored at `WITNESS_FLOOR` (2) × the witness
    length, flagged as above. `depth` under-budgets mixtures: deep mixture witnesses are far
    longer than any problem-only bound, and 13 of 40 stage-2 validation problems allowed exactly
    the witness plan (10 with the fluid term alone). With the floor, every problem allows at
    least twice its known plan.
  - `witness`: `step_limit_multiple` (default 2) times the witness plan length, the rule of
    generator version 1. The five existing stages set it explicitly, so their draws, hashes and
    frozen sets are unchanged.

  `step_limit_multiple` may be a `[low, high]` range, drawn per instance (a randomised budget,
  so the agent sees tight and loose budgets; it already observes steps left). A fixed value
  draws no randomness. A step limit below the witness length is an error.

**Every sampled instance is solvable by construction.** The sampler builds a *feasibility
witness* — a legal plan meeting all demand — before returning, and raises an error naming the
instance if it cannot. The witness comes from the walk's own recipes (`reachable_walk`, stored
in `metadata["recipes"]` so it stays re-derivable from the frozen instance), else from the
naive construction, else from the split tree (10.4); `metadata["witness_source"]` names which.
Naive goes first, so every instance it already witnessed is unchanged. `metadata` records the generator name and version, the config hash, the
composition sampler, `witness_actions`, `witness_source` and, when `weights` is given,
`known_upper_bound` (the witness cost as an exact `"a/b"` string).

**Tolerant targets in the depth rule.** A target's mix-depth bound uses the smallest
denominator of any composition within its tolerance (a plan may deliver that one), so a
tolerant target's budget is not sized by the fine grid it was written on.

**Training from a generator.** `GeneratorSource(config, chip, weights, exclude,
exclude_compositions)` is an env instance source that draws a fresh problem every episode
(picklable, for `AsyncVectorEnv`). A draw no construction can witness raises
`UnwitnessedError` from `sample_instance`; the source redraws it instead of ending a training
run, records the count in `metadata["unwitnessed_redraws"]` (measured: 2 in 150 draws over the
full 1.3 ranges, all at storage 2), and raises after `max_unwitnessed` (100) in a row.
`exclude_compositions` (also a `sample_instance` argument)
holds out target **ratios**: no target of a draw has one, which is what an unseen-ratio test set
needs (whole-problem hashes cannot express it).

`exclude` is a set of canonical instance hashes (8.4) to avoid. A small stage needs it: stage 1
holds only 31 distinct problems, so training must be told which ones the frozen evaluation sets
hold. A stage with nothing left to draw raises rather than looping.

`sample_instances(..., count, unique=True, exclude=None)` draws several; with `unique` it
resamples duplicates and raises if the stage is too small to supply `count` distinct problems.

`dilution_grid(chip, denominator, step_limit, ...)`: every single-target dilution n/D of one
sample with one buffer, deduplicated (the "sweep all targets at an accuracy level" set of 9.2 in
PROJECT_CONTEXT). A deterministic helper, not a p(s₀).

### 8.2 Recipes and synthetic solved instances (`synthetic.py`)
A **recipe** is a mix tree built by random legal mixes from the reservoirs:
- `Draw(fluid_id)` — units taken straight from a reservoir (unlimited);
- `Blend(a, k, b, l)` — build `a`, take k units; build `b`, take l units; mix. The partial take
  is what lets a recipe reach compositions like 3/10 (take 3 of a 5-unit droplet).

A sub-recipe's leftover is discarded, and a recipe used twice is simply built twice: recipes
never share a droplet, which is what makes them *naive* witnesses. `composition_of` gives the
exact product; `witness_plan(instance, recipes)` emits the plan that delivers every target from
its recipe and checks each product lies within the target's tolerance.

`synthetic_instance(...)` marks the products of random recipes as targets, so the plan's cost is
a known **upper bound**. Used for (a) checking agents find plans at least this good, (b) the
`reachable_walk` sampler, and (c) optional imitation warm-start (the AlphaTensor idea:
generating a solved problem forward is easy; solving it backward is hard).

### 8.3 Stages and training regime (`stages.py`, `regime.py`; `curriculum.py` for the v1 ladder)

*Chosen by the user on 2026-10-22 from the Track 2 constraint cells (8.4, Grading references).*

**Stage design** (`configs/stages/track2_v1.yaml`, `StageDesign.from_dict`). A **cell** fixes
one value on each axis: fluids (`dilution` / `mixture`) × targets (`one` / `many`) × demand
(`single` / `multi`) × storage (`loose` / `limited`). Its generator config (8.1) is the design's
`base` updated by each axis value's keys, then by every matching `overrides` entry; the cell's
name (`dilution-one-single-loose`) is the config name. Stage 1 is the `start` cell; each later
stage **adds one axis value**, and its cells are every combination of the values unlocked so
far that no earlier stage holds, minus the **held-out** cells, which are never drawn in
training. Ranges are those of 1.3.

| Stage | Adds | Cells (count) | Track 2 E2 headroom |
|---|---|---|---|
| `s1_dilution` | (start) | dilution · one · single · loose (1) | almost none: a warm-up |
| `s2_mixture` | fluids: mixture (F 3–6, support 3–6) | mixture · one · single · loose (1) | small |
| `s3_demand` | demand: 2–4 | {dilution, mixture} · one · multi · loose (2) | moderate |
| `s4_targets` | targets: 2–10 | {dil, mix} · many · {single, multi} · loose (4) | large (sharing) |
| `s5_storage` | storage: 2–16 | every cell above with limited storage (7) | large |

Every cell: one experiment, `dirichlet_snapped` targets, accuracy D from 4–256 (only D whose
prime factors are ≤ the instance's M for exact targets), tolerance drawn from
`[0, 0, 1/200, 1/1000]` per target (half exact), `max_denominator` 1024 (a 1/1000 tolerance
needs grids finer than 256), droplet volume 1 to M, M 3–10, depth step-limit rule. Loose
storage is 32 (env `N_pad`, standing in for unbounded). Dilution cells with many targets draw a
linear gradient for half their instances (`target_structure`, 8.1).

**Held out:** dilution · many · multi · limited, tested on its own tier-4 set
(`heldout_combo_v2`; `_v1` before 0.21): can the agent combine skills it learned in separate
cells? The headline cell (mixture · many · multi · limited) is deliberately *not* held out, so
the main agent trains on the problem the claim is about.

`final_weights` are the stage shares once every stage is in: 0.05, 0.05, 0.2, 0.35, 0.35 (most
draws where E2 found headroom). A stage's share is split evenly over its cells.

**Measured on 25 draws per cell:** every cell is witnessed (one unwitnessed redraw in 400, at
limited storage); the depth step limit is raised to the witness on about 30% of mixture draws
(flagged per instance, 8.1); step limits reach 600 on the largest cells. On the limited-storage
cells the naive and tree plans almost never exceed the drawn capacity (1 of 180 draws; they keep
2–4 droplets at a time), so whether a uniform 2–16 binds often enough for plans that share is
not yet known (1.7).

**Mixture source.** `MixtureSource(parts)` is the env instance source of a training run: each
episode picks a cell with probability proportional to its weight and draws a fresh problem from
that cell's `GeneratorSource` (never one of the frozen sets' hashes), recording
`metadata["cell"]`. `StageDesign.source(stage_weights, chip, weights, exclude)` builds it.
Picklable, so it works with `AsyncVectorEnv`; it draws only through the env's generator.

**Training regimes** (`Regime`, `configs/regime/*.yaml`). The regimes share the design, the
source and the validation sets, and differ only in the stage shares they ask for:

| Regime | Draws from | On promotion |
|---|---|---|
| `sequential` (E) | the newest stage only | the next stage replaces it |
| `expanding` (C) | stages 1..k: the newest gets `newest_share` (0.5), earlier stages split the rest evenly | the next stage is added; after the last stage passes, the final weights |
| `mixed` (D) | every stage at the final weights from step 0 | never promotes |

A stage **passes** at a validation round when its greedy success rate on its validation set is
at least `min_success` (0.95) and its mean `gap_to_best_known` has plateaued: the best gap of
the last `patience` (3) rounds is not `min_improvement` (0.01) below the best gap before them.
Promotion reads only validation results, never training episodes. A stage that has not passed
after `max_stage_fraction` (0.2) of the run's env steps is promoted anyway, and the event is
marked `forced`. A sequential or expanding regime with stage count × `max_stage_fraction` > 1
is refused at construction: forced promotions at every cap would bring the last stage in after
the budget (5 × 0.3 = 1.5), so it would never train. `num_stages` cuts the design to its first k stages for a pilot (final weights
renormalised). `state_dict` / `load_state_dict` carry the regime across checkpoints (13).

**Comparison experiment** (user-approved, 2026-10-22). Arms `expanding` (candidate), `mixed`
(challenger) and `sequential` (baseline); equal env-step budgets and seeds. Pilot: stages 1–3
(`regime.num_stages=3`), 2 seeds each; then the winner on all five stages with 3 seeds.
`scripts/regime_report.py` reads the run directories and applies the decision rule, fixed
before the runs:
1. Reject a regime whose mean final success over seeds is below 95% on any stage's set.
2. Among the rest, pick the lowest gap to best known, weighted by the final weights.
3. If two regimes' seed ranges of that gap overlap, prefer the simpler (mixed, then expanding,
   then sequential), then the one that forgets less (best validation success during the run
   minus final success, per stage).
"Final" is each run's end-of-run grading, or with `--at-step N` (or `common`, the latest round
every run has reached) its validation round at or before env step N: the pilot may stop once the
curves separate, and runs graded at different rounds are refused rather than compared.
A deferred arm, prioritised level replay over instances (D-PLR,
`notes/training_regime_research.md`), is tried only if C and D both stall.

**The version-1 ladder** (`curriculum.py`, `configs/generator/{tiny_dilution, dilution_single,
dilution_multi, mixture_single, mixture_multi}.yaml`) predates section 1: each stage fixes M and
D. It stays for the frozen sets built from it (`tiny_exact_v1`, `val_stage1_*`), the M5–M8
acceptance tests and `train.source=generator`. `Curriculum(stages, rng, weights, exclude)` is
its per-env promotion schedule on training windows; the regimes above replace it for training.

### 8.4 Benchmarks (`benchmark_io.py`, `scripts/make_benchmark.py`, `benchmarks/`)
A benchmark set is a frozen JSON file (`format: "meda-benchmark/1"`) holding `name`, `version`,
`description`, the generator config it came from, `seeds`, `reference` and the `instances`.
`BenchmarkSet.write` refuses to overwrite a published version (bump `version` instead);
`BenchmarkSet.read(name)` takes a file stem (`tiny_exact_v1`) or a name (newest version).

`reference` maps an instance id to an `InstanceReference(cost, status, producer, detail)`: the
stored answer key. M4 stores the naive witness cost with status `feasible` (an upper bound); M5
replaces it with the exact optimum (status `optimal`) through `with_reference`.

**Lower bounds.** `InstanceReference` has an optional `lower_bound: Rational` (M7; written to
JSON only when set, so older files are unchanged, and never above `cost`), with its producer
named in `detail["lower_bound_producer"]`. A reference is then an interval
[`lower_bound`, `cost`] on the true optimum: `optimal` means the two are equal, `feasible`
means only the upper end is a real plan. Exact search supplies the bound when it times out
(10.2). Every set beyond tier 0 below will hold instances that exact search cannot finish, and
without a bound such an instance can only be graded against another heuristic. A bound is
stored only if it comes from an admissible method; a guessed or extrapolated number is never
written as one (rule 9).

`instance_hash(instance)` is the canonical identity of a *problem*: the fluid kinds, the multiset
of targets and the chip limits (`problem_hash` ignores `max_denominator` and the chip's name,
below). It deliberately ignores the instance id, the metadata and the
step limit, so a training draw cannot slip past the overlap check by being renamed or given more
steps. `check_no_overlap(training, frozen_sets)` raises and names every clash.

**Benchmark tiers.** Each tier answers a different question, and a number from one tier is
never reported as evidence for another tier's question. Tiers 0–1 only show that a producer
works and is near optimal on problems small enough to prove. They say nothing about the problem
class this project targets (MTMD mixture preparation on MEDA with a storage limit). That is
the job of tiers 3–6.

| Tier | Question | Sets | Answer key | Built in |
|---|---|---|---|---|
| 0 Correctness | Does the engine/producer reach a proved optimum? | `tiny_exact_v1` | `optimal` | M5 (done) |
| 1 In-distribution | Does the agent learn its training stage? | `val_s<k>_v1`, k = 1..5 (`track2_v1`); `val_stage1_v2` (v1 ladder) | `optimal`, else [bound, best known] | 0.18 |
| 2 Engine check (DMFB) | Does our core reproduce published 1:1 results? | `dmfb_sweep_v1` | exact search, bitscan, published DMFB numbers | M9 |
| 3 Literature | Do we reproduce, then beat, MEDA methods on their own problems? | `literature_<paper>_v1` | the paper's reported numbers + our reproduction | M9 |
| 4 Generalisation | Does the policy transfer to unseen and larger problems, and to an unseen combination of constraints? | `heldout_combo_v2` (0.21; `_v1` 0.18), `unseen_ratios_v1`, `larger_v1` | [bound, best known] | held-out cell: 0.18; others after training |
| 5 Frontier | How does the agent do where no published method applies? | `frontier_v1` | [bound, best known] (see Grading references) | with the stage design (the mixture fallback exists since 0.12) |
| 6 Assays | Does it work on ratios from real protocols? | `assays_v1` | [bound, best known] | M9 |

Tier 2 and 3 rules:
- **Tier 2 is a test, not a result.** `dmfb_sweep_v1` holds every n/2^d at d = 4..8 under
  `dmfb_m2` (15, 31, 63, 127, 255 targets). It checks the core against published DMFB results
  (bit scanning step counts, GORMA's optimal reactant use, REMIA/WARA/CoDOS from the UCR
  framework). Under M = 2 our action space is strictly larger than a DMFB method's, so a win
  here is meaningless and is never reported as one.
- **Tier 3 is transcribed by hand from the paper PDF**, one set per paper (WSPM, FacDA, MRCM,
  e-MRCM, then DFMM/MTWM). It records the paper's own protocol: target list or sweep, M or Sc,
  accuracy δ and rounding, cost or objective, mixing model, and whether a parent may take only
  1 unit of an intermediate. Many papers report an aggregate over a sweep ("mean operations over
  all 255 targets at δ = 1/256") rather than per-instance numbers. Those go in a set-level
  `published` block that names the paper, table and value, and are compared against the same
  aggregate from `evaluate`. Numbers from memory or from secondary sources are never stored. A
  baseline counts only after its reimplementation reproduces its `published` block (10.4).

Tier 5 rules:
- `frontier_v1` is the intersection that BASELINES.md section 1.2 identifies as open: k:l
  mixing, N ≥ 3 fluids, many targets, a per-target demand vector, and a storage capacity that
  binds. It is laid out as **scaling axes**, not a random pile. A base instance is varied along
  one axis at a time: number of targets η, number of reagents N, demand, storage capacity,
  accuracy level, and M. That gives cost-vs-size and time-vs-size curves, including the point
  where exact search stops finishing within its budget.
- The reference for each instance is the interval [lower bound, best known], where best known
  is the cheapest of naive (which handles demand), exact search at a long budget, and any
  published method adapted to the instance. Adapted results are labelled `adapted`, for example
  e-MRCM run per target and then replicated to meet demand, and are never presented as the
  published method.
- Both prerequisites are met: env padding covers the 1.3 ranges (0.15; beyond them it raises,
  and with observation v2 padding is a memory setting, 9.2), and the cost-to-finish fallback
  supports mixtures (10.3, since 0.12).
- **Claim rule.** "No published method can attempt these" is false as written. Naive always
  produces a plan, and an exact solver can attempt any instance given unlimited time. Report
  what was measured instead: the instance lies outside every published method's input class,
  exact search did not finish within budget B, and the agent's cost is within x of the lower
  bound and y below the best adapted baseline, at inference time t.

**Grading references (Track 2 experiments E1–E3, `notes/track2/`, 2026-10-21).**

*Cells.* A problem's constraint cell is fluids (dilution / mixture) × targets (one / many) ×
demand (1 / more) × storage (unbounded / limited). Published MEDA heuristics cover only the cells
with demand 1 and unbounded storage (WSPM, FacDA, MRCM, e-MRCM, MTWM; the map is in
`notes/track2/e1_coverage.md`). The **frontier** is exactly: demand > 1 together with many targets
or a mixture, plus every cell with limited storage. In a covered cell the agent is compared with
every method that applies, on each method's own metric and on every proxy column of 12.1, not
only on the weighted cost, since each heuristic optimises a different objective.

*References, and what each proves:*
| Reference | Available | Proves |
|---|---|---|
| exact optimum (10.2) | small problems only (measured: 16% of small draws within 60 s; almost none with ≥ 4 deliveries) | the true gap |
| lower bound (10.2) | every size | `gap_to_lower_bound`: the agent is at most that far from optimal |
| naive and split tree (10.4) | every size | a floor baseline; they never share across targets, so beating them is a weak result |
| published methods | covered cells, as each is reproduced (tier 3) | "beats the state of the art" |
| adapted methods | frontier: 1:1 demand/storage planners (MTMD, DDMT, NFSP; a 1:1 plan is a legal MEDA plan) and MEDA methods run per droplet | labelled `adapted` (claim rule above) |

*Measured.* On the frontier, exact search never improves the construction within 300 s
(0 of 45 medium problems), and the interval [bound, best known] is 28–60% wide (median per cell).
Where the optimum is known, the bound is within 5% of it whenever the optimal plan wastes almost
nothing (14 of 18 multi-target problems). It is loose only when waste is forced, for example a
delivery smaller than the minimum mix volume. So on multi-target problems the width is mostly
the construction's excess, not the bound's (inferred from small problems), and
`gap_to_lower_bound` is a usable certificate at scale.

*Options to strengthen grading, none needed before training:*
1. **A sharing-aware search baseline** (beam or large-neighbourhood search over the engine,
   seeded by the split tree). It tightens the best-known end on the frontier and is the
   non-learned competitor. No new dependency.
2. **Faster exact search** (no re-check of generated legal moves, cached heuristic, dedupe of
   equivalent children). It enlarges the provable region for tier 0/1. No new dependency.
3. **A forced-waste term in the lower bound**, for deliveries a mix cannot produce without
   leftovers. It stays admissible. Cheap. (Whole-unit rounding, a waste term from volume
   conservation and a mix-count term are done in 0.21, 10.2.)
4. **An LP relaxation over fluid flows**, behind the same `lower_bound` field. It needs an LP
   solver (a new dependency, section 3).
5. **An exact ILP/SMT formulation** for small and medium problems. It needs a solver (a new
   dependency).
6. **Mixes with more than two inputs, for comparisons only.** A k-input mix equals a chain of
   k − 1 two-input mixes with identical fluid use and no extra waste (checked in the engine).
   Baseline plans with k-input mixes are expanded into chains and run through the engine.
   `dag_metrics` gains a contracted mix count, which merges a chain in which each intermediate
   is used whole, once and immediately into one mix, so mixes are reported on the papers'
   terms. The agent stays at two inputs.

*Reporting.* Under the fixed 64 / 8 / 1 weights the cost is mostly sample, so sample units
saved are reported next to cost.

Tier 6: `assays_v1` uses target ratios from real protocols, with a citation per instance: PCR
master mix, the colorimetric protein serial dilution, and the scaled Protein 1/4/5/7 family.
Multiplexed IVD is excluded because it has no splitting and no storage, so it is not a
sample-preparation problem (PROJECT_CONTEXT 3.2).

Sets per tier:
- `tiny_exact_v1` — small enough for exact search; every instance has its optimum stored, proved
  by the exact search (`make_benchmark.py --store-optima`). Contents: the four hand-checked cases
  of 17.3 (so M5's two acceptance criteria are one check) plus every distinct dilution n/8 at
  M = 2. Mixed chips, since 17.3 needs M = 2, 4 and 8.

  Each instance runs its chip at **the accuracy level its own targets need**
  (`max_denominator` = lcm of the target denominators). This is what makes the set live up to its
  name: at the chip default of 256 the search has 129 compositions to wander through and does not
  finish, while at the matched level every instance solves in seconds (4.7 s for all ten). It is
  also how the DMFB literature defines things — accuracy level d means denominators of exactly
  2^d, not "up to 256". Storage capacity was left at the chip default, having been measured to
  make almost no difference.

  This set was regenerated in place in M5 rather than being bumped to v2, the one deliberate
  exception to the freeze rule below: v1 had never backed a reported number, and it did not
  satisfy its own defining property, so keeping a known-unsearchable "exact" set would have been
  a trap. A test now enforces the accuracy-level property so this cannot recur silently.
- `val_<stage>_v<n>` — in-distribution validation per curriculum stage. `val_stage1_v1` holds
  8 of stage 1's 31 problems, disjoint from `tiny_exact_v1`, leaving 16 for training. Its answer
  key holds naive costs only, and naive is up to 2.1× the optimum (7/32: 83/2 against 39/2).

  `val_stage1_v2` keeps the same 8 instances (same hashes) and replaces the answer key
  (`make_benchmark.py:build_val_stage1_v2`). Budgets are node counts, not seconds, so it rebuilds
  identically on any machine: 100,000 expanded nodes at the instance's own accuracy (256), and
  50,000 at the matched accuracy level for a better upper end. A plan found at the matched level
  is legal on the real chip too, and is replayed and validated there before it counts. Result:

  | Target | v1 (naive) | v2 | best known / lower bound |
  |---|---|---|---|
  | 1/16 | 20 | optimal 20 | 1 |
  | 9/32 | 32 | optimal 39/2 | 1 |
  | 7/32 | 83/2 | optimal 39/2 | 1 |
  | 11/16 | 39 | [23, 53/2] | 1.15 |
  | 17/32 | 32 | [23, 29] | 1.26 |
  | 19/32 | 83/2 | [23, 29] | 1.26 |
  | 25/32 | 83/2 | [23, 83/2] | 1.80 |
  | 15/16 | 97/2 | [47/2, 97/2] | 2.06 |

  11/16's 53/2 was proved optimal only at the matched accuracy (16). The real instance allows
  256 and so admits more plans, so 53/2 is a best known there, not a proved optimum (an
  earlier note in this spec had it as proved). The loose intervals (25/32, 15/16) are loose at
  the upper end: nothing beat naive there.
- `val_s1_v2` … `val_s5_v2` and `heldout_combo_v2` (0.21, 0.22): the same problems and best
  known plans as the `_v1` sets below, with the 0.21 bound (10.2) as the lower end and the
  0.22 `depth_support` step limits (8.1; at least 2× the witness, 112 of 242 limits raised). Median bound /
  best known per set, v1 → v2: s1 0.38 → 0.66, s2 0.19 → 0.33, s3 0.35 → 0.43,
  s4 0.32 → 0.33, s5 0.33 → 0.39, held-out 0.50 → 0.51; 3 stage-1 instances are now proved
  optimal (bound = construction). Many-target sets barely move: rounding matters little when
  each fluid's total need is large, so their width is the construction's excess or the bound's
  missing terms (forced waste per mix, grading option 3). The design points at these sets.
- `val_s1_v1` … `val_s5_v1` (0.18) — tier 1 for the stages of `track2_v1` (8.3), and
  `heldout_combo_v1` — tier 4, the held-out cell (kept frozen; the first pilot ran on them).
  Built by
  `make_benchmark.py:build_design_set`: `val_size` (40) instances per set split evenly over its
  cells (stage 5 has 7 cells, so 42), seed `val_seed` + stage index, every draw a distinct
  problem; the sets are disjoint from each other and training excludes them all. Graded under
  `costs/geometric` (the design's `costs`; `train.source=regime` refuses other weights).
  Answer key: [lower bound, best known], best known the cheaper of the naive and split-tree
  plans, lower bound the fluid-conservation bound at the root. Exact search proved none of 24
  stage 1–3 draws within 1,000 nodes (1–100 s each), so a node budget buys nothing at these
  sizes. The root bound was loose here: the best known plan is 2.0–5.4 × the bound (median per
  set). Much of that is integer draws: a target holding 1/195 of sample still needs one whole
  unit drawn, which the 0.21 bound counts (`_v2` sets). Promotion (8.3) uses
  `gap_to_best_known`, which the bound does not affect.
- `test_s1_v1` … `test_s5_v1`, `test_heldout_v1` (0.33, D-68) — the paper's tier 1 and
  held-out results: built as the val sets (`make_benchmark.py:build_test`), 100 problems each
  (s5 105: 7 cells), seeds 20261107 + stage index (held-out + 5), no problem shared with any
  non-test set. Answer key [lower bound, cheapest construction]; our method never feeds it.
  The val, lit-bench and E2 sets shaped the method (D-37 to D-66) and are development sets.
- `dmfb_sweep_v1` — tier 2, see above. Built (0.35, D-71; `make_benchmark.py:build_dmfb_sweep`):
  491 problems, one 1-unit droplet each, chip precision 2^d, answer key as the other sets.
- `literature_<paper>_v1` — tier 3, one set per paper, filled manually from the PDF.
  Built (0.34, D-70): `litbench_paper_v1` (Poddar's x/64 at 4X and 8X and the worked examples of
  FacDA, Generic, DFMM and MRCM; seen in development, labelled so) and `test_emrcm_v1`
  (e-MRCM's protocol: 1/512, 4X targets, mixes of at most 8, demand 1, storage 32; one target
  N = 2 all 511, N = 3-5 512 random; many targets 50 random sets per (N, T), N, T in 2..5;
  2,847 problems, seed 20261108; `make_benchmark.py:build_emrcm`). Our weights are per fluid
  kind, e-MRCM's per reactant, so plans are graded under ours and its printed numbers are shown
  beside, not graded. Development twin (0.39, D-72): `val_emrcm_v1`, the same protocol at
  N = 3-5 (120 problems, seed 20261109, `build_emrcm_val`), none shared with any frozen set.
- `unseen_ratios_v1` — compositions excluded from training.
- `larger_v1` — more targets / fluids than any training stage (generalisation test).
- `frontier_v1` — tier 5, scaling axes over the MTMD + storage problem class.
- `assays_v1` — tier 6, protocol-derived ratios.

Train/test separation: training draws from the sampler; evaluation uses only frozen sets.
`check_no_overlap` verifies it by canonical instance hash. On a small stage the separation is
not automatic — training **must** pass the frozen sets' hashes as `exclude` (the `Curriculum`
does), or it will redraw the held-out instances. `BenchmarkSet.hashes()` returns both
`instance_hash` and `problem_hash`; the latter ignores `max_denominator`, because
`tiny_exact_v1` sets it per instance and the same dilution would otherwise hash differently
there and in a stage-1 draw, and the chip's `name`, a label that a generator drawing M sets per
draw. `check_no_overlap` compares `problem_hash`. Hashes are computed, never stored in the
frozen files, so this changed no set.

---

## 9. Environment (`meda.envs.sample_prep_env.SamplePrepEnv`)

### 9.1 API (Gymnasium)
```python
env = SamplePrepEnv(env_config, instance_source, cost_weights, cost_to_finish, hints=None)
# instance_source(rng) -> Instance: sampler, curriculum stage, or FixedInstances(list)
# cost_to_finish(state, instance) -> Rational: truncation penalty (solvers.fallback, M5)
# hints: tables(instance, target_id) for the candidate hint columns (solvers.hints, 0.25)
obs, info = env.reset(seed=None, options=None) # options may pass a specific Instance
obs, reward, terminated, truncated, info = env.step(action_index)
mask = env.action_masks()                      # bool[L_pad]; same as obs["action_mask"]
```
- `action_space = Discrete(L_pad)`. The action is an **index into the current candidate list**,
  which is `rules.legal_actions(state)` in canonical order, padded to `L_pad`.
- If the number of legal actions exceeds `L_pad`, raise a clear error naming the instance (do
  not truncate silently). It is a config value and a memory setting only (9.2).
- Selecting an index that is not a legal candidate raises `IllegalActionError`.
- `reset` raises (naming the instance) if the instance does not fit the padding sizes, if a
  target's `droplet_volume` exceeds `max_mix_volume`, if no action is legal at the start, or if
  `cost_to_finish` exposes `supports(instance)` and it is false (a mixture the naive fallback
  cannot price, 10.3): an unpriceable instance is refused up front, not when it truncates.
  `reset(options={"instance": inst})` runs a specific instance.
- Episode end: success → `terminated`; dead end → `terminated` + penalty; step limit →
  `truncated` + penalty. The penalty already estimates the remaining cost, so agents must not
  bootstrap a value after a truncated step.
- `info` contains: `instance_id`, `cost_breakdown` (this step), `legal_count`, `stochastic`, and
  at episode end `status` (`TerminalStatus`), `success`, `dead_end`, `episode_totals`,
  `plan_cost` and `penalty` (exact `Rational`s), and the `MixingDAG` (as an object, not in obs).
- The env also exposes `env.state`, `env.instance` and `env.legal` (read-only) for solvers,
  tests and search, and `env.set_instance_source(source)` (used by the curriculum wrapper).
- The step limit belongs to each instance (set by the generator), not to the env config.
- The env needs a storage limit (padding) and a step limit (truncation): `reset` refuses an
  instance with either null (0.61), naming the instance. Chip-free problems are solved by the
  solvers of section 10.
- **Snapshot and restore (M8).** `env.snapshot() -> EnvSnapshot` holds everything the env keeps
  between steps: the instance, state, candidate list, droplet birth steps, the DAG deltas and
  totals so far, the plan cost, the done flag and the env's generator. `env.restore(snap)` puts
  it back (it raises if the instance does not fit this env's padding), and `env.observe()`
  rebuilds the current observation. The instance source and `cost_to_finish` are fixed at
  construction and not part of it. A checkpoint taken mid-rollout stores one snapshot per
  worker, so a resumed run continues its half-finished episodes exactly (acceptance (c) of
  M8). Vector envs reach it per worker as the attribute `env_snapshot`
  (`get_attr` / `set_attr`) plus `call("observe")`, and must use
  `AutoresetMode.SAME_STEP`: under `NEXT_STEP` an async worker keeps its pending-reset flag in a
  local variable that cannot be saved.

### 9.2 Observation v2 (`gymnasium.spaces.Dict`, padded, float32 unless noted)

*Status: built (0.11, `envs/encoding.py`); v1 is removed. v2 follows the design rules of 1.4:
every count is a set of rows, never a feature column.*

The observation is a set of **tokens** (fluids, droplets, targets, candidates) plus **pair
matrices** that relate them. No feature column belongs to a particular fluid or target, so
no network weight does either: the same weights read an instance with any number of fluids,
targets, droplets or candidates, on a chip with any M or storage capacity.

| Key | Shape | Content |
| --- | --- | --- |
| `fluids` | [F_pad, D_fluid] | One row per fluid (= its reservoir), by fluid id |
| `fluid_mask` | [F_pad] int8 | Valid rows |
| `droplets` | [N_pad, D_drop] | One row per droplet on chip, in the state's canonical order |
| `droplet_mask` | [N_pad] int8 | Valid rows |
| `droplet_comp` | [N_pad, F_pad] | Composition of each droplet as fractions over the fluid rows |
| `targets` | [T_pad, D_tgt] | One row per target |
| `target_mask` | [T_pad] int8 | Valid rows |
| `target_comp` | [T_pad, F_pad] | Composition of each target as fractions over the fluid rows |
| `droplet_target` | [N_pad, T_pad, 2] | Per (droplet, target): L∞ distance, satisfies flag |
| `candidates` | [L_pad, D_cand] | Scalar features of each legal action (below) |
| `cand_comp` | [L_pad, F_pad] | Composition each candidate produces (its afterstate) |
| `cand_target` | [L_pad, T_pad, 2] | Per (candidate, target): L∞ distance of the result, satisfies flag |
| `cand_index` | [L_pad, 5] int32 | (op, a_type, a_row, b_type, b_row); op 0 = Mix, 1 = Output, 2 = Discard; type 0 = fluid, 1 = droplet, 2 = target; −1 if unused |
| `action_mask` | [L_pad] int8 | Valid candidates (`env.action_masks()` returns the same as bool) |
| `globals` | [D_glob] | Episode and chip quantities (below) |

**Padding sizes are memory settings, not limits of the agent.** `F_pad`, `T_pad`, `N_pad` and
`L_pad` (`configs/env`) size the arrays only. Raising them never invalidates trained weights;
an instance larger than the padding raises an error naming it (never truncated, section 18),
and the fix is a larger padding, not retraining. Config keys (`configs/env`): `F_pad`, `T_pad`,
`N_pad`, `L_pad`, `volume_ref`, `count_ref` (v1 used `F_max`, `T_max`,
`storage_capacity_max`, `L_max`). Batches are trimmed to their largest real row counts before
the network sees them (11.4).

**Scales.** Every volume appears on two scales, because both meanings matter and neither may
be redefined per chip:
- **relative**, `volume / M`: how much of a mixer it fills (what decides which mixes exist);
- **absolute**, `volume / volume_ref`: its size in units, where `volume_ref` is a fixed
  normalising constant in `configs/env` (default 16), the same on every chip.

Counts that matter in absolute terms (remaining demand, steps left, storage capacity) are divided
by `count_ref` (default 16). These normalisers are scales, not caps: values above 1 are legal,
and the observation space bounds them by [0, ∞). Fractions, flags and distances lie in [0, 1].

**Pair conventions.** For a met target, distance is 1 and satisfies is 0 (it is no longer
wanted); the target row's `met` flag says why. Padded pairs are 0 and masked.

### 9.3 Features (`encoding.py`) — the network never does arithmetic

Exactness is unchanged from v1: every result composition and distance is formed as exact
integers (numpy int64) and divided only at the end, so each float is the correctly rounded exact
value; "satisfies" flags are compared exactly in integers. To keep int64 exact,
`max_denominator` and every target composition/tolerance denominator must be ≤ 2^20 (checked at
reset), and tolerances ≤ 1. The denominator feature is `1 − 1/den` (0 for pure fluids).

Column order (as built) is the order of each list below.

**Fluid row (D_fluid = 3):** kind one-hot (sample, reagent, buffer). Kind is a category with a
fixed number of values, not a count. Reserved extensions, each a new column only when its
decision is taken (1.7): cost weight of the fluid (preference conditioning, 6.5), stock
concentration (non-pure stocks).

**Droplet row (D_drop = 6):** volume / M; volume / `volume_ref`; denominator feature; age
(actions since the droplet was made / step limit); distance to the nearest open target;
satisfies-any-open-target flag. The per-target detail is in `droplet_target`.

**Target row (D_tgt = 7):** droplet volume / M; droplet volume / `volume_ref`; tolerance;
remaining demand / demand; remaining demand / `count_ref`; met flag; denominator feature of the
target composition. The composition itself is in `target_comp`.

**Candidate row (D_cand = 27), the afterstate features:** op one-hot (3); k, l, k + l on both
scales (6: k/M, l/M, (k + l)/M, then the same over `volume_ref`; for Output k is the delivered
volume, for Discard the droplet volume, l = 0); the
result's denominator feature; distance from the result to the nearest open target; whether the
result satisfies any open target; this action's reagent units by fluid kind / `volume_ref` (3);
waste it creates / `volume_ref`; droplets on chip after the action / storage capacity. The
result composition is in `cand_comp` and its per-target detail in `cand_target`. Providing the
result of each candidate is the afterstate idea (TD-Gammon): the network judges outcomes instead
of predicting them.

**Hint columns (since 0.25; 10 of the 27).** For a Mix candidate, with the result's exact
reduced composition and volume, the fewest mixes to any open target: (a) **recipe**: along the
recipe for one droplet of the target by the split tree (for `tree.aim(target)`) or by the
sharing pass, one-hot 0, 1, 2, 3, ≥ 4, none; (b) **chain**: along a chain of mixes each adding
one pure fluid (k + l ≤ M), worked back from the aim with enough volume, one-hot 0, 1, 2, none
(depth 2). Output and Discard rows are 0. Why: the network cannot infer from compositions as
floats which intermediate leads to a target (33/40 S at M = 9 is one mix from 1/8 S, far by
distance); on stage 1, a crude version lifted greedy copy success from 25% to 67.5% (E-16).
They are information, not instructions: legality and costs are unchanged. Tables come from
`solvers.hints.CandidateHints(weights)`, injected into the env (`SamplePrepEnv(..., hints)`),
cached per (target, chip, fluid kinds); without it the columns are 0. With the env config's
`hint_source: problem` (0.28, an ablation), the recipe columns instead carry the fewest mixes
along a pure-fluid chain of depth ≤ 4 (one-hot 0..3, ≥ 4, none) and no planner is called. Cost: about 1–2 ms per
step; 5–17 ms per reset median on stages 1, 2, 4 (largest 0.6 s, stage 4).

**Globals (D_glob = 7):** step / step limit; steps left / `count_ref`; droplets on chip /
storage capacity; remaining demand / total demand; remaining demand / `count_ref`;
M / `volume_ref`; storage capacity / `count_ref`. The v1 globals F / F_max and T / T_max are
gone: they tie features to padding sizes, and the masks already say how many rows are real.
Preference weights are appended here when 6.5 is enabled.

**Operands.** `cand_index` names each operand by type and row: a Mix's operands are fluids
(reservoir takes) or droplets; an Output's are a fluid or droplet and the target; a Discard's is
a droplet. Rows index the corresponding token array, so no index depends on another array's
padding.

### 9.2a Observation v1 (removed in 0.11)
Keys `sources` (reservoirs, then droplets), `targets`, `candidates`, `cand_index` [L, 3] and
`globals` [5], with compositions as `F_max` columns and one distance column per target
(`T_max`), so F and T were hard limits of a trained network and volumes were divided by M only.
The M5–M8 acceptance runs before 0.11 used it; nothing trained on it was kept.

### 9.4 Vectorisation and speed
- Must work with `gymnasium.vector.AsyncVectorEnv` (picklable, no global state).
- `scripts/profile_env.py` reports steps/second for each generator config.
- Target: at least 10,000 env steps/second in total with 16–32 async workers on the
  workstation for curriculum stages 1–3. Optimise only after profiling (cache legal-action
  enumeration per canonical state; `numba` only if needed).
- Observation v2 adds pair matrices: `cand_target` is L_pad × T_pad × 2 floats per step (for
  example 2048 × 12 × 2, about 200 KB). The encoder computes them vectorised from the same exact
  integers as the candidate features; profile v2 against v1 before and after the switch.
- **Measured 2026-10-22 (0.18), stages 1–3 of `track2_v1`, random policy.** One env steps at
  about 190–230 steps/s (mean 4.3 ms, p90 8.7, p99 21: legal enumeration and encoding). At the
  default pads one observation is 4.7 MB, almost all candidate padding. The first workstation
  run (32 async workers, A5000) reached only about 280 steps/s with the cores mostly idle: the
  main process deep-copied every padded batch (about 150 MB a step) and the rollout kept views
  into those batches (21 GB). Training vector envs are now built with `copy=False` and the
  trainer keeps one trimmed copy per env before the next step (11.4); without the network,
  7 workers went from 129 to 313 steps/s on a laptop. Workers step in lockstep, so a vector
  step waits for its slowest env; that tail bounds 32 workers at roughly 1,500–2,000 steps/s
  under a random policy, short of the 10,000 target. Fewer droplets on chip (a trained policy)
  make steps cheaper.
- **Measured 2026-10-22 (0.20), same conditions.** Legal enumeration is about 65% of an env
  step and encoding about 30%. Two changes with bit-identical outputs (a hash of every legal
  list, observation and reward over 16,000 random steps across all five stages is unchanged)
  cut a step by about 20%: `legal_actions` skips the gcd when the unreduced mix denominator is
  already within `max_denominator` (the reduced one divides it), and the encoder builds the
  candidate columns from one list instead of per-element array writes. Lockstep efficiency
  (mean step over the slowest of 32) is about 21%: a step averages about 5 ms but its tail
  reaches 25–80 ms on a full chip. The workers collector (11.4) removes the per-step wait.

### 9.5 Wrappers (`wrappers.py`)
- `EpisodeStats`: accumulates totals for logging.
- `CurriculumWrapper`: switches generator stage on promotion.
- `PreferenceWrapper`: samples w per episode when multi-objective mode is on.

---

## 10. Solvers (`meda.solvers`)

### 10.1 Interface (`base.py`)
```python
class Solver(Protocol):
    name: str
    def solve(self, instance: Instance, budget: SolveBudget) -> SolveResult: ...

class PlanBuilder:   # shared by the solvers and by the generators' feasibility witnesses
    """Emits a plan through `core.rules.apply`, so every plan is legal by construction."""
    def reuse(self, composition, need) -> Source | None: ...  # None; the sharing pass overrides
# SolveResult: instance_id, producer, status, dag: MixingDAG | None, totals: StepCost | None,
#   cost: Rational | None (exact plan cost, no penalty), wall_time, nodes_expanded,
#   lower_bound: Rational | None (a proved bound on the optimum when exact search times out; 10.2)
# status: "optimal" | "feasible" | "timeout" | "infeasible" (solvers) | "failed" (an agent
#   episode that did not meet all demand; not a proof of infeasibility)

def without_discards(instance, plan) -> tuple[Action, ...]:   # 0.63, D-110
    """`plan`, legal for `instance`, as a plan for `instance.without_execution_limits()`: the
    same mixes and outputs, discards dropped, droplet uids renumbered. Same graph, same cost
    (a discarded leftover now goes to waste at the end)."""
```

### 10.2 Exact search (`exact_search.py`)
Uniform-cost search (Dijkstra) over `PrepState.canonical_key(include_step)`, edge cost = scalar
step cost (non-negative, exact `Rational`), goal = success. Budget: max nodes, max wall time.
This is the answer key for `tiny_exact_v1`.

`heuristic` selects A*: `fluid_bound` (default) or `zero` (plain Dijkstra). The bound (0.21) is
a sum of three conservation terms, each a lower bound on its own part of the remaining cost:
1. **Fluid draws.** A droplet delivered to target t holds at least
   `droplet_volume * max(0, composition[f] - tolerance)` units of fluid f (L-inf tolerance), and
   fluid f comes only from what is on chip or from reservoir draws, which are whole units. So
   future draws of f are at least `D[f] = max(0, ceil(needed[f] - on_chip[f]))`, weighted by
   the fluid's cost.
2. **Waste.** Every unit on chip or drawn later is delivered or wasted (leftovers go to waste
   at the end): waste ≥ `on_chip_volume + sum(D) - volume still to deliver`.
3. **Mixes.** A unit delivered to a target no pure reservoir fluid satisfies comes from a droplet
   on chip now or from a future mix product, which holds at most M units: mixes ≥
   `ceil((that volume - on_chip_volume) / M)`.

The bound is consistent (each action lowers it by at most its own cost; checked along random
rollouts on every `track2_v1` cell and in the tests), and admissible (never above an optimum
proved by plain Dijkstra on small problems, nor above any construction; the wide check is
`scripts/check_bound.py`, 300 random small problems, run on a many-core machine). Before 0.21 it used
the exact target shares with fractional draws and no waste or mix terms: on tolerant targets it
could exceed the optimum (51% ± 2% at volume 2: 66.26 against 66). Re-opening is allowed (a pop
whose `g` is stale is skipped), so optimality would hold even for an inconsistent heuristic.

**Branch and bound.** The search starts from an incumbent plan (the cheaper of the naive and
split-tree constructions, 10.3, and, since 0.63, of any `seeds` passed to `search` or `solve`:
plans that must replay to success on the instance, or the search raises naming it) and prunes
any node whose `g + h` already reaches the incumbent cost; if nothing cheaper is found, the
incumbent is proved optimal. A chip-free search (D-110) is seeded with the optimum under the
limits with its discards dropped (`without_discards`, 10.1) and the sharing pass's plan:
dropping a limit only adds options, so both stay legal. Without it the search does not finish: cheap buffer dilutions
wander into fine compositions no target needs.

The pruning was added after M7 planning (it was documented but missing). It leaves the ten
`tiny_exact_v1` optima unchanged, and it does not rescue the four `val_stage1_v1` timeouts,
because naive is too loose an incumbent there.

**Lower bound on timeout (M7).** When a budget stops the search, it returns
`lower_bound = min(f_min, incumbent cost)` instead of nothing, where `f_min` is the smallest
`g + h` on the frontier. This is a proved bound on the optimum: with an admissible `h`, some
node of an optimal plan is always on the frontier with `f ≤ C*`. Stale heap entries only carry
a larger `f`, so they cannot lower the minimum. Nodes pruned by the incumbent have
`f ≥ incumbent`, which is why the incumbent caps the bound. Status stays `timeout`, and the
result carries `lower_bound` together with the best known plan. A goal generated more cheaply
than the incumbent replaces it (after a replay confirms the plan and its cost), which tightens
the pruning and improves the best known end of the interval. A test stops the search at
several node budgets on every `tiny_exact_v1` instance and checks the bound never exceeds the
stored optimum. With no
search at all, `h(root)` is already a valid but weak bound. Tighter instance-level bounds, such
as an LP relaxation over fluid flows, can be added behind the same field, each named in
`lower_bound_producer`. This bound is what lets tiers 1 and 3–6 of 8.4 be graded wherever exact
search does not finish.

**`include_step`** (default true) puts the step count in the key, and it is needed for
correctness in general: with it excluded, a state settled cheaply at step 10 blocks a pricier
arrival at step 3 that still had budget to finish, so the search can return a suboptimal cost or
wrongly report infeasible. Set it false only when the step limit cannot bind. An instance with
no step limit (0.63) never has the step in its key, whatever `include_step` says.

**Status.** `optimal` only if the search finished; `infeasible` only if the reachable space was
exhausted with no plan; `timeout` if a budget stopped it. The distinction matters: proving 3/10
unreachable under `dmfb_m2` needs exhaustion, which only happens on a tightly bounded instance
— at the chip's default 10 droplets and 30 steps the same search can only report `timeout`.

### 10.3 Fallback cost-to-finish (`fallback.py`; `share.py` since 0.25)
**`share` (default since 0.25).** `SharingCostToFinish(weights)(state, instance)` = the cheaper
of `share.finish_from(state, instance, weights)` and the rebuild below. `finish_from` runs the
sharing pass (10.4) from `state` with every droplet on chip in its pool, over its target orders,
on a relaxed step limit, and returns the completion and its exact cost (final leftovers not
charged, as for a finished plan). Both are completions that really exist, so the minimum is one
too. Since 0.32 it also takes `lookahead` and `mrcm` (D-64; defaults unchanged, the
penalty uses the defaults). Measured from states along the teacher's plans (E-18): always found; 4–9 ms median on
stages 1–3 and 5, 1.8 s on stage 4. Called once per failed episode, never per candidate.

**`construction`.**
`ConstructiveCostToFinish(weights)(state, instance)`: waste everything on chip, then build each
remaining target's droplets from the reservoirs, per target with the cheaper of the naive and
split-tree constructions (10.4; `cheapest_construction`). Because it is the cost of a completion
that really exists, it can never be below the optimal remaining cost, which is what the
truncation penalty needs — otherwise an unfinished plan could look cheaper than a finished one.
Taking the cheaper construction keeps it as close to the true cost of finishing as these
constructions allow. It is hypothetical, so it is computed on a relaxed instance and need not fit
the step limit that was just exceeded; the chip, storage included, is the instance's own. Both
constructions build each target on its own from an empty chip, so the remaining cost is a sum
over targets, cached per (target, remaining demand, fluid kinds, chip limits), so a generator
drawing a fresh problem per episode does not grow the cache per instance (it is cleared at
200,000 entries; values never depend on it); the object is picklable for `AsyncVectorEnv`.

**Scope.** Every reachable target: one whose reduced denominator has no prime factor above M
(a mix of k + l <= M units can introduce no larger prime), given storage for the tree's depth.
Outside that it raises `UnsupportedFallbackError` naming the instance and the target rather than
inventing a number (rule 9); `supports(instance)` checks before training, and the env refuses
such an instance at reset (9.1). Measured: storage capacity 3 suffices for every 3-fluid target
at denominator 64 on M = 8; at capacity 2, 120 of those 2,079 have no plan. The same estimate
serves as tabular Q's value prior (11.3).

### 10.4 Baselines (`baselines/`)
- `naive.py` (built in M4, which needs it for acceptance): each target droplet made
  independently, no sharing. Two exact constructions — it hits the target composition even when
  tolerance > 0:
  1. **chain** (any number of fluids), when `composition.den <= max_mix_volume`: draw `num[f]`
     units of each fluid in turn, mixing the running droplet with the next reservoir;
  2. **mixed radix** (two fluids), when `den` factorises into factors within
     `[min_mix_volume, max_mix_volume]`: write n in that mixed radix and build
     `s_i = (a_i + s_{i-1}) / e_i` with two 2-input mixes per digit. Under M = 2 this *is*
     bit-scanning. It needs partial takes (it carries 1 unit of the previous droplet).

  Outside that scope (a mixture whose denominator exceeds M, or a prime factor above M)
  `naive_plan` returns `None`: **not found**, never a claim of infeasibility. `NaiveSolver`
  reports status `infeasible` for it, which means only that this construction found nothing.
- `tree.py` (0.12): the **split tree**, for any number of fluids. Factor the target's
  denominator D into mix sizes within `[min_mix_volume, M]`; at the top level with factor e the
  target is an equal-parts blend of e pieces of denominator D / e (consecutive chunks of the
  numerator vector, fluid by fluid, so most are pure); identical pieces merge, each distinct
  piece is a reservoir or is built recursively, and the pieces are folded into a running droplet
  one at a time (every mix at most e times a volume scale s, <= M; about two droplets per level
  on chip). A split's top mix is a multiple of a factor of D, so above M/2 it often cannot hold
  the droplet's volume (ninths at M = 8 come in mixes of 3 or 6). Then the droplet is made by a
  **dilute-up** (0.14): one mix of s units (volume <= s <= M), k units of a built droplet x_a with
  l = s - k units of a pure fluid, x_a = (s·x − l·e_fluid)/k; fewest mixes first, at most 4
  stacked. The split is always tried first, so every plan the split alone built is unchanged
  (checked on 71,250 single targets: 0 changed, 9,508 newly built). With it the tree builds every
  dilution n/D (D <= 64, M-smooth) at every volume up to M for M = 3–10.

  0.15: **storage-aware.** Each recipe's storage peak is computed exactly (the running droplet
  waits on chip while the next piece is built; leftovers go to waste after each mix), and a
  recipe must fit the chip's storage capacity; when the split does not, a dilute-up (at most
  two droplets on chip) or a **blend** does. A blend makes the droplet as one mix of two built
  droplets a and b (a is the target with one 1/D unit moved between two fluids; b is what makes
  the blend exact), needed for a many-fluid target at volume M where neither input can be pure
  (5/16, 5/16, 3/16, 3/16 at volume 3 on M = 3); its inputs use no blends. The search deepens
  one extra step at a time (so the shortest recipe is found first) and stops after
  `SEARCH_BUDGET` = 20,000 expansions per query: a target with no recipe under tight storage is
  "not found" instead of searched for minutes; the budget counts expansions, not seconds, and
  each query starts from an empty memo, so results are deterministic. Measured: at capacity 2
  every 3-fluid 1/64th on M = 8 in the test sample is built (the split alone needs 3 for some);
  6 fluids at M = 3 still need 3–4; the slowest query at capacity 2 takes about 2 s.

  0.15: **tolerant targets.** For a target with tolerance ε > 0 the tree builds the
  composition with the smallest reachable denominator (prime factors <= M, at most
  `max_denominator`) within ε, found exactly (`within_tolerance`; FacDA's ratio
  transformation, which FacDA applies to the nearest grid instead): 70/119 at M = 6 within
  0.005 becomes 7/12. One droplet serves as many deliveries of its target as its top mix allows. It
  builds **every reachable target** (tested exhaustively on 3- and 4-fluid targets at several
  denominators and M), shares nothing between targets, and returns `None` (not found, never
  "infeasible") when storage is too tight or `min_mix_volume` > 2 blocks a factor. Example:
  3/16 S + 5/16 R + 1/2 B at M = 8 is `Mix(S 3, R 5)` then 1 unit of that + 1 of B; naive
  cannot build it (it builds 35 of the 2,079 three-fluid targets at denominator 64 on M = 8).
  It is never cheaper than a proved optimum (tested on `tiny_exact_v1` and small mixtures).
- `bitscan.py`: classic 1:1 binary dilution for two-fluid targets (DMFB literature). Valid only
  under a 1:1 chip, two fluids, and a dyadic target; `applies_to(instance)` gives the reason when
  it does not apply, and the solver then reports `infeasible`. Under M = 2 the naive mixed-radix
  construction *is* bit-scanning (every radix is 2, so the digits are the bits of n), so this
  baseline checks its preconditions and delegates rather than duplicating the algorithm; a test
  asserts the two agree on every dyadic target. It stays a separate named baseline because the
  literature reports it as one.
- **Published single-target methods** (0.28; plan 2.4), implemented from the papers only, with
  the choices each paper leaves open in `notes/lit_bench/selection.md`. Each builds the
  paper's mixing graph (`paper_graph.PaperGraph`: nodes are n-input mixes of pure-fluid units
  and units of earlier nodes); `paper_graph.emit` replays it through the engine, each n-input
  mix as a chain of 2-input mixes (D-29), so our mix count is at least the paper's nm. A method
  that does not take a problem (fluid count, a ratio-sum with a prime factor above M, a last mix
  smaller than the target droplet, the step limit, a search budget) raises `NotApplicable`
  naming the reason; `PaperSolver` reports it as `infeasible` (only: *this* method).
  - `facda.py`: **DFM** and **FacDA** (Kundu et al., TCAD 41(3), 2022), two-fluid dilution.
    FacDA-Transformation moves a tolerant ratio to the next ratio-sum that factorises within
    [2, M]; DFM builds the mixed-radix tree on the least-cardinality factor set; FacDA lets every
    node share volume with any ancestor and draws the fewest sample units (the paper's SMT
    model, solved by exhaustive search, `SEARCH_BUDGET` nodes). Reproduces Fig. 7 and 8 and all
    eight FacDA rows of Poddar et al.'s Table III.
  - `dfmm.py`: **DFMM** (Kundu & Roy, DSD 2022), any number of fluids, the DFM tree on the
    ratio-sum's shortest factor list. Reproduces Fig. 5 (7:7:6 at M = 5).
  - `generic.py`: **Generic** (Poddar et al., TCAD 41(11), 2022), two-fluid dilution, top-down
    chain of mixes of sample, buffer and one intermediate CF. Reproduces Fig. 6(b) and seven of
    the eight MEDA rows of its Table III.
  - `mrcm.py`: **MRCM** (Liang et al., ASP-DAC 2019), any number of fluids, the cheapest of all
    trees in reactant cost (then mixes, then waste), each mixing model's children chosen with
    the least concentration-vector sum (the paper's ILP). Reproduces Fig. 3(a) and the ILP's
    children of section 3.1.
  - `mtwm.py` (0.36): **STWM / MTWM** (Kundu & Roy, TODAES 28(6), 2023), any number of fluids,
    one or many targets, one droplet each. The paper's SMT clauses over DFMM skeletons as an
    exact ILP (HiGHS), least waste, then reagent, then mixes; stops at `NODE_LIMIT` = 2,000
    branch-and-bound nodes with the best graph found. As good as or better than Fig. 15 and
    Tables 1-2 on all but one count (paper log L-10).
  - `robust.py` (0.36): **robust split-less** dilution (Poddar et al., TODAES 26(1), 2020), many
    dyadic targets with demand, each one split-less mix of ECF aliquots from split-less 1:1
    chains; every mix at most M. Reproduces Example 5 (paper log L-11).
  - `mtmd.py` (0.37): **MTCS / MTR / MTMD** (Shalu et al., TODAES 23(4), 2018), mixtures, many
    targets with demand, 1:1 Min-Mix trees with common subtrees, demand by cloning from kept
    droplets; v:v mixes on MEDA. Reproduces Fig. 3 and Fig. 12(b) exactly (paper log L-12).
  - `ddmt.py` (0.37): **MTC** (Mitra et al., TCAD 33(8), 2014) and **DDMT** (Poddar et al.,
    TODAES 27(1), 2021), dilution, many targets with demand, one de Bruijn path (exact ATSP up to
    14 targets) with DDMT's demand rule. Reproduces MTC Figs. 5-6 and DDMT Figs. 3-4 (L-13).
  - `tvoda.py` (0.37): **TVODA** (Kundu et al., TCAD 41(3), 2022), one dilution target in
    Vt = d v units, a forest of FacDA chains solved with `mtwm.solve`. Reproduces Fig. 9's
    forest; its graph no dearer (L-14).
  - `wspm.py` (0.37): **WSPM** with PD sharing and incremental preparation (Li et al., TBioCAS
    11(6), 2017), dilution, exact dilutions only (the paper rounds). Reproduces Figs. 6(c),
    12(a) and 12(d)'s operations and fluids (L-15).
  - `dong.py` (0.38): **splitting-droplet sharing** (Dong et al., JETTA 40(1), 2024), dyadic
    dilution targets x / 2^h, 2^h <= M. Its splitting tree cuts a sample droplet into pieces;
    our engine dispenses exact units, so it is one sample-buffer mix per droplet (L-16).
    Reproduces Fig. 10's and Fig. 8's sample (as units, not droplets).
  - `fukui.py` (0.38): **droplet reuse on DFMM** (Fukui & Yamashita, ISOCC 2024), mixtures, many
    targets: each target is plain DFMM or one leftover D_w mixed e_w : e_n with a DFMM droplet
    D_n (the paper's Eq. 3), the fewest reagent units. Reproduces Fig. 3's D_n (L-17).
  - `simop.py` (0.38): **SIMOP** (Bera et al., SN Comput. Sci. 2:84, 2021), one dyadic dilution
    target, 1:1 chains, exhaustive depth-first search under a user-ordered criterion list (waste
    first in the bench), CFs up to 2^`MAX_BITS` = 2^10 (the paper's accuracy; 11 bits takes
    seconds a CF). Reproduces Table 5 and Table 6's sample,
    buffer and step averages; its waste average not (L-18).
  - `mtda.py` (0.53): **MTDA** (Kamal et al., ACM TODAES 25(3), 2020), dilution, many targets,
    mixer-N (N <= M; the fewest mixes, then least waste, over N unless given): each target's
    tree from its radix-N digits, mixes (a:b), (a:1:b), (a:1:1:b) filling all N units, one
    global table sharing an intermediate N times; targets used whole, demand made separately.
    Reproduces Fig. 5 exactly and Table 4 at two targets (within 10%); at 10-100 targets it
    shares more than Table 4 prints, so its mixes and waste are lower there (our reading, L-23).
- `share.py` (0.24): the **sharing pass**. The targets are built one delivery group at a time
  on one chip; every leftover stays in a pool of idle droplets instead of going to waste. Per
  group it prices, on a copy of the plan, (1) a pool droplet within tolerance, (2) one mix of
  a pool droplet with a reservoir or another pool droplet, (3) the cheapest **chain** of up to
  `CHAIN_DEPTH` = 3 mixes worked back from the target with `dilute_up_input`, each step adding
  a fluid or one of the `BLEND_PARTNERS` = 4 idle droplets nearest the target, down to a pure
  fluid or a pool droplet, and (4) the split tree from scratch, taking any piece already in the
  pool (`PlanBuilder.reuse`); it keeps the least marginal cost per delivery. When a mix needs
  room, the idle droplet furthest from every open target goes to waste first, so a recipe that
  fits an empty chip still fits. Four target orders (given, dearest first, cheapest first,
  nearest neighbour) are run and the cheapest plan is kept, never one dearer than
  `cheapest_construction`. `lookahead = k` rolls each group's k cheapest candidates out to the
  end (pilot method; about k × groups slower, a workstation option). The chain also finds
  cheaper single-target recipes under tight storage (3/4 at volume 2 on M = 6 through 1/2: 132
  against the tree's 196). Measured in paper log E-17: at the proved optimum on 51 of 65 small
  problems, within 1.02 (median) of the lower bound on the medium multi-target dilutions;
  median 0.04 s, at most 34 s per problem on one core.
  `mrcm=True` (0.31, D-61) adds (5) MRCM's cheapest tree for the exact aim (1 or the most
  deliveries a droplet serves), the largest pool droplet of each composition offered as a free
  child; skipped when the aim's denominator has a prime factor above M or MRCM's search runs
  over its budget. MRCM's mixing models are cached per call.
- Further published methods (multi-target MEDA mixing, demand-driven mixture preparation) are
  added later behind the same interface, each with a reproduction test. The sharing pass is
  not one of them: "WSPM incremental" (one droplet per target, leftovers reused in sequence)
  is its nearest relative, but no published method is claimed for it.

### 10.5 Our method: tree search (`search.py`, 0.62, D-111)

`SearchSolver(weights, settings=METHOD_V3)`; `solve(instance, budget)` returns a `SolveResult`
(status `feasible` with the cheapest whole plan seen, replayed and validated, or `infeasible`
if none was seen); `run(instance)` returns a `SearchReport` with the plan, its exact cost, the
improvement trace (CPU seconds, cost), leaves, the moves played, whether the CPU cap stopped it,
the first plan and the root's finish (D-79's novelty check), the finisher's mode and timings,
and the plan-length cap and its hits. `budget.max_seconds` replaces the CPU cap; `max_nodes`
is refused (the search has no node budget).

`SearchSettings` (method-v3 defaults, `METHOD_V3`): `sims` 256 per move, `seconds` 900 (CPU
time of the process, D-78; None = no cap), `first_plan` true, `switch_mean` 20 s,
`switch_min_leaves` 3, `tier_share` 0.5 (the `switch` finisher, D-75 and D-74), and
`max_plan_length` (None: `PLAN_LENGTH_FACTOR` 4 × the first plan's length, or the cheapest
construction's (10.3) if the sharing pass finds no plan). This cap applies only without a
step limit. If neither plan exists and the caller supplied no cap, the solver raises
`SearchNoStartError`, a `ValueError` subclass naming the instance. The default for `mrcm`
is true. RE3 sets it to false to use the plain sharing pass at every leaf.

The search (as `search_check.Search` with a flat prior):
- One tree per real move, kept across moves; after `sims` simulations the most visited child is
  played. Selection by PUCT, `q + C_PUCT × prior × sqrt(N + 1) / (1 + n)`, prior flat over the
  legal actions (5.6, canonical order), ties to the first candidate; an unvisited child's q is
  its parent's value.
- A new node is terminal on success (value from its plan cost), truncation or dead end (value
  -1), checked in the engine's order (5.8). Otherwise the leaf finisher completes the plan from
  it; value `max(-1, (c0 - total) / c0)`, total = exact cost so far + the finish's cost, `c0`
  the root's total (its own finish). Every success and every finish that fits the step limit
  (or the solver's plan-length cap) is offered as an answer; the cheapest is kept.
- Leaf finisher `SwitchFinish`: the sharing pass from the current state with MRCM's tree as an
  extra recipe, chosen greedily (`finish_from(..., lookahead=0, mrcm=cache)`), until MRCM's leaf
  finishes (the root's left out) average more than `switch_mean` seconds over at least
  `switch_min_leaves`; then `TieredFinish`: the plain pass at every leaf and greedy MRCM as well
  while it has used at most `tier_share` of the time. `switch_mean = inf` pins greedy MRCM and,
  with `seconds = None`, makes a run deterministic.
- Without a step limit, a node at the plan-length cap that has not met all demand is a dead end
  for the search, and a finish that would pass the cap is not an answer (`cap_hits` counts
  both). This is a search budget, not a rule of the problem, and is reported.

---

## 11. Agents (`meda.agents`)

### 11.1 Interface (`base.py`)
```python
class Agent(Protocol):
    name: str
    def act(self, obs, mask, deterministic: bool) -> int: ...
    def save(self, path) -> None: ...
    @classmethod
    def load(cls, path) -> "Agent": ...
```
Plus a helper `run_episode(agent, env, instance, deterministic=True) -> SolveResult` so every
agent is evaluated exactly like a solver (it returns the episode's `MixingDAG`, complete or not).

### 11.2 Random agent
Uniform over legal candidates. Used to test the env and as the weakest baseline.

### 11.3 Tabular Q-learning (`tabular_q.py`)
For `tiny_exact_v1`-size problems only. Keys: `state.canonical_key(include_step)` and
`action.canonical_key(state)` — never the candidate index, whose meaning depends on the state.
ε-greedy with a decay schedule to a **floor** (0.1, not 0: convergence needs every pair visited
often). γ = 1.

Because the keys come from the exact state, the agent cannot work from the observation alone (a
padded float array does not identify a state). It reads `env.state` and `env.legal` through
`bind(env)`, and `run_episode` works once bound. That dependence is the honest reason the
tabular rung ends here.

Three settings decide whether it reaches the optimum at all, each measured:

- **`include_step` (default true).** These instances have tight step limits (4 for the 1/4 case
  at M = 4), so the same droplets are worth different amounts early and late, when there is no
  longer room to finish. Sharing one entry blurs the two and the greedy policy settles for a
  worse plan.
- **`step_size` (default 0.5, a constant).** 1/N(s, a) averages every target a pair ever saw,
  and with bootstrapping those targets drift as the future is learned, so early pessimistic ones
  keep their weight. Measured on 1/4 at M = 4: with 1/N, Q(1:1) settles at −16.02 after 1248
  visits where the truth is −15.0, and the agent keeps the worse 1-mix plan.
- **`prior` (default `naive`).** The value of an entry with no data. `naive` is
  `-cost_to_finish` (10.3): pessimistic but realistic, so greedy trusts what it learned and ε
  does the exploring. `fluid_bound` and `zero` are optimistic; the bound was loose (≈8.8 against
  a true 36.5 on 7/8, measured before 0.21), so every unvisited action outranks everything learned and the agent
  chases optimism instead of settling. With an optimistic prior the greedy policy also prefers
  visited actions, since the prior is then a guess rather than a value.

Truncation and dead ends are terminal with no bootstrap: the environment already adds
`cost_to_finish` to that reward, so bootstrapping would count the rest of the plan twice.

Acceptance: matches the exact optimum on every tiny instance it is trained on, **except 3/10 at
M = 8** (see 16).

### 11.4 PPO with a set encoder (`ppo/`)

**Network v2 (`networks.py`).** *Status: built (0.11); v1 is removed.* It reads observation v2
(9.2). Every small MLP is Linear → ReLU → Linear with hidden width d, as in v1. Write
`d` for `d_model`. No parameter's shape depends on F, T, the number of droplets or candidates,
M, storage capacity or any padding size (rule 1.4.1); every aggregation over a set is a masked
mean or a softmax attention, never a sum over a count (1.4.4).

1. **Fluid embeddings, informed by how the targets use each fluid.** For fluid f,
   `use_f = mean over valid targets t of MLP_u([target_comp[t, f]; targets[t]])`, then
   `x_f = MLP_f([fluids[f]; use_f])` → d. Two fluids of the same kind start from the same row;
   they become different through `use_f` whenever the targets use them differently.
2. **Composition embedding**, shared by droplets, targets and candidate results:
   `comp(c) = MLP_c(Σ_f c_f · x_f)`, the fraction-weighted sum of the fluid embeddings. It is
   the same operation as a linear layer on composition columns, except that the weight for
   fluid f is computed from fluid f's own embedding instead of belonging to column f, so it
   exists for any number of fluids.
3. **Tokens.** Fluid tokens `x_f`; droplet tokens `MLP_d([droplets[i]; comp(droplet_comp[i])])`;
   target tokens `MLP_t([targets[t]; comp(target_comp[t])])`; a global token = a learned vector
   + `MLP_g(globals)`.
4. **Set encoder.** A pre-norm Transformer encoder (2–4 layers, 4–8 heads, dropout 0, **no
   positional encoding**) over [global; fluids; droplets; targets], with key-padding masks and
   **relation biases**: for each related pair, every head's attention logit gets a learned
   **linear function of the pair fact with no constant term**, separately in each direction:
   droplet ↔ fluid from `droplet_comp` (the fraction; a 1 → heads map), target ↔ fluid from
   `target_comp` (1 → heads), droplet ↔ target from `droplet_target` (distance, satisfies;
   2 → heads). Each layer has its own maps. A zero fact (a fluid the droplet does not contain,
   a padded pair) and every unrelated pair get bias 0, so the pair facts shape attention
   without becoming columns. *As built:* the layer is written out (pre-norm attention over
   `torch.nn.functional.scaled_dot_product_attention` with the bias as an additive mask, then a
   4d ReLU feed-forward), not `nn.TransformerEncoderLayer`: in eval mode that class switches to
   a fused kernel that treats a per-head float mask differently from training mode (measured:
   logits 0.09 apart, against a spread of 0.05), which would make rollout log-probs disagree
   with those of the update.
5. **Candidate scorer.** For each candidate, concatenate: its scalar features; `comp` of its
   result (`cand_comp`); a target summary `r` = softmax attention over the contextual target
   embeddings, scored by a small MLP of `cand_target` (masked to valid targets); the contextual
   embedding of operand a and of operand b (a fluid, droplet or target by `cand_index` type, or
   a learned blank for Discard); the global token. MLP → one logit. Candidates do not attend to
   each other, so cost stays linear in their number. `comp` uses the fluid embeddings of step 1
   (before the Transformer), so compositions get context only through `use_f`: deliberate.
6. **Masked categorical** (`policy.py`): masked logits are set to the dtype minimum, so a masked
   candidate has probability exactly 0 (rule 2.4).
7. **Value head:** MLP on the global token → scalar. Returns grow with problem size (more
   targets cost more), so value targets span a wide range in mixed-size training. Diagnostic,
   logged from the start: value explained variance per size bucket. Remedy, added only when that
   diagnostic shows the need: per-task or running-scale value normalisation (PopArt; see
   `notes/training_regime_research.md` 3.4).

Known weak spot, to test: two fluids of the same kind that every target uses identically get
identical embeddings. That is right by symmetry for the problem as a whole, but a droplet
mixing them in unequal ratios is then embedded like its mirror image; the exact
`cand_target` relations still tell the outcomes apart. Ablation: a random per-episode identity
feature per fluid (`agent.fluid_identity`; reserved, not built: added with the ablation).

**Batch trimming.** Observations are trimmed to the batch's largest real row count per token
axis (fluids, droplets, targets, candidates; at least 1) before the network sees them, every
array along every axis it has (`policy.KEY_AXES`); the rollout stores each env's observation
trimmed to its own widths and pads each axis only to the widest observation of a minibatch
(`cand_index` with −1, the rest with 0). Candidate counts range from tens to thousands (random
play reaches about 9,300 at M = 10, F = 6, storage 32), so the stored rollout grows with the
mean width rather than the widest step.

**Chunked updates (0.18).** Padding a minibatch of 512 observations to its widest made one
update ask for gigabytes of GPU memory under a random policy on stages 1–3 (widths up to about
5,000; the first workstation run held 21 of 24 GB and hit an out-of-memory retry). The update
now sorts a minibatch by candidate width and splits it into chunks of at most `max_chunk_rows`
padded candidate rows (observations × the widest of them; one wider observation is a chunk of
its own). Each chunk's loss is weighted by its share of the minibatch and the gradients are
accumulated before the one clipped optimiser step, with advantages normalised over the whole
minibatch first, so the update equals the unchunked one (tested to 1e-5); only peak memory
changes. A chunk is built by one preallocated array per key and a slice copy per observation:
`np.pad` per observation and key was most of an update's time (measured on stage 1–3 random
play, 32 × 128 steps: 1.23 s an epoch against 0.17 s).

Measured on the workstation (0.18; 32 async envs, A5000, stages 1–3, random policy, before the
slice copy): an iteration of 4,096 steps took 5.8 s waiting for the env workers, 1.6 s in the
policy and copies and 7.6 s in the update, so about 270 steps/s end to end (the logged
`env_steps_per_second` counts collection only). GPU memory held at 2.7 GB with chunking.

**Network v1 (removed in 0.11).** MLPs on v1 source and target rows (widths fixed by `F_max`,
`T_max`), the same Transformer without relation biases, and the same scorer.

**Algorithm (`ppo.py`, CleanRL style):** vectorised rollouts; GAE(λ); clipped surrogate;
value loss (optionally clipped); entropy bonus; gradient-norm clipping; learning-rate
annealing; several epochs of minibatches per rollout. γ = 1.0 by default (finite episodes).
`reward_scale` (0.15, default 1) multiplies rewards before GAE: with γ = 1 a positive constant
leaves the optimal policy unchanged, and it keeps value targets near unit scale (under
`costs/geometric` an untrained episode returns about −4,750 and the value loss starts near
2×10⁵). Episode metrics stay in plan-cost units.

**As built (M8).**
- `networks.py`: network v2 above, `SetEncoderNet(NetConfig)`. It takes no padding size or
  env size at all, which is what lets one set of weights read any instance.
- `policy.py`: masked logits are set to the dtype minimum, so a masked candidate has
  probability exactly 0. Observations are trimmed per token axis before the network sees them.
  `PPOAgent` implements `Agent` (`save` / `load` keep the weights and `NetConfig` only).
- `rollout.py`: an episode that ended (success, truncation or dead end) is never bootstrapped,
  because the env already charged `cost_to_finish`. The only bootstrap is at the end of a
  rollout, for episodes it cut off. Observations are stored trimmed per env and step, as owned
  copies taken before the vector env steps (`split_obs`: a view would pin the whole padded
  batch, and a `copy=False` vector env reuses its buffer), and padded per minibatch
  (`minibatch_obs`).
- `ppo.py`: `PPOConfig.from_dict` (unknown keys raise; `clip_vloss` added to the config);
  advantages normalised per minibatch. `PPOTrainer` takes the vector env from the caller, so
  where problems come from is not its concern, and it refuses one that is not `SAME_STEP`.
  Its randomness is the torch RNG (sampling) and its own numpy generator (minibatch order).
- `utils/checkpoint.py`: weights, optimiser, counters, torch (and CUDA) RNG, the trainer's
  generator, one env snapshot per worker (9.1) and a free `extra` slot. Loading checks that
  config and observation sizes match, and rebuilds the current observations with `observe`.
- `utils/logging.py`: `metrics.jsonl` (one object per update, the record tests read),
  TensorBoard, and a console line.
- `PPOTrainer` still takes the env sizes, only so a checkpoint is resumed into the same
  observation layout it was saved from.
- Observed on `tiny-sharing-m2` (network v1): the greedy plan reaches the optimum by update 10 (8 envs × 64
  steps). After entropy collapses, the policy occasionally wobbles: with every advantage near 0,
  per-minibatch normalisation scales noise up. LR annealing damps it, and nothing is tuned for
  it yet.

**Default hyperparameters (`configs/agent/ppo.yaml`), starting points only:**
```yaml
d_model: 128
n_layers: 3
n_heads: 4
num_envs: 32
rollout_steps: 128
gamma: 1.0
gae_lambda: 0.95
clip_coef: 0.2
clip_vloss: true
ent_coef: 0.01
vf_coef: 0.5
max_grad_norm: 0.5
lr: 3.0e-4
anneal_lr: true
# fluid_identity: false # reserved for the network v2 ablation (11.4); not built yet
update_epochs: 4
num_minibatches: 8
total_env_steps: 5_000_000
max_chunk_rows: 131072   # candidate rows per forward pass in an update (memory, not maths)
```

**Collectors** (`train.collector`). `lockstep` (default): a vector env (`train.vector`) steps
all envs together and the policy runs once per step on their batch, so each step waits for the
slowest env. `workers` (`ppo/collector.py`, `ActorPool`): one process per env, each holding a
copy of the policy, plays its whole rollout of `rollout_steps` actions alone; the learner then
builds the same `RolloutBuffer` and runs the same update. This is synchronous on-policy PPO with
decentralised actors (as DD-PPO), not an asynchronous method (IMPALA, APPO): no actor ever uses
weights older than the current update. Safeguards:
- every worker receives the same weights, stamped with the update number, and returns its
  rollout with that stamp; a different stamp or length is refused;
- workers share nothing mutable; the learner changes the weights only after every rollout of
  the update is back;
- before the first optimiser step of an update, the learner's log-probabilities and values on
  the first minibatch must equal the collected ones to 1e-3 (absolute log-prob, relative
  value; measured ~1e-6); a larger difference stops training (also checked under lockstep);
- each env samples with its own `torch.Generator` (`actor_seed(seed, i)`) from a batch-1
  forward on one CPU thread, so a run does not depend on timing; the generators are saved in
  checkpoints, and a checkpoint resumes only with the collector that wrote it;
- workers start with `spawn` (never fork a process that has initialised CUDA), ignore Ctrl-C,
  and a failed or dead worker stops the run with its traceback; only env methods that leave
  the episode alone (`set_instance_source`, `observe`) may be called through the pool.
The collected log-probabilities come from a CPU pass and the update's from the training
device, so runs are reproducible per collector but not bit-identical across collectors:
regimes that are compared must use the same collector. Measured on a laptop (6 envs, CPU):
collection took about 3 s per update against 7 s in lockstep.

**Logged every update:** mean episode return, success rate, dead-end rate, mean cost and each
cost component, policy entropy, approximate KL, clip fraction, value explained variance,
legal-candidate count, env steps/second, the largest first-minibatch differences from the
collected values (`collected_logprob_max_diff`, `collected_value_max_diff`), and where the
iteration's time went: `seconds_env` (waiting for the env workers; with `workers`, their whole
rollouts including their policy passes), `seconds_policy` (the rest of collection: policy
forward, copies) and `seconds_update` (the PPO update).

**Imitation warm start (0.23 planned; teacher and hints 0.25; built 0.26; paper log D-30–D-32,
E-15–E-20).** Random play almost never finishes a stage 1–2 problem (E-11), so PPO alone has no
successes to learn from. The teacher is the sharing pass (`share_plan`, 10.4; never dearer than
the construction; `imitation.TEACHERS`, `teacher=construction` keeps the old one). Demonstrations
play its plan through the env and record the teacher's candidate index per step, matching a
mix up to operand order (5.5) and an action on an unlisted identical droplet by canonical key,
with a uid map so later actions follow the droplet the env used (0.27, F-16). By D-31 the teacher is imitated on stages 1–2 only, and RL must
be able to leave it: it is not optimal everywhere, even on stage 1 (E-19).
1. **Copy test** (`scripts/imitation_check.py`): cross-entropy on the teacher's index on fresh
   generator problems (validation and held-out problems excluded); reports agreement (all
   steps and Mix steps alone) on the validation sets' teacher steps and greedy success and gap
   on `val_s1_v2`, `val_s2_v2`; saves the network (`imitation.pt`, a `PPOAgent` file). Passed
   in 0.25 with the hint columns: s1 95%, s2 72.5% (E-20).
2. **PPO from those weights** (0.26): `train.init_from=<imitation.pt>` loads the network into a
   fresh run (config must match; optimiser fresh; ignored on resume). With
   `agent.imitation_coef` w0 > 0, every minibatch adds `w × cross-entropy` on
   `agent.imitation_batch` demonstration steps sampled with the trainer's generator, w falling
   linearly from w0 to 0 over `agent.imitation_steps` env steps; demonstrations are
   `agent.imitation_problems` teacher episodes drawn from the training source before training
   (their own generator, so a resume rebuilds them). Logged: `imitation_coef`,
   `imitation_loss`, `imitation_agree`. Needs `train.source` generator or regime. Pass bar:
   s1 stable at ≥ 90%, s2 rising past the copy test, and more plans cheaper than the teacher's.
   The value head starts untrained while the encoder is shared, so use a `reward_scale` that
   keeps returns near unit (0.01 under `costs/geometric`).

### 11.5 Reserved: search (`mcts/`, milestone 9)
*Since 0.62 the search without a network is a solver (10.5); this section is the network
version, which experiments rejected (paper log D-105).*
AlphaZero-style MCTS (PUCT) using the PPO network's policy and value, on `core.apply` (pure,
so trees can be expanded without copying envs). Trained by making the policy match search visit
counts. Not built now; keep `core` pure so it can be added without refactoring.

### 11.6 Optional cross-check
A thin adapter so `sb3_contrib.MaskablePPO` can train on the same env with a custom feature
extractor. Useful to confirm the in-house PPO is not buggy.

---

## 12. Metrics and evaluation (`meda.analysis`)

### 12.1 DAG metrics (`dag_metrics.py`)
`dag_metrics(dag, instance, schedule) -> DagMetrics`, all exact integers, computed from the DAG
alone (totals are recounted from the nodes, not read from the producer's report).

**Proxy metrics** (what the sample-prep literature reports): `mix_ops`, `outputs`,
`total_reagent` and drawn volume by kind (`sample_volume`, `reagent_volume`, `buffer_volume`),
`waste_volume`, `distinct_intermediates` (distinct MIX compositions) and `sharing_count` (MIX
nodes whose fluid reaches OUTPUT nodes of two or more distinct targets; naive is always 0).

**Structural metrics** (predict how hard the plan is to execute on the chip; no grid needed):
an abstract list schedule. Each MIX or OUTPUT starts as soon as its inputs exist and the mix cap
allows, ties broken by the plan's own (step, id) order. WASTE is instantaneous and happens once
every other use of its droplet has started, so it ends a droplet's life but never adds to the
makespan. Reservoirs are available at slot 0. From it:
- `makespan`: last MIX/OUTPUT finish, in slots;
- `critical_path`: the makespan with unlimited concurrent mixes (longest duration chain);
- `peak_droplets`: most MIX droplets alive at once, a droplet living from its mix's start to
  the start of its last use (to the end, in an unfinished plan). It may exceed
  `storage_capacity`, since the schedule runs operations in parallel that the plan ran in turn;
- `storage_slots`: summed slots that droplets wait on chip between being made and last used.

Config (`eval.schedule`, physical assumptions under rule 8): `mix_duration`,
`output_duration` (slots, >= 1) and `max_concurrent_mixes` (null = unlimited).
These are the "tier-1" cost quantities, unrelated to the benchmark tiers of 8.4.

### 12.2 Evaluation (`evaluate.py`, `compare.py`, `plots.py`, `evaluate_cli.py`)
A `Producer` has a `name` and `produce(instance) -> SolveResult`. `SolverProducer(solver,
budget)` wraps a solver; `AgentProducer(agent, env, deterministic, best_of_k)` wraps an agent
through `run_episode` (greedy, or the cheapest successful plan of k sampled episodes; k > 1 with
`deterministic` is an error). `build_env(cfg, instances)` builds the env both training and
evaluation use.

`evaluate(producer, benchmark, schedule) -> pandas.DataFrame`, one row per instance: benchmark,
instance id, producer, status, `success` (status `optimal` or `feasible`), `cost` (float) and
`cost_exact` (`"a/b"`), the reference (`reference_cost`, `reference_status`, `lower_bound`),
`num_targets`, `total_demand`, the input axes of 1.3 (`num_fluids`, `max_mix_volume`,
`storage_capacity`, `max_droplet_volume`), wall time, nodes expanded, every metric of 12.1, and
gaps.
Gaps are computed exactly from rational costs and only for a successful plan (an unfinished
plan's cost is not comparable):
- `gap_to_optimal` = (cost − optimal) / optimal, only where the reference is `optimal`. A gap
  against a bound or a heuristic is never written into this column.
- `gap_to_best_known` = (cost − reference cost) / reference cost, for every stored reference
  (equal to `gap_to_optimal` where that is proved). Negative means the producer found a plan
  cheaper than every stored reference: a candidate for a new `_v<n+1>` answer key, never
  written back into a frozen set.
- `gap_to_lower_bound` = (cost − lower_bound) / lower_bound, where a positive bound is stored.
  An **upper bound on the true gap to optimal**, the figure reported when no optimum is proved.
- `bound_ratio` = best known / lower_bound per instance: how loose the interval is. A large
  ratio means the instance cannot separate a good producer from a mediocre one.
- `gap_to_<baseline>` for each configured baseline (`compare.add_baseline_gaps`), where both
  plans succeeded.

Every produced DAG is validated (section 7.3), complete if the plan succeeded and partial
otherwise; a failed validation is a hard error, not a metric.

`evaluate_cli` grades `eval.producers` and `eval.baselines` (random, naive, bitscan,
exact_search; tabular Q is graded by `meda.train`, PPO joins in M8) on `eval.benchmark`, with
solvers given `eval.solver_seconds` per instance. Outputs per run: `results.parquet` (one row
per producer and instance), `summary.md` (the benchmark's tier, success rate, and n / mean /
median / 90th percentile per metric over successful plans, plus exact costs per instance) and
`plots/` (cost vs the first baseline, gap-to-best-known histograms with a shared x range, cost
vs number of targets; each producer has a fixed colour across all figures).

### 12.3 Evaluation protocol
- Agents evaluated deterministically (argmax) and optionally with sampling (best of k).
- Fixed seeds; at least 3 training seeds per reported configuration.
- Report on all frozen sets of section 8.4, including `larger_v1` for generalisation. Each
  table states its benchmark tier, and a result answers only its tier's question.
- Report solver and agent wall time alongside cost on every tier. On tier 5, plot both against
  each scaling axis.
- For the agent goal (1.5), report gap and success rate as curves against each input axis of
  1.3, marking where the trained range ends.
- Stage A (chip-free sample preparation, 0.65-0.69, D-110, D-113, F-21–F-23): `scripts/stage_ab.py exp=RE1..RE6`. Every
  plan is replayed and its DAG validated before it counts; each record holds the problem as
  run (chip-free, or under its limits for the comparisons), the DAGs, exact costs and the
  commit (`+dirty` if uncommitted) and the run's identity (commit, sets, limit, costs and the
  SHA-256 of their file, options with defaults written out). Comparisons of limits against
  chip-free compare graphs (`signature`: compositions, volumes, inputs and consumers, by
  Weisfeiler-Lehman refinement, not ids or step order; equal graphs always match, so "graphs
  changed" is a lower bound), not only costs. Restarts (0.66): a problem is done only when
  every expected row is on file (RE1 per mode, RE2 per budget and mode, RE6 per M); a restart
  with another identity, or from uncommitted code over existing records, stops before writing;
  incomplete problems and an unfinished last line are run again after the file is copied to
  `<out>.bak-<time>`; duplicate, conflicting or unreadable records stop the run. Only `workers`
  may change between restarts; a record must hold every expected producer (0.67; one that did
  not apply is present) and a DAG for every plan (0.68). Records are checked on write and on
  restart (0.68): a malformed one (unknown or missing RE6 status, a skipped M without its
  reason, a method status that contradicts its cost) stops the run, an incomplete one is run
  again. RE5's methods are resolved once in `main`, `all` and left out alike. RE6
  statuses: a mixer size is `impossible` only when proved (a target no pure stock satisfies
  within its tolerance, with a droplet larger than M), `unsupported` when the problem cannot
  be posed, else `run`, with each method's own `ok` / `no_plan` / `no_start` (only when the
  solver raises `SearchNoStartError` because it cannot size the plan-length cap) / `timeout`.
  Search plans the root once. Other errors stop the run. An RE6 row that skips a mixer size
  must have a reason and no producers or graphs. For a run, each enabled method needs a
  stats object. A missing method triggers recovery on restart. A null result, a disabled
  method's result or a graph for a failed method stops the run. RE6 summaries check rows
  with a run identity before aggregating and pair costs only on matched successes.
  Gaps are `(cost - L) / L` against exact search's proved bound `L` (the optimum where proved).
  A plan below a proved bound, or a fresh optimum that differs from a stored one, stops the run
  (rule 9). Light trials (`sims=`, `seconds=` overrides) are recorded as such and are not
  results; method-v3's own settings are the default.

### 12.4 Graph report (`graph_report.py`, 0.64, Stage B)

`graph_report(dag, instance, weights, schedule, platform, order_states=ORDER_STATES) ->
GraphReport`: what a finished graph needs from a chip, read from the graph alone (the review of
2026-12-10: storage needs and mixing area are derived from the plan, not imposed on it). The
graph is validated first (rule 7). All numbers are exact integers except the cost, an exact
`Rational`; `as_row()` gives one JSON-ready record.

- **Preparation:** cost, drawn volume by fluid kind, mixes, outputs, waste (as 12.1).
- **Structure:** `depth` (most MIX nodes on one chain from the reservoirs to an output),
  `intermediates` (MIX nodes feeding another MIX), `fan_out` (useful draws per mix product ->
  how many products), `shared` (12.1's `sharing_count`), `mix_sizes`, `largest_mix`.
- **Mixer modules:** the module each mix needs, from the platform's mixer library
  (`configs/platform/meda_grid.yaml`, 14.6: up to 4 units 3 × 3, 5 to 8 units 4 × 4, 9 to 10
  units 4 × 5, extrapolated; placeholders under rule 8); a mix no module holds raises, naming
  the instance. `largest_module`; `peak_mixer_area` (cells) and `peak_mixers` running at once,
  and `makespan`, under 12.1's list schedule with the `eval.schedule` config.
- **Storage.** One rule for all four numbers: a mix product counts from the moment it is made
  until its last useful draw (by a MIX or an OUTPUT); a leftover goes to waste right after that
  draw and never counts as stored. Counts are taken after each operation.
  1. `inventory_peak`: droplets held at once when the plan runs one action at a time in its own
     (step) order, leftovers kept to the end (as the engine holds them without discards). For
     comparison with the old storage numbers only.
  2. `live_peak`: the same order, counting only products still waiting for a useful draw.
  3. `min_sequential` (`OrderPeak`: `peak`, `exact`, `order`, `states`): the smallest live peak
     over every order that runs one operation at a time and respects the graph, outputs taken
     as soon as their droplet exists. Exact by a minimax search over the sets of mixes done,
     within `order_states` (default 500,000; about 20 to 25 mixes); beyond it, an upper bound
     from the better of the construction order and a greedy order, with `exact` false.
  4. Full speed, under the list schedule: `full_speed_peak` (products waiting at once; a product
     in its mixer is not waiting, unlike 12.1's `peak_droplets`), `full_speed_peak_volume`
     (their units not yet drawn), `waiting_time` (slots from a product's mix finish to the start
     of its last useful draw, summed).
  `inventory_peak >= live_peak >= min_sequential.peak` always (tested). The smallest chip a
  graph fits on needs placement and routing (Stage C), not this report.

`scripts/graph_report.py` reports a set: from Stage A records (`records=`, each holding the DAGs
and the problem as run) or from the sharing pass on `sets` in `mode` free or limits; one row per
plan and a mean per set, mode and producer.

---

## 13. Configuration, runs and reproducibility

- Hydra root `configs/config.yaml` with defaults: chip, costs, generator, env, agent, train, eval,
  stages (`track2_v1`) and regime (`expanding`); the last two are read only by
  `train.source=regime`.
- `meda.train` trains one agent. Tabular Q (M6) trains on a frozen benchmark set, one table per
  instance (`train.per_instance`), because it keys on exact states and the acceptance criterion
  is per instance; PPO (M8) will train from the sampler. Each run writes the resolved config,
  one checkpoint per table, and the greedy policy graded by `evaluate` (12.2):
  `results.parquet`, with the training statistics as extra columns, and `summary.md`.
- `meda.train agent=ppo` (M8, built so far) trains one network on the frozen instances that
  `train.benchmark` and `train.instances` select (acceptance (a)). It writes `metrics.jsonl`,
  TensorBoard logs, `checkpoints/last.pt` (every `train.checkpoint_every_updates`, resumable
  with `train.resume=<path>`) and `checkpoints/agent.pt`, and grades the greedy policy into
  `results.parquet` and `summary.md`. Every `train.eval_every_updates` it also grades the
  training instances (`eval/` in the logs). `train.collector` picks `lockstep` (with
  `train.vector`: `sync` or `async` workers) or `workers` (11.4);
  `train.device: auto` picks CUDA when available, else CPU (MPS is opt-in).
  `train.gpu_memory_fraction` (default 0.5) caps how much of the GPU's memory the process may
  allocate (`torch.cuda.set_per_process_memory_fraction`): the workstation is shared, so a run
  that needs more raises an out-of-memory error instead of crowding out other users.
- `train.source=generator` (0.15, PPO only): every episode draws a fresh problem from the
  `generator` config (`GeneratorSource`, 8.1), never one of `train.exclude` (default
  `tiny_exact_v1`, `val_stage1_v2`) or of `train.benchmark`, which then serves only to grade.
- `train.source=regime` (0.18, PPO only): draws from the cells of the `stages` design at the
  shares `regime` sets (`MixtureSource`, 8.3), on the design's own chip config, excluding every
  validation set of the design and `train.exclude`. Every `train.eval_every_updates` the greedy
  policy is graded on every stage's validation set (`eval/<stage>/...` in `metrics.jsonl`, the
  forgetting record; `eval/seconds` the time taken), then the regime may promote and the new
  shares go to every env worker (`call("set_instance_source")`), taking effect at its next
  reset; stage shares are logged under `regime/weight`. The round runs before the checkpoint, so
  `last.pt` holds the regime after it (`extra["regime"]`); a resume restores the regime and
  resends the shares. The run writes `regime.json` (state and promotion events) and grades the
  final policy on every stage's set and on the held-out set (`results.parquet` with a `stage`
  column, one `summary_<set>.md` each). Measured on a laptop: a round over the three pilot sets
  (120 instances) with an untrained policy takes about 10 s.
- Example commands:
  ```bash
  python -m meda.train agent=tabular_q
  python -m meda.train agent=tabular_q train.benchmark=tiny_exact_v1 agent.episodes=40000
  python -m meda.train agent=ppo "train.instances=[tiny-sharing-m2]" env.L_pad=128
  python -m meda.train agent=ppo train.resume=outputs/<run>/checkpoints/last.pt
  python -m meda.train -m agent.lr=1e-4,3e-4 seed=0,1,2        # sweep
  # regime pilot (8.3): 3 regimes x 2 seeds on stages 1-3
  python -m meda.train -m agent=ppo train.source=regime costs=geometric train.vector=async \
      agent.reward_scale=0.015625 agent.total_env_steps=<budget> \
      regime=sequential,expanding,mixed regime.num_stages=3 seed=0,1
  python scripts/regime_report.py multirun/<date>/<time> --out notes/track2/regime_pilot.md
  python scripts/regime_report.py outputs/pilot --at-step common   # runs still going or stopped
  python -m meda.evaluate_cli eval.producers=[random,naive,exact_search] eval.benchmark=tiny_exact_v1
  ```
- Each run directory stores: the resolved config, git commit hash and dirty flag, seed, library
  versions, TensorBoard logs, checkpoints (`last.pt`, `best.pt` by validation cost), and
  evaluation results.
- `utils/seeding.py` seeds Python, NumPy and Torch, and creates per-worker generators.
- Checkpoints contain model weights, optimiser state, step counters and the config, so training
  can resume.

---

## 14. Execution harness (`meda.pipeline`)

*0.45 (paper log D-84); M10 built in 0.46 (E-83). Source: the user's document "MEDA execution
after the sample-prep DAG" (2026-11-10), sections 1-14.*

### 14.1 Purpose and scope
The harness runs any mixing DAG (section 7) through the chip's later stages and returns what the
plan costs to execute: completion time, storage, washes, failures. It is the exact simulator for
every stage after sample preparation, as `meda.core` is for sample preparation, and the cost
oracle the DAG was designed for. Every stage is classical first; a stage gets search or learning
only after the harness has measured where execution time goes (D-84).

The research question it serves (MTMD-specific, D-84): **do the savings from shared
intermediates survive execution, and if not, can planning that sees execution cost keep them?**
Sharing is where our method gains (E-78, E-80), and it is what makes droplets wait on the chip.

Stages and milestones, in build order (16):

| Stage | Module | Milestone |
| --- | --- | --- |
| Platform model (counts and durations) | `pipeline/platform.py` | M10 (built) |
| Operation graph builder | `pipeline/opgraph.py` | M10 (built) |
| List scheduler + schedule validator + exact check | `pipeline/schedule.py`, `pipeline/schedule_ilp.py` | M10 (built) |
| Chip geometry and layout | `pipeline/geometry.py` | M11 (designed, 14.6) |
| Module placement | `pipeline/placement.py` | M11 (designed, 14.7) |
| Space-time A* router | `pipeline/router.py` | M11 (designed, 14.8) |
| Executor (list scheduling on the grid), run validator and metrics | `pipeline/executor.py`, `pipeline/run_check.py` | M11 (designed, 14.9-14.10) |
| Wash rule, detector changeover on the grid, cost record | later | M12 (designed after M11) |

Rules 1-9 of section 2 apply, with "core" read as "harness" for rules 2, 5, 6, 8 and 9: time is
an integer number of ticks, every value is exact, the scheduler is deterministic, every physical
number lives in config, and an impossible schedule raises an error naming the instance.

### 14.2 Platform model (`pipeline/platform.py`, `configs/platform/*.yaml`)
`Platform` is a frozen dataclass read from config. M10 needs counts and durations only; cells
and coordinates join in M11.

| Field | Meaning | Default (`meda_default.yaml`) | Status |
| --- | --- | --- | --- |
| `tick_ms` | length of one tick, for reporting only | 1000 | placeholder |
| `mixers` | mixes that can run at once (bounded by area) | 4 | placeholder (a Mix-8 block is ~7% of a 30x30 array) |
| `ports_per_fluid` | dispense ports per reservoir, capacity 1 each | 1 | doc §2 |
| `detectors` | detection sites, capacity 1 each | 2 | placeholder (1-4 in the literature) |
| `storage_capacity` | droplets that may wait on chip at once (count mode) | from the instance's chip (5.2); required when the chip has none (0.61) | SPEC 5.2 |
| `dispense_ticks` | one dispense at a port | 1 | placeholder |
| `mix_ticks` | one mix, any k:l | 2 | placeholder |
| `detect_ticks` | detector hold time per droplet | 4 | placeholder |
| `changeover_ticks` | detector wash between two droplets of different composition | 2 | placeholder |

Every placeholder is an open physical decision (15). The first measurements (plan phase 8) are
repeated across a small grid of these values, so no conclusion rests on one guess.

### 14.3 Operation graph (`pipeline/opgraph.py`)
`build_opgraph(dag, instance, assay) -> OpGraph` turns a validated mixing DAG into the
operations the chip runs. Each operation has an id, a kind, a duration, the resource kind it
needs and its predecessor operations.

| Op kind | Made from | Resource | Duration |
| --- | --- | --- | --- |
| `DISPENSE` | each edge out of a RESERVOIR node (one droplet of that volume); ends exactly when its consumer starts | a port of that fluid | `dispense_ticks` |
| `MIX` | each MIX node | a mixer | `mix_ticks` |
| `DETECT` | each OUTPUT node, if `assay.detect` | a detector | `detect_ticks` (+ changeover, 14.4) |
| `DELIVER` | each OUTPUT node, if not `assay.detect` | none | 0 |
| `DISCARD` | each WASTE node | none | 0 |

- Partial takes are not separate operations: a consumer takes its volume when it starts (the
  ~1 s aliquot step is inside `mix_ticks`).
- **Droplets.** A droplet is the output of a DISPENSE, MIX or (for detection) an OUTPUT node.
  It exists from its producer's end until its last consumer starts (DISCARD and DETECT count as
  consumers). While it exists and is not inside a running operation it is **stored**. This is
  the same rule as 12.1, now including droplets waiting for a detector (doc §6). Dispensed
  droplets go straight to their consumer (just in time), so they are never stored. From M11
  (0.47) each droplet also carries its volume and each consumer the volume it takes, for
  footprints and takes on the grid (14.6, 14.9).
- `AssaySpec` (an argument of `build_opgraph`, default `detect=True`): every delivered droplet
  is detected once, then discarded. Further assay steps (incubation, a second mix with a sample) are added
  only when a benchmark needs them (Protein, IVD in M12).
- The graph builder checks the DAG with `validate` first and raises on any failure.

### 14.4 Scheduler (`pipeline/schedule.py`)
`ListScheduler(priority).schedule(graph, platform) -> Schedule`; `Schedule` holds, per
operation, a start tick, an end tick and a resource instance (`("mixer", 2)`, `("port", fluid,
0)`, `("detector", 1)`).

Rules every schedule meets (checked by `validate_schedule`, which raises naming the instance):
1. **Precedence:** an operation starts at or after the end of each predecessor.
2. **Capacity:** a resource instance runs at most one operation at a time.
3. **Storage:** at every tick the stored droplets number at most `storage_capacity`.
4. **Detector changeover:** two consecutive DETECTs on one detector with different
   compositions are separated by at least `changeover_ticks`.
5. **Completeness:** every operation is scheduled once, with its stated duration.

**List scheduling** (the classical method, doc §4). Each step, at the earliest tick where
something can start:
- *Ready* operations: every predecessor scheduled. An op fed by dispenses has a lead of
  `dispense_ticks`: its dispenses run on ports just before it starts, so its decision tick is
  its start minus the lead.
- Ready operations are taken in priority order and started if a resource instance is free and
  starting it keeps rule 3, counting droplets whose users are not all scheduled as stored for
  ever, **and** if the ops left could still run one at a time in plan order within storage
  afterwards (a safety check, as in the banker's algorithm: the DAG validator's replay makes the
  plan order storage-feasible, 7.3). Without it, critical-path order boxed itself in on
  `val_s5-006` (capacity 2). Resource instances are used in time order. Priority `critical_path` (default): the longest duration path from
  the operation to any sink, ties broken by fewer stored droplets after the start, then the
  DAG's `(step, id)`. Priority `plan_order`: the DAG's `(step, id)` alone (as 12.1).
- Binding: the free instance with the lowest index; for a detector, the one that can start
  soonest (changeover included), one needing no changeover first.
- If nothing ready can start now or at any later tick when storage frees, the scheduler raises
  `ScheduleDeadlock` naming the instance, the tick and the stored droplets; never a silent
  stretch.

**Exact check** (`pipeline/schedule_ilp.py`, `exact_makespan`, scipy `milp`): a time-indexed
ILP over the same rules 1-3 and 5 that minimises the makespan, with a tick horizon from the
list schedule; a dispense's port use is written on its consumer's start. It returns the
makespan (None if it found no schedule within its time limit), whether it is proved optimal,
and the solver's lower bound. Seconds on s3-size plans; no answer in 60 s on the largest s4-s5
plans (E-84). Detector changeover is left out of the ILP, so the exact check runs with
`changeover_ticks = 0`. It measures how far list scheduling is from the optimum, as exact
search did for sample prep.

**Schedule metrics** (`schedule_metrics(schedule, graph) -> ScheduleMetrics`, exact integers):
`makespan`; `storage_peak`; `storage_ticks` (stored droplets summed over ticks, doc §6:
occupancy x duration); `detector_wait` (ticks delivered droplets wait for a detector);
`mixer_busy`, `port_busy`, `detector_busy` (summed busy ticks).

The abstract list schedule of 12.1 stays as the tier-1 proxy in `dag_metrics`; the harness
scheduler is separate and does not change any reported sample-prep number.

### 14.5 Interfaces (`pipeline/interfaces.py`)
```python
class Scheduler(Protocol):
    def schedule(self, graph: OpGraph, platform: Platform) -> Schedule: ...
class Router(Protocol):        # M11 (14.8); contract fixed in the doc's section 8
    def route(self, requests: list[RouteRequest], state: ChipState) -> RouteResult: ...
class Placer(Protocol):        # M11 (14.7)
    def place(self, op: Op, sources: list[Cell], state: ChipState) -> Rect | None: ...
class CostOracle(Protocol):    # M12
    def evaluate(self, dag: MixingDAG) -> "TrueCost": ...
```
A `CostOracle` result will later refine the sample-prep objective (tier-2 cost): cache results
by DAG hash, and allow a learned surrogate to predict it.

### 14.6 Chip geometry (`pipeline/geometry.py`)
*0.47, design (D-88).* M10 counts resources; on MEDA the real limit is area: mixers, waiting
droplets and paths share one electrode array, and a mixer can be formed anywhere (doc §2, §6).
M11 replaces the mixer count with the grid.

- **Grid.** `grid: [H, W]` cells, any size: a platform value, never a constant (default
  60 x 60; measurements sweep 30 x 30, 60 x 60, 100 x 100 and report the smallest that runs a
  plan). Literature (L-19): fabricated MEDA chips are 60 x 30 (Li 2017) and 60 x 80 (Liang
  2021); synthesis benchmarks use 15 x 15 to 70 x 70 (Kundu 2025), routing papers 10 x 10 to
  180 x 180, the supervisor's exact router 25 x 25 to 100 x 100 (Nakamura et al. 2026).
  **Unit-cell convention** (as Kundu 2025 and Nakamura 2026): one cell holds one volume unit of
  the DAG, so a droplet of volume v covers about v cells. (Li 2017's physical electrodes are
  finer: a droplet spans 5 x 5 to 15 x 15 of them.) `dead_cells` (default none) are static
  obstacles.
- **Droplet footprint.** A droplet of volume v covers a rectangle from `footprints` (default the
  near-square: 1 -> 1x1, 2 -> 1x2, 3-4 -> 2x2, 5-6 -> 2x3, 7-9 -> 3x3, 10-12 -> 3x4; one entry
  per volume up to M (the test sets reach M = 10), else an error naming the volume).
  The droplet keeps this shape except while the router turns it (0.50, 14.8).
- **Spacing** (doc §8, constraints 5-6). Two droplets keep at least `spacing` empty cells
  between their footprints (default 1), in space and in time: a droplet may not enter a cell
  next to where another droplet was one tick before. Exceptions, and only these: inputs
  merging inside their own module (14.7), and a part leaving its parent after a take (14.9).
  A droplet may not move diagonally from where a dead cell lies next to one of its cells in a
  cardinal direction (0.51, Nakamura et al. 2026, condition 9).
- **Layout** (`layout(instance, platform) -> Chip`, deterministic). `ports_per_fluid` ports per
  fluid of the instance, half spread evenly along the west edge and the rest along the north
  edge;
  `detectors` detection cells spread evenly along the east edge; `waste_ports` (default 2)
  along the south edge. A dispensed droplet appears on the cells next to its port. Explicit
  coordinates in config override the rule. If they do not fit, an error names the instance,
  the edge and the count.
- **Edge band.** No module or its ring is placed within `edge_margin` cells of the border
  (default 4, Mandal 2025's routing lanes; wide enough for the largest footprint), so a ring
  corridor always joins ports, detectors and waste.

### 14.7 Placement (`pipeline/placement.py`)
*0.47, design (D-88).* Module-based mixing (15; doc §5 recommends it for the harness).

- A MIX gets a **module** from the `mixer_library` by its volume k + l: a rectangle and a
  mix time. Default, the MEDA split-and-recombine (SAR) mixers of the published module
  library (Kundu et al. 2025, Table 1; L-19): volume <= 4 -> 3 x 3, 3 units; <= 8 -> 4 x 4, 4
  units; 9-10 -> 4 x 5, 5 units (extrapolated, no source). A volume without a module raises an
  error naming it. Around it a guard ring of `spacing` cells (Mandal et al. 2025: module height
  4 + 2). It is reserved from the tick its first input starts towards it until the mix ends. Inputs merge inside it; the shuttle
  pattern inside is not simulated (`mix_ticks` covers it). No other droplet enters the module
  or its ring while it is reserved.
- **Online placement** is how the HSM synthesis flow works (Li et al. 2017, L-19): an operation
  placed when it becomes ready, or waiting for the next event if it does not fit.
- **Storage in place.** When a mix ends, its product stays where it is (at the module's anchor)
  as a stored droplet with its own footprint and ring; the rest of the module frees
  (`storage_policy: in_place`; a storage region is a later option, doc §6).
- **Classical placer.** Among positions whose module and ring are free for the reservation
  window (no other module, stored droplet or its ring, dead cell, the edge band, or a reserved
  path cell in that window), take the one with the smallest total travel distance
  (Chebyshev, 8 directions) from the op's inputs (its ports, its parents' cells); ties: the
  smallest (row, col). No position free: the op waits (14.9). The M10 `mixers` count still
  caps mixing if set (`null` in grid platforms: area alone limits mixing).

### 14.8 Router (`pipeline/router.py`)
*0.47, design (D-88).* The contract is the doc's section 8, fixed once so a learned router or
the supervisor's Dijkstra router can replace the classical one.

- **Action-driven routing** (`meda.envs.routing.RoutingEnv(requests, state)`, 0.60).
  `reset(split)` takes the IDs of requests to split at release. Each `step(actions)`
  advances one tick for all bodies. Actions are indexed by physical body ID. An omitted
  action holds the current footprint. `Action(dr, dc)` lands a one-cell translation and
  `Action(dr, dc, turn=True)` lands a corner pivot. A landing requires the footprint
  to have been held for the configured move or morph duration, including the landing tick.
  `legal(actions)` tests joint legality without advancing the chip. An illegal step raises
  and preserves the last frame. The environment checks bounds, dead cells, region
  reservations, inter-body spacing within and across ticks, and split timing. It releases
  bodies at the requested tick, merges halves once both reach their goal corners, and
  reports individual arrival ticks. Success ends at the last arrival. `abort()` rolls back
  to the initial chip at the first release tick. The caller decides when to abandon a route.
  The environment consumes the pre-call state and requests only. The benchmark driver
  supplies the reference actions separately with `scripts/replay_routes.py --actions`.
- **Reference replay** (`meda.envs.route_replay.RouteReplay(call, chip, gp)`, 0.59).
  Construction reruns A* and checks the complete recorded result. `reset()` returns the
  earliest release frame. Each `step()` advances one tick with physical body IDs and
  footprints (including split halves) and active regions. The last frame is the latest
  arrival. A failed call gives a single frame of the original state at the earliest release.
  The benchmark stores only the merged path for a split, so replay reconstructs the halves
  from the current A* implementation. `scripts/replay_routes.py` scores replay agreement
  by problem ID, with fold equal to the SHA-256 digest of the UTF-8 ID modulo five.
- **In:** `RouteRequest(droplet, shape, source, goal, release)` per droplet (goal = an anchor
  inside a module, a detection cell or a waste port), and `ChipState`: dead cells, module
  reservations over time, stored droplets, and the **reservation table** of every path
  already planned (cell x tick). Spacing is judged against every other droplet's footprint at
  ticks t - 1, t and t + 1, so two paths planned in either order keep it. Exempt: droplets
  bound for the same op (they merge there), and pieces of one droplet (a stored droplet, its
  remainder, its parts, a droplet leaving a detector) during the first
  `max(shape) + spacing + 1` moves of the later one at its slowest move (ticks: times the
  slowest `move_ticks`, 0.49), judged at the earlier of the two ticks compared.
- **Out:** `RouteResult`: per droplet a path (one anchor per tick from `release` to arrival,
  then held at the goal until its op starts), or a failure naming the first droplet without a
  path; the ticks taken and the cells covered (for residue in M12); per droplet that turns, its
  footprint per tick (`shapes`, 0.50; empty if it keeps its shape).
- **Classical router** (doc §14 step 6): prioritised space-time A* (cooperative A*): the
  requests in the given order, each path found with every earlier one reserved. Moves: the 8
  neighbours or wait; a move takes `move_ticks(shape, direction)` ticks *(0.49, L-21)*, the
  droplet holding its anchor until it lands: `extent` (default) = width for a horizontal move,
  height for a vertical one (time = volume / cells on the leading edge, the Ritsumeikan
  group's model after Li et al. 2017), diagonal = the longer side (`diagonal_rule: max`,
  Nakamura et al. 2026) or width + height (`sum`, Shiro et al. 2022); `uniform` = one tick for
  every shape (M11). The model is assumed, not calibrated (L-21), so it is config and swept.
  **Turns** *(0.50, D-92; 0.51, D-93)*: with `turns: true` (default) a droplet that is not
  square may also turn, h x w -> w x h, pivoting about one of its four corners (the turned
  rectangle shares that corner; Nakamura et al. 2026: for 1 x 2, one half stays and the other
  goes above or below it) in `morph_ticks` = its longer side (2 for 2 x 1). Like a move, it
  holds its old footprint until it lands; the shapes in between are not modelled (as in the
  paper). A droplet must arrive in its own shape, so placement and the executor are
  unchanged. The search runs over (anchor, orientation, tick); the heuristic counts an anchor
  open if either orientation fits there. **Diagonals** *(0.51)*: no diagonal move from where a
  dead cell lies next to a cell of the droplet in a cardinal direction (the paper's condition
  9). Checked against an independent implementation of the paper's graph (E-99). Heuristic: the shortest distance past dead cells and droplets
  parked for good, in moves times the cheapest move (admissible; an unreachable goal fails at
  once). Spacing (14.6) is a mask, never a penalty. Search horizon
  `route_horizon` ticks after `release` (default 4 (H + W) times the droplet's slowest move);
  beyond it the request fails.
  **Splits** *(0.56, D-102)*: with `splits: true` a droplet of even volume v may make its trip
  as two halves of v / 2 (`GridPlatform.half`: the footprint of v / 2), Nakamura et al. 2026's
  2 -> 1 + 1 generalised to equal halves; never into more pieces or unequal ones. The halves
  appear at the release at the top-left and bottom-right corners of the droplet's footprint
  (`piece_anchors`; for 1 x 2 its two cells, for 2 x 2 its two rows); the first move of each
  lands no sooner than `split_ticks` after the release (the paper's split: one unit, each
  piece moving at most one cell). They are routed one after the other with the first reserved
  (both orders are tried, the earlier merge kept) to the same corners of the goal footprint,
  and merge when the later arrives: both halves end then and the droplet, whole, starts there
  (its own body id; the halves get `piece_ids`, negative). A half that arrives first waits
  at its corner until the merge; the split is dropped (that order fails) unless it keeps
  `spacing` from every other body and out of active regions while it waits *(0.57)*. Spacing between the two halves:
  exempt for `split_ticks` after the split if they start side by side (else for a half's
  `split_window`), and again from one tick before the first reaches its goal (`exempt_from`);
  in between they keep `spacing` (the paper: pieces stay at least 2 apart). A half and its
  droplet are always exempt; against everything else a half has its droplet's exemptions
  (same dest, droplet, parent). The router takes the split when the droplet is whole at the
  goal sooner than by the plain path. Splitting mid-way or merging before the goal (which the
  paper's joint search also allows) is not modelled: on the paper's five chips the split route
  takes 9, 9, 10, 11, 17 units against its optimum 8, 7, 9, 10, 15 and 10, 11, 14, 16, 24
  without splitting (tested).
- **All or nothing:** a call either reserves every requested path or none.
- **Measuring stick** *(0.48, D-89)*: `FreeRouter` gives each request a shortest path on the
  empty chip (dead cells only: `free_distances`), ignoring every other droplet, module and the
  spacing rule; it never fails. The executor run with it is what a perfect router could reach
  with the same placement and order; its paths overlap, so it never passes `validate_run` and
  is used only to measure (`grid_time.py free=1`).
- **Saved calls** *(0.55, plan 8.6 step 4)*: `RecordingRouter` (`pipeline/route_bench.py`)
  wraps a router and saves each call as a `RouteCall`: the requests, the state before the call
  pruned to what can matter (bodies still on the chip at the earliest release, their and the
  requests' `parent` ancestors, regions not over by then), and the wrapped router's result and
  time. `RouteCall.state(chip, gp)` rebuilds the state; A* on it gives the run's answer again
  (tested). `scripts/route_bench.py` saves every call of every producer's plan as JSON lines
  (one per run, with instance and platform) and summarises them.

### 14.9 Executor (`pipeline/executor.py`)
*0.47, design (D-88).* The doc's clock loop (§7) as **list scheduling on the grid**: the M10
schedule is computed once and gives the order; the executor gives the real times, with travel,
space and routes. A failed route or a full chip makes an op wait and retry at the next event
(the doc's loop 1, a stretch), so the run never commits to a time it cannot keep.

- **Priority:** the start order of the better M10 list schedule for the same graph and
  durations (the smaller makespan of its two priorities; ties by op id), with as many mixers
  as mixes (area, not a count, limits mixing on the grid). Its makespan is
  `schedule_makespan`, the run without travel. Graph: `grid_opgraph`, the M10 graph with each
  mix lasting its module's time.
- **At each event tick** (an op ends, a droplet arrives, a reservation ends), take the ready
  ops (as in 14.4: predecessors ended, `after_start` met, storage count and plan-order safety
  kept) in priority order and try to commit each:
  - MIX: a free port per dispensed input for `dispense_ticks`, a module (14.7), and router
    paths for all inputs: dispensed droplets from their ports, takes from their stored
    parents. It starts when the last input arrives; the inputs are in the module at that tick
    and merge after it.
  - DETECT: the detector that can start soonest (changeover as 14.4) and a path to it (the
    droplet covers the site's top-left cells, shifted in to stay on the chip; the site and the
    droplet are reserved as one region); held `detect_ticks`; then a path to a waste port.
  - DISCARD, DELIVER: a path to the nearest waste port with a route; the droplet leaves the
    chip on arrival.
  An op that cannot get space or a route stays ready and is retried at the next event.
- **Takes from a stored droplet** (partial takes, 14.3). A take of u units from a stored droplet
  of volume V costs `split_ticks` (default 1): the part starts on the parent's anchor, the parent
  shrinks to the footprint of V - u at the same anchor, and the pair is exempt from spacing for
  the part's first `spacing + 1` moves. The shrunk parent keeps the exemptions it had with
  earlier parts (0.52). The last take moves the whole droplet.
- **End:** the run ends when every op has ended and every droplet has left the chip; that tick
  is the makespan (doc §10, flush included).
- **Deadlock:** if no op can commit, nothing moves and nothing runs, the executor raises
  `ExecutionDeadlock` naming the instance, the tick, the stored droplets and why each ready op
  waits (space, route, storage, port, detector). Never a silent stretch. Measurement scripts
  record it as a failed run.
- **Out:** a `Run`: per op its start, end, module and resource; per droplet its path (one
  anchor per tick); the event log.

### 14.10 Run validator and metrics (`pipeline/run_check.py`)
`validate_run(run, graph, chip, platform)` replays the run tick by tick and raises `RunError`
naming the instance and every broken rule:
1. **Continuity:** a droplet moves to one of its 8 neighbours, no sooner than `move_ticks` for
   its shape and direction after it reached its current anchor, not diagonally from beside a
   dead cell (0.51), and stays on the chip. A turn (0.50, 0.51) lands in the other orientation
   at one of `turn_anchors`, no sooner than `morph_ticks` after the droplet reached its place;
   only a droplet that is not square turns; a droplet starts and ends in its own shape.
   Splits (0.56): a droplet whose halves exist has exactly two, each of half its volume and
   `half` shape; they start together at `piece_anchors` of a footprint, neither moves before
   `split_ticks`, they end at `piece_anchors` of the droplet's goal footprint, and the droplet
   starts there when the later arrives. Halves are not inputs of ops; their moves count in
   `travel_ticks`, `transit_ticks` and `trip_floor`.
2. **Spacing and obstacles:** 14.6's spacing in space and time between droplets, and against
   other modules and their rings, dead cells; only the stated exceptions.
3. **Operations:** each op's inputs are in its module (or on its detector) at its start; its
   duration; precedence and storage count on take times (an op "starts" for 14.4's rules when
   its first input leaves its holder; a dispensed droplet is never stored); storage count <=
   `storage_capacity`; port and detector capacity and changeover (as 14.4).
4. **Volume:** the takes from a droplet sum to its volume; each droplet leaves the chip at a
   waste port after its last use.
5. **Completeness:** every op runs once; every output is detected (or delivered).

`run_metrics(run, graph)` (exact integers): `makespan`; `schedule_makespan` (the M10 makespan,
no travel); `travel_ticks` (droplet moves summed); `transit_ticks` (ticks from release to
arrival, summed over trips) and `trip_floor` (the same trips' shortest lengths on the empty
chip, 0.48; with turns where allowed, 0.50), so `transit_ticks - trip_floor` is the detours and waits inside paths; `storage_ticks` (as 14.4) and
`storage_cell_ticks` (cells of stored droplets with their rings, summed over ticks: the area
version, doc §6); `peak_cells` (cells covered by droplets, rings and modules at once);
`space_wait` and `route_wait` (ticks ready ops waited for a module or a route); `route_calls`,
`route_failures`; `detector_wait`.

**Not in M11** (later, each behind config): contamination and washing (M12), morphing into
other shapes than the turn (0.50), splits other than into two equal halves at the source (0.56, D-102), mixer size by volume, a storage region,
heaters and incubation, electrode wear, split error, mixing during transport (15).

**Time base.** 1 tick = one move of a 1 x 1 droplet by one cell in any of 8 directions (the unit
time of Nakamura et al. 2026). Operation times are in library **units**, and `unit_ticks`
converts them (default 5). Durations in units: dispense 3, mix by module (3-5), detect 4
(placeholder), changeover 2, split 0 (one tick). How many cells a droplet travels during one
mix is the number the results depend on most, and the literature spans it widely (L-19): from
about 3 (a mix of ~2 s, Li 2017, with a unit cell several electrodes wide at ~183 ms per
electrode, Mandal 2025) to H + W - 1 (Kundu 2025's own assumption: 59 cells on 30 x 30). So
every measurement sweeps `unit_ticks` in {1, 5, 20}: a 3 x 3 mix = 3, 15 or 60 cells (Q-149).

**Grid platform defaults** (`configs/platform/meda_grid.yaml`, all placeholders, Q-146, Q-149):
`grid` 60 x 60, the SAR `mixer_library` above, `spacing` 1, `edge_margin` 4, `waste_ports` 2,
`ports_per_fluid` 1, `detectors` 2 (3 x 3 cells each, fixed on the east edge), `mixers` cap
null, `unit_ticks` 5, `split_ticks` 1, `route_horizon` 4 (H + W) x the slowest move, `move_rule` extent,
`diagonal_rule` max (0.49), `turns` true (0.50; corner pivots 0.51).

---

## 15. Open physical decisions (all must stay configurable)

| Decision | Default here | Where it lives | To confirm with |
| --- | --- | --- | --- |
| Maximum mix volume M on the target platform | 8 | `chip.max_mix_volume` | Supervisor |
| Whether partial takes (pseudo-dispense) are physically allowed, and minimum droplet volume | allowed, 1 | `chip.allow_partial_take`, `chip.min_droplet_volume` | Supervisor |
| Storage limit as droplet count vs total volume | droplet count | `chip.storage_capacity` | Supervisor |
| Accuracy (max denominator) and tolerance metric (L∞) | 256, L∞ | `chip.max_denominator`, target tolerance | Assay requirements |
| Cost weights per fluid kind | 10 / 2 / 0.5 | `costs` | Supervisor, assay |
| Dilution first or mixture first | dilution first (curriculum) | `generator` | Supervisor |
| Whether a mix may take inputs from more than two sources | no | `rules` (would change the action set) | Later |
| Split-error model for phase 2 | none | `core/noise.py` | Literature / hardware data |
| Realistic M, fluid count and storage capacity of the target platform (centre of the training ranges of 1.3) | suggested ranges in 1.3 | generator configs | Supervisor |
| Exact targets (ε = 0) or a tolerance ε > 0; `max_denominator` as a chip input or only a search bound | ε = 0; chip config | targets; `chip.max_denominator` | Supervisor, assay |
| Harness durations (dispense, mix, detect hold, detector changeover) and tick length | placeholders 1 / 2 / 4 / 2 ticks, 1 tick = 1 s | `configs/platform` (14.2) | Literature, supervisor |
| Mixers that run at once, detector count | 4, 2 | `configs/platform` (14.2) | Supervisor |
| Mixing in reserved modules, during transport, or hybrid | modules (harness first) | M11 design | Supervisor (doc §15 q1) |
| Chip size, mixer library, spacing, edge band, port/detector/waste positions | 60 x 60 (swept 30-100), SAR library (Kundu 2025), 1, 2, perimeter rule | `configs/platform/meda_grid.yaml` (14.6-14.7) | Supervisor, literature (L-19) |
| Droplet move time against op durations (cells travelled per mix) | 15 cells per 3 x 3 mix (`unit_ticks` 5), swept 3 / 15 / 60 | `unit_ticks` (14.10) | Literature, supervisor (Q-149) |
| Where products wait: in place or a storage region | in place | `storage_policy` (14.7) | M11 results |

---

## 16. Milestones and acceptance criteria

Implement strictly in order. Each milestone ends with all tests passing, `ruff` and `mypy` clean.

**M0 — Scaffold.** Layout of section 4, `pyproject.toml`, pre-commit, Hydra root config, empty
modules with docstrings, CI-style `make test` (or `uv run pytest`).
*Accept:* `uv run pytest` runs (with placeholder tests); `python -m meda.train --help` works.

**M1 — Exact core.** `composition`, `fluids`, `chip`, `problem`, `state`, `actions`, `rules`,
`costs`, `noise` (NoNoise).
*Accept:* all core tests in section 17.1 pass, including the property tests.

**M2 — DAG.** Builder (from `DagDelta`s), validator, JSON I/O, networkx export.
*Accept:* replaying any legal random episode yields a DAG that validates; tampering with any
volume or composition makes the validator fail with the right error.

**M3 — Environment.** `SamplePrepEnv`, `encoding`, wrappers; random agent.
*Accept:* passes `gymnasium.utils.env_checker.check_env`; random agent runs 10,000 episodes on
`tiny_dilution` with no exception; every chosen action is legal; observation shapes fixed;
`profile_env.py` reports steps/second.

**M4 — Generators and benchmarks.** Sampler, recipes, curriculum, benchmark I/O,
`make_benchmark.py`; create `tiny_exact_v1` and `val_stage1_v1`. Includes `naive.py` and
`PlanBuilder` (moved here from M5): the acceptance criterion needs the naive construction.
*Accept:* same seed gives identical instances; every sampled instance is solvable (its witness
replays to success and its DAG validates); training draws can be held off the frozen sets
(`exclude` + `check_no_overlap`); every stage fits the env padding sizes.

**M5 — Solvers.** Exact search, fallback, bitscan; `facda` as a stub marked unverified (naive
landed in M4).
*Accept:* the hand-checked cases of 17.3 give the stated optima, with cases 2 and 3 read as
*mix-count* statements (see 17.3); exact search proves and stores an optimum for all ten
instances of `tiny_exact_v1` (4.7 s in total).

**M6 — Tabular Q-learning.**
*Accept:* reaches the exact optimum on 9 of the 10 `tiny_exact_v1` instances it is trained on,
at 8,000 episodes each.

The exception is `tiny-three-tenths-m8` (3/10 at M = 8), and it is the rung the research ladder
expects to fail: "larger M/precision breaks the table → function approximation". A step there
offers 28 candidates at the start and ~80 later, against ~4 under 1:1 mixing, and the optimal
plan is 4 actions deep, so a random walk finds it with probability of order 1e-6 an episode and
a table has nothing to generalise with. The two priors fail in opposite ways, which is the
clearest statement of the problem: optimistic (`fluid_bound`) finds the optimum but never
settles on it, while pessimistic (`naive`) settles but never finds it — at 60,000 episodes and
180,674 table entries its best plan was still 29.00 against the optimum of 20.50. This motivates
M8 rather than blocking M6, and a test records the gap instead of hiding it behind a bigger
budget.

**M7 — Evaluation harness.** `dag_metrics`, `evaluate`, `compare`, `plots`, CLI.
*Accept:* produces `results.parquet` and `summary.md` for random agent, naive, exact search on
`tiny_exact_v1`; gaps computed correctly.

Met: exact search lands on all ten stored optima (gap 0), naive's gaps equal those computed from
the stored costs (it matches 5 of 10; 3/8 costs 27 against 16), and random succeeds on 2 of 10
within the step limits, its failures carrying no gap (`pytest -m slow`, test_evaluate_cli). Still
to do before M8: nothing; the exact-search timeout bound (10.2) and `val_stage1_v2` (8.4)
followed.

**M8 — PPO with set encoder.** Networks, masked policy, rollout, PPO, training entry point,
checkpointing, logging.
*Accept:* (a) overfits a single fixed tiny instance to its optimum; (b) on curriculum stage 1,
success rate > 95% and mean `gap_to_best_known` < 5% on `val_stage1_v2` (on its three proved
instances that is the gap to optimal; on the other five it is a gap to the best plan known, and
`gap_to_lower_bound` is reported alongside as the most the true gap could be); (c) a run resumes
from a checkpoint with identical subsequent metrics (same seed). Training excludes the hashes of
`tiny_exact_v1` and `val_stage1_v2`.

(d) (added in 0.10, from the goal of section 1) one network, without retraining, reads
instances that differ in fluid count, target count, M and storage capacity, and its candidate
logits and value are unchanged when fluids, droplets or targets are reordered.

Progress. Before 0.11, on observation and network v1: (a) and (c) met. In 0.11, on observation
and network v2 (v1 removed):
- (a) met: `tiny-quarter-m2` and `tiny-sharing-m2` each reach their proved optimum (15 and 26)
  at 10,240 and 20,480 env steps (8 envs, d_model 64, 2 layers; `pytest -m slow`).
- (c) met: 2 updates, save, load into a fresh trainer and fresh envs, then 2 more updates gives
  the same metrics and weights as 4 straight updates, on CPU.
- (d) met: one network reads instances with F = 2, 3, 4, T = 1, 2, 3, M = 2, 4, 8 and storage
  capacity 3 and 10, alone or batched together, at two padding sizes with identical logits;
  logits and value are unchanged when fluids, droplets and targets are reordered.

Remaining, in order:
1. (b) after the stage design (8.3): measured on `val_s1_v2` (stage 1 of `track2_v1`), with
   `val_stage1_v2` kept as the M = 2 sanity check: success > 95% and mean `gap_to_best_known`
   < 5%, read from a regime run's `eval/s1_dilution` rounds. (The promotion rule asks for the
   same success but only a gap plateau, so promotion alone does not show (b).)
2. Done in 0.12: a general mixture cost-to-finish and witness, the split tree (10.3, 10.4).
   Every reachable target now has a truncation penalty and a feasibility witness.

**M9 — Reserved.** MCTS / AlphaZero-style search; literature baselines with reproduction tests;
preference-conditioned training; noise model; pipeline interfaces to scheduler/router.


**M10 — Harness part 1: scheduling (14.2-14.4).** Platform config, operation graph builder,
list scheduler, schedule validator, schedule metrics, exact ILP check.
*Accept:* (a) the doc's worked example (four 2-tick mixes, M1 and M2 feed M3, M4 independent,
2 mixers, no dispense or detect) gives makespan 4 and no stored droplet under `critical_path`,
and makespan 6 with M1's output stored 2 ticks under the order M1, M4 / M2 / M3; (b) every
plan of `val_s1_v2` ... `val_s5_v2` from the sharing pass schedules without error and passes
`validate_schedule`; tampering with a start, a resource or a duration makes it fail with the
right rule; (c) same input, same schedule; (d) on the sharing pass's plans for
`tiny_exact_v1` the ILP's makespan is at most the list schedule's, and equal on the hand case
of (a).

Met 2026-11-12 (E-83, `tests/pipeline/test_schedule.py`; (b) is `pytest -m slow`).

**M11 — Harness part 2: geometry, placement, router, executor (14.6-14.10).** Designed in 0.47
(D-88). Built in this order, each with its tests: layout and footprints; router; placer;
executor; validator and metrics; the measurement script (plan 8.4).
*Accept:* (a) router hand cases: one droplet on an empty grid takes the Chebyshev distance;
around a stored droplet it takes the shortest legal detour (length worked by hand); two
droplets crossing never break spacing; an impossible request fails and reserves nothing;
(b) area is the resource: on a grid with room for one module, two independent mixes run one
after the other (the second reports `space_wait`), on a grid with room for two they overlap;
(c) every plan of the sharing pass on `val_s1_v2` ... `val_s3_v2` runs on the default grid
platform and passes `validate_run`; on `val_s4_v2`, `val_s5_v2` each plan either passes or
raises `ExecutionDeadlock` naming the instance; tampering with a path (a 2-cell jump, an
overlap, an input not at its module) fails with the right rule; (d) same input, same run;
(e) `makespan` and `schedule_makespan` >= the critical path, on every plan of (c); (f) one
`val_s5_v2` plan runs in under 10 s on the Mac (the measurement needs thousands of runs).

Met 2026-11-14 (E-90, `tests/pipeline/test_grid.py`; (c) is `pytest -m slow`).

**M12 — Harness part 3: washing, cost record, assay benchmarks.** Designed after M11.
---

## 17. Tests

### 17.1 Core (unit + property-based with `hypothesis`)
- Composition: canonical form invariants (sum = den, reduced); `mix` exactness; mixing is
  symmetric (`mix(a,k,b,l) == mix(b,l,a,k)`); mixing a composition with itself returns it.
- Volume conservation: for any random legal action sequence, total reagent taken = volume on
  chip + volume output + volume wasted, after every step.
- Composition sum: every droplet composition sums to exactly 1 after every step.
- Legality soundness: every action in `legal_actions` applies without error; a sample of
  illegal actions (wrong volumes, M exceeded, storage exceeded, out-of-tolerance outputs)
  raises `IllegalActionError`.
- Determinism: same instance and action sequence → identical states, costs and DAG.
- Canonical keys: permuting droplet uids does not change `canonical_key()`.
- No float type appears anywhere in `PrepState` or `StepCost` (type check in a test).

### 17.2 Environment
- `check_env` passes; mask equals the legal set; padded rows are masked; selecting a masked
  index raises; episode ends exactly on success, truncation or dead end; truncation penalty
  applied.
- Observation v2: every composition row sums to 1; every pair distance and satisfies flag
  equals the exact value from `meda.core` (as v1's flags are checked against `apply`); operands
  in `cand_index` point at the rows the action names; one instance encodes identically at two
  different padding sizes, apart from the padding.

### 17.3 Hand-checked solver cases (fluids: S = sample at 1.0, B = buffer; one-unit outputs; tolerance 0)

These cases were written as **mix-count** statements. The exact search minimises *weighted cost*,
and with the default weights (sample 10, mix 1, waste 1) the two objectives disagree on cases 2
and 3, where saving a unit of sample is worth more than an extra mix. Each case below gives both.
The optima proved by the exact search are stored in `tiny_exact_v1`.
1. **Target 1/4, M = 2 (1:1 only).** Optimal mix count = 2: (S1 + B1 → 1/2, volume 2), then
   (1 unit of 1/2 + B1 → 1/4, volume 2), output 1 unit. Reagent: S = 1, B = 2. Waste at end: 2
   units (1 of 1/2, 1 of 1/4).
2. **Target 1/4, M = 4.** One mix suffices: S1 + B3 → 1/4 (volume 4); output 1 unit; waste 3 —
   but it costs 31/2, because it draws 3 units of buffer and wastes 3. The 2-mix plan of case 1
   is legal here too and costs 15, so **the cost optimum is 15 with 2 mixes**. Weighting waste
   and buffer at zero makes the single mix optimal instead, which is the "test both weightings"
   check.
3. **Target 3/10, M = 8.** Not reachable in one mix (denominators ≤ 8). Reachable in two:
   S2 + B3 → 2/5 (volume 5); then 3 units of 2/5 + B1 → 3/10 (volume 4) — 2 mixes, cost 29.
   **The cost optimum is 41/2 with 3 mixes**: S1 + B1 → 1/2; 1 unit of 1/2 + B4 → 1/10; the other
   unit of 1/2 + 1 unit of 1/10 → 3/10. It draws 1 unit of sample instead of 2, and sample costs
   10 a unit against 1 for a mix. Charging mixes heavily recovers the 2-mix plan. Under
   `dmfb_m2` with tolerance 0 it is infeasible (3/10 is not a dyadic fraction); proving that by
   search needs a tightly bounded instance, since infeasibility means exhausting the space.
4. **Sharing: targets 3/4 and 1/4, one droplet each, M = 2.** Optimal = 3 mixes: S1 + B1 → 1/2
   (volume 2); 1 unit of 1/2 + S1 → 3/4; 1 unit of 1/2 + B1 → 1/4. Without sharing the naive
   baseline uses 4 mixes. The exact search must find 3.

### 17.4 Slow tests
Long acceptance runs (e.g. M3's 10,000 random episodes) carry `@pytest.mark.slow` and are
skipped by default; run them with `uv run pytest -m slow` when closing a milestone.

### 17.5 Agents and evaluation
- Tabular Q converges on cases 1–4.
- PPO smoke test: 2,000 steps on a tiny instance without NaNs; loss decreases.
- Network v2: logits and value unchanged when fluids, droplets or targets are reordered (with
  `cand_index` remapped); one set of weights accepts instances with different F, T, M and
  storage capacity, and different padding sizes, in one test (M8 acceptance (d)).
- Evaluation: a hand-made results table gives the expected gaps.
- Stages and regimes (0.18): the design's stages add one axis value each and never hold the
  held-out cell; the mixture source draws only weighted cells, deterministically, never a
  frozen problem; gradients are evenly spaced on one reachable denominator; the frozen design
  sets rebuild identically and are disjoint; each regime's shares and promotion rule (plateau,
  success threshold, forced promotion) and its state round trip; a regime training run
  promotes, sends the new shares to the workers and resumes its regime (slow).

---

## 18. Coding conventions

- Type hints everywhere; `mypy --strict` on `meda.core`.
- Frozen dataclasses (`slots=True`) for domain objects.
- Docstrings state units (volume units, not microlitres) and invariants.
- No silent clipping, truncation or fallback: raise with a message that names the instance and
  the violated limit.
- Public functions in `core`, `envs`, `solvers` get a unit test before or with the implementation.
- Notebooks may import from `src/meda`; `src/meda` never imports from notebooks.
- Any change to a public interface or to the DAG format updates this SPEC in the same commit.
