# End-Sem Project-I Report and Presentation Sourcebook

**Status:** working evidence document, not the final report or slide deck
**Prepared:** 6 December 2026 (Codex). **Revised:** 7 December 2026 (Claude: audit against the
log and data files, D-105 claim, D-106 scope, progress-doc material added).
**Evaluation:** 10 December 2026, 10:00 AM onward
**Required deliverables:** one 15–20 page spiral-bound report and a 10–15 slide, 10-minute presentation
**Project:** sample-preparation design automation for MEDA biochips

This file organizes the project material section by section in the format supplied for the
B.Tech. Project-I end-sem evaluation. It is a sourcebook: verified facts, candidate wording,
evidence locations, figure candidates, caveats and missing details.

**Who does what.** Codex drafts the report and slides from this file. Claude reviews every
draft against `notes/paper_log.md` and the data files and has the final say on content and
numbers. The user edits for voice.

## 0. Scope, claim and evidence policy

### 0.1 Fixed decisions (user, 2026-12-07)

- **Claim (D-105, closes Q-125).** The final method is **Monte Carlo tree search over our own
  storage-aware sharing planner** (method-v3). Reused intermediate droplets explain the savings.
  **Nothing claims reinforcement learning.** RL and learned guidance get a full, detailed section
  on what we tried and why it failed: a negative result, not a contribution to performance.
- **Scope (D-106).** **No routing or execution in the report or slides.** Routing appears only as
  one line in future work. Leave out every grid, scheduling, placement, routing, turning and
  splitting result (E-83–E-99, E-120–E-125) and the execution-time trade-off.
- **Hardware (D-106).** Name only the workstation with the NVIDIA RTX A5000.
- **Framing (D-107).** The planner and the search are one method, not competitors. The
  competition is the published methods; they lead every results section. The comparison with
  the planner is shown as **what the search adds on top of our planner**. The search starts from
  the plain sharing pass's plan, so every problem has a plan within milliseconds and the answer
  is never worse than that starting plan. The reference in the tables is stricter: the cheapest
  of four planner variants run separately (plain pass, plus 3-step lookahead, plus 32 extra
  target orders, plus MRCM trees with lookahead). Where the search ends above that reference, say
  so in one line as "the search adds little on the largest problems"; do not count wins and
  losses between the two in the abstract, headline or slides.

### 0.2 Evidence hierarchy

Use sources in this order when numbers disagree:

1. Current experiment records and generated tables, especially `paper/data/`, `paper/tables/`,
   and the E-entries in `notes/paper_log.md`.
2. `SPEC.md`, the source of truth for the formulation and implementation.
3. Current code and configuration under `src/meda/`, `scripts/`, and `configs/`.
4. The current paper sections under `paper/sections/`.
5. The progress reports for the supervisor (section 0.4), which are snapshots of 27 October and
   18 November; their numbers carry E-IDs and must be checked against the log.
6. Older contextual documents such as `PROJECT_CONTEXT.md`: motivation only; status is stale.

Every important numerical statement in a draft keeps an evidence marker such as `[E-91]` until
it is replaced by a formal citation, table reference or appendix note.

### 0.3 Sources reviewed

- Codex project chats "paper" (14 turns) and "routing" (15 turns), 6 December.
- All 42 Claude Code sessions of this project (September to December), read by Claude on
  6–7 December. Their durable results are in `notes/paper_log.md`, `notes/method_explained.md`,
  `notes/plan.md`, `notes/questions.md`, the paper, scripts, configs and saved outputs.

### 0.4 Progress reports for the supervisor (reuse their explanations)

- **18 November report** (`notes/report_sources/progress_2026-11-18.md`, local copy of the
  claude.ai doc). The clearest existing explanation of the final method and results: headline,
  results across four benchmarks, distance from optimum, time, the novel-intermediate mechanism,
  every loss, the problem and coverage tables, inputs, stages, benchmark distributions, the
  method part by part, the full learning table, fair grading, generalisation and limits.
  **Skip** its "Running the plans on a chip" results and the routing question (D-106).
- **27 October report** (claude.ai doc, RL era, up to E-28). Not copied; its useful part, the
  lessons from the RL phase, is in section 6.8.3 below.
- Tom (the supervisor) learns visually: lead each section and slide with a figure or a
  step-by-step picture and one plain-sentence takeaway; keep tables small, conclusion above them.

## 1. Front page

### 1.1 Recommended project title

**Search-Guided Multi-Target Sample Preparation on MEDA Biochips**

Longer alternative, if storage and demand must be explicit:

**Planning Multi-Target Sample Preparation Under Demand and Storage Constraints on MEDA
Biochips**

The second title matches the current manuscript. The first is shorter and easier to present in
ten minutes. **[user to choose]**

### 1.2 Required front-page fields

- Netaji Subhas University of Technology (NSUT) logo.
- Department and programme: **[confirm exact wording]**.
- Report title.
- "B.Tech. Project-I End-Semester Report".
- Student 1: **[name, roll number]**.
- Student 2: **[name, roll number, if applicable]**.
- Supervisor: **[name, designation, department]**.
- Academic session: **2026–27**.
- Submission date: **10 December 2026** or the actual submission date.

### 1.3 Information still needed

- Final author list and roll numbers.
- Supervisor's exact name and designation.
- Department name and preferred NSUT logo asset.
- Whether a certificate, declaration or acknowledgment page is required in addition to the
  mandated sections.

## 2. Table of contents

Recommended structure and page allocation for a 15–20 page report:

| Section | Suggested pages |
|---|---:|
| Front page | 1 |
| Table of contents | 1 |
| Abstract | 0.5 |
| 1. Introduction | 2 |
| 2. Literature survey and problem statement | 3 |
| 3. Objectives and methodology | 4–5 |
| 4. Simulation platform and requirements | 1 |
| 5. Results and discussion | 4–5 |
| 6. Conclusion and future work | 1 |
| References | 1–2 |

Suggested subsections:

1. Introduction
   1. Motivation
   2. Project objective
   3. Contributions and scope
2. Literature Survey
   1. DMFB and MEDA sample preparation
   2. Multi-target preparation, reuse, demand and storage
   3. Search and learning for design automation
   4. Problem statement and research gap
3. Objectives and Methodology
   1. Exact problem formulation
   2. State, actions, constraints and cost
   3. Recipe constructions
   4. Sharing-aware planner
   5. Tree search with planner completions
   6. Learning-based approaches we investigated (RL, imitation, expert iteration)
4. Simulation Platform and Requirements
5. Results and Discussion
   1. Correctness and benchmark design
   2. Main search results
   3. Published-method comparisons
   4. Distance from proved optima and time
   5. Reusable-intermediate mechanism
   6. Ablation and sensitivity results
   7. Why learning failed (the negative result)
   8. Limitations
6. Conclusion and Future Work

## 3. Abstract — content notes

### 3.1 Abstract nucleus

The abstract should answer five questions in about 180–250 words:

1. **Problem:** prepare several target mixtures on a MEDA biochip, each with a required
   composition, droplet volume and delivery count, while limiting stored droplets.
2. **Gap:** reviewed methods handle subsets (single targets, multi-target sharing, repeated
   demand, or storage), but no reviewed MEDA method jointly handles multiple multireagent
   targets, repeated demand, variable-ratio mixing and a per-operation storage bound.
3. **Method:** exact rational state/action engine; storage-aware sharing planner with
   split-tree, backward-chain and MRCM recipes; Monte Carlo tree search over legal chip
   operations, with a planner completion at every new leaf.
4. **Main result:** against 16 published methods, each on its own goal, the method is cheaper
   than 12 and level with 3, and it returns a valid plan for all 4,075 test problems across four
   benchmarks, including the multi-target, multi-demand, storage-limited cases no published
   method accepts. On top of our own planner, the search lowers the mean fluid cost in every
   test set (0.868–0.975 of the strongest planner variant's cost at 900 CPU seconds).
5. **Interpretation:** savings come largely from intermediates that no target's own recipe
   produces; learning-based planning (PPO, imitation, expert iteration) was investigated in
   depth and did not improve on the uniform-prior search.

### 3.2 Safe headline numbers

- 605 frozen test instances across six sets; 1,815 problem–objective pairs under fluid-,
  steps- and waste-prioritized costs. `[E-91]`
- Published-method table: lower cost against 12, mixed against 3, 1 subset too small under the
  prespecified decision rule. `[E-91]`
- What the search adds on top of our planner: mean fluid cost 0.868–0.975 of the strongest
  planner variant across the six sets at 900 s; every 95% interval lies below 1.
  `[E-91, stages.tex]`
- Fifteen instances jointly combining multiple multireagent targets, repeated demand and
  limited storage: all planned at 900 s; there the search is on par with the strongest planner
  variant (mean 0.993, interval [0.939, 1.060]). `[E-124]`
- A valid plan for every one of 4,075 test problems across four benchmarks (605 + 132 + 2,847
  + 491), 0 without a plan at 900 s. `[E-85, E-86, E-91, E-96]`
- Reusable-intermediate intervention: one search-selected mix explained at least half of the
  gain on 46 of 59 selected wins. `[E-80]`

### 3.3 Wording to avoid

- Do not call the final method an RL method or say it "learns". It is a uniform-prior tree
  search with planner completions. (D-105)
- Do not claim global optimality on full-size instances.
- Do not frame the planner and the search as rivals or lead with win/loss counts between them
  (D-107). Do not say the search clearly improves on the planner on the 15 fully combined
  cases; it is on par there.
- Do not claim the method reproduces the published e-MRCM table for four- and five-fluid
  cases; it does not.
- Do not mention grid execution, routing or makespan results (D-106).

## 4. Introduction

### 4.1 Motivation

Core narrative:

- Microfluidic biochips automate laboratory operations using small fluid droplets.
- MEDA biochips provide a dense active electrode array and support variable-volume droplets,
  unequal-ratio `k:l` mixing, partial withdrawal and flexible movement.
- A real assay can require several mixtures and several copies of some mixtures. Preparing each
  target independently wastes scarce sample and ignores useful leftovers.
- Reusing an intermediate can reduce fresh sample and reagent withdrawals, but keeping it uses
  limited on-chip storage.
- The decision has a long horizon: an apparently unnecessary early mixture may pay off only
  several operations later. A one-target or one-step greedy recipe can miss that.

Concrete opening example, suitable for both report and presentation:

- Development instance `val_emrcm-0007` asks for one droplet of four units of a mixture with
  ratio `29:414:69` over 512 (sample : reagent : buffer); mixer size M = 8.
- Search makes four units of a `1:2:1` intermediate and draws from it in three later mixes.
- Both plans use eight mixes. The cost falls from 734 to 147: the search draws 7 fewer sample
  units (8 → 1), 14 fewer reagent units (22 → 8), 3 fewer buffer units (6 → 3) and wastes 24
  fewer units (32 → 8). With weights 64/8/1: 448 + 112 + 3 + 24 = 587 saved.
- All four planner variants give 734 on this instance (re-run on current code, 2026-12-07).
- Figure: `paper/figs/paired-plans.pdf` (`paper/scripts/paired_plans.py` replays and validates
  both plans).
- This is a selected development example, not an average result. `[E-78]`

### 4.2 Project evolution

The report can honestly show how the method evolved:

1. Built an exact, deterministic environment and an exact solver for small cases.
2. Added classical constructions and a sharing-aware planner.
3. Trained PPO from scratch (failed), then imitation warm start plus PPO: success on single
   dilutions, degradation on mixtures.
4. Tried decision-time search with a learned prior and value, then expert iteration (four
   rounds) and an AlphaZero-style loop: the learned parts never beat a uniform prior with
   planner completions.
5. Froze the final method: tree search with planner completions and no learned part (D-79,
   D-83), and evaluated it on frozen test sets and published protocols.

This evolution is a strength: the final algorithm follows the evidence, not the original
assumption that learning must be the answer.

### 4.3 Project objectives

1. Formulate multi-target MEDA sample preparation with exact compositions, variable mixing
   ratios, partial withdrawals, repeated demand and storage limits.
2. Build a deterministic simulator, a common mixing-DAG output format and validators that
   enforce legality and volume conservation.
3. Develop classical sample-preparation baselines and exact search for small problems.
4. Investigate learning-based planning (imitation, PPO, learned priors and value functions,
   expert iteration) and establish why it does or does not help.
5. Develop a search-plus-planner method for long-horizon reuse of intermediate droplets.
6. Evaluate it against standalone planners, proved optima where available, and published
   methods on frozen benchmarks.

### 4.4 Contributions to state carefully

- Exact reusable environment supporting a broad MEDA problem class.
- Storage-aware sharing planner using complementary recipe families.
- Anytime tree search that values an exploratory mix through a complete downstream plan.
- Evidence that novel reused intermediates explain many search gains.
- Benchmark, literature reconstruction (16 published methods) and ablation framework.
- A documented negative result: the tested learned policies, priors and values did not improve
  the search under matched compute, and the reason (value error about 9× the decision gap).

## 5. Literature survey

### 5.1 Background distinction: DMFB vs MEDA

| Feature | Conventional DMFB | MEDA |
|---|---|---|
| Droplet volume | Usually fixed | Variable integer volume |
| Mix model | Usually 1:1 mix–split | `k:l`, with `k+l <= M` |
| Reachable ratios | Typically dyadic | Ratios reachable with mixer size `M` |
| Partial withdrawal | Limited or not central | Supported in this formulation |

A method built for binary mix–split operations may be legal on MEDA but cannot use its larger
action space.

### 5.2 Literature categories

#### A. Equal-volume / DMFB sample preparation

- NFSP (Dinh et al. 2014): network-flow optimal sample preparation for DMFBs.
- MTMD (Shalu et al. 2018): demand-driven single- and multi-target mixture preparation.
- DDMT (Poddar et al. 2021): demand-driven multi-target preparation on resource-constrained DMFBs.
- SIMOP (Bera et al. 2021): simulation-guided choice among mix–split sequences.
- MTDA (Kamal et al. 2020): multi-target dilution on flow-based biochips with a rotary mixer
  (used for the cross-platform comparison in 8.3).

Use these to motivate repeated demand, explicit storage and exact optimization under a
restricted 1:1 mixer model.

#### B. MEDA dilution and general preparation

- WSPM (Li et al. 2017): droplet-size-aware, error-correcting MEDA preparation.
- DFM / FacDA / TVODA (Kundu et al. 2022): integer-factorization mixing models and dilution.
- Generic (Poddar et al. 2022): configurable synthesis for several lab-on-chip platforms.
- DFMM (Kundu and Roy 2022): single-target mixture preparation with minimum waste.
- Dong et al. 2024 splitting trees; robust split-less aliquot method (Poddar et al. 2020).

#### C. Multi-reactant and multi-target MEDA preparation

- MRCM (Liang et al. 2019): multiple-reactant cost minimization for one target.
- e-MRCM (Liang et al. 2020): multi-target extension with shared operations.
- MTWM (Kundu and Roy 2023): multi-target waste minimization.
- Fukui and Yamashita 2024: reusing intermediate droplets.

These are closest to the main method. The project uses an MRCM-style recipe inside its planner
and generalizes sharing through a state-based outer search.

#### D. Search and learning

- PUCT/MCTS (Silver et al. 2017) supplies the search rule and anytime structure.
- Imitation learning, PPO and expert iteration were evaluated as policy-learning approaches.

Learning is an investigated methodology and a negative result, not the source of the final
method's performance.

### 5.3 Coverage table (reuse from the 18 November report)

The report's "What each published method covers" table (chip mixing, fluids, targets, demand,
storage limit per method, plus ours) is the clearest one-figure statement of the gap. Source:
`notes/report_sources/progress_2026-11-18.md`, section "The problem: MTMD on MEDA";
underlying audit `notes/lit_bench/coverage_audit.md` (21 distinct papers, about 25 methods).

- Sixteen published comparators appear in the final benchmark table; each is replayed through
  the common engine and, where possible, checked against its paper's worked example.
- Details: `notes/lit_bench/coverage_audit.md`, `selection.md`, `results.md`, `paper/refs.bib`.

### 5.4 Problem statement

> Given pure-fluid reservoirs, a MEDA mixing limit `M`, a storage capacity `S`, and a set of
> targets each defined by a composition vector, tolerance, droplet volume and demand, construct
> a legal sequence of mix, delivery and discard operations that meets every demand while
> minimizing weighted fluid withdrawal, mixing and waste cost.

Research gap:

> Among the reviewed MEDA synthesis methods, none jointly enforces a per-operation droplet
> storage bound and a specified volume and delivery count for each of several multireagent
> target mixtures. Existing recipes also cannot create an intermediate that is not useful for
> any one target but lowers the cost of several later operations.

## 6. Objectives and methodology

### 6.1 Exact problem formulation

A droplet is `(x, v)`: `x` a rational composition vector summing to one, `v` an integer volume.
Target `j` specifies composition `t_j`, tolerance `epsilon_j`, droplet volume `v_j` and demand
`d_j`. A delivery is valid when `||x - t_j||_infinity <= epsilon_j` and enough volume is
available.

A legal `k:l` mix of `(x_a, v_a)` and `(x_b, v_b)` creates
`x' = (k x_a + l x_b) / (k + l)`, with `k, l >= 1` and `k + l <= M`.

All compositions in `meda.core` are exact integer numerators over a denominator; floats appear
only in network observations and statistics.

### 6.2 State and legal actions

The state holds the droplets on the chip, the outstanding demand per target, the step count and
the problem/chip constraints.

1. `Mix(a, k, b, l)`: take `k` and `l` units from two sources, create one new droplet.
2. `Output(droplet, target)`: deliver the required volume within tolerance.
3. `Discard(droplet)`: remove a stored droplet to free capacity.

Rules: volume is conserved; partial takes leave the remainder; every state respects storage
capacity; illegal actions are masked, never penalized; transitions are deterministic and pure;
every solution is converted to a `MixingDAG`, replayed and validated.

### 6.3 Cost function

`J = 64(sample units) + 8(reagent units) + 1(buffer units) + mixes + waste units`.

The fluid weights follow the geometric resource-priority scheme of e-MRCM; mix and waste
weights are 1 (our choice). Steps- and waste-prioritized profiles are used for methods built
for those goals. One saved sample unit is worth 64 cost units, so a method may add a mix to
avoid a sample withdrawal. Weight sensitivity was not run (J8).

### 6.4 Layer 1 — exact engine

Enumerates legal actions in canonical order, applies one action exactly, computes the immediate
cost, keeps state immutable and hashable, and validates action sequences and mixing DAGs. The
same engine serves the exact solver, classical methods, learned agents, the search and every
published baseline, so all methods are compared under identical rules.

### 6.5 Layer 2 — recipe constructions

The planner prices up to five recipe types for a requested delivery group:

1. **Direct delivery** from a matching stored droplet.
2. **One-mix correction** of a stored droplet with a fluid or another droplet.
3. **Split tree** from denominator factorization: the feasibility safety net.
4. **Backward chain** worked back from the target, up to depth 3.
5. **MRCM tree**: MRCM's branching reactant-cost trees, with stored compositions offered free.

Worked example (`notes/method_explained.md`, `paper/figs/recipes.pdf`): 2 units of
`(3,5,8)/16` with `M = 8` cost 242 by split tree, 160 by backward chain, 91 by MRCM tree.
Feasibility, speed and fluid cost do not favour the same construction.

### 6.6 Layer 3 — sharing-aware planner

The planner processes outstanding targets in up to four deterministic orders; serves one
delivery or the largest group one droplet of volume at most `M` can serve; prices the applicable
recipes from the current state; keeps leftovers in a shared pool and reuses them across later
targets; evicts the idle droplet furthest from every open target only when storage is full; and
returns the cheapest valid complete plan over its orders.

The sharing pass was at the proved optimum on 51 of 65 small proved cases, against 34 for the
older target-by-target construction. `[E-17]`

### 6.7 Layer 4 — tree search with planner completions

Each node is a reachable chip state; each edge one legal mix, output or discard. On first visit
of a child, the planner completes all remaining deliveries; the prefix plus completion is a
candidate plan.

- PUCT, uniform prior over legal actions, `c = 1.5`.
- 256 simulations, then commit the most-visited move.
- Leaf value from the planner-completion cost, normalised by the root's completion cost.
- 900 CPU seconds per benchmark instance.
- Adaptive finisher: greedy MRCM finishing by default; switches to the tiered finisher when MRCM
  completions average over 20 s (D-75).
- Anytime answer: the cheapest valid plan seen anywhere in the tree, starting from the plain
  sharing pass's plan, so a valid answer exists from the first second.

The "How one search step works" diagram in the 18 November report is a good template for the
method figure.

### 6.8 Learning-based approaches we investigated (full section, D-105)

The report presents this as its own section: what was tried, the pass mark fixed before each
run, the result, and why it failed. The best ready-made source is the learning table in
`notes/report_sources/progress_2026-11-18.md` ("2. Learning: everything we tried, and why it
failed"), 18 rows with E-IDs.

#### 6.8.1 The setup

- Network: a set/transformer encoder with no parameter tied to the number of fluids, targets,
  droplets or candidates (882,787 parameters, d = 128, 3 layers, 4 heads; obs/net v2; E-13); it scores candidate moves that the
  environment lists with their exact outcomes.
- Five training stages, one constraint added at a time, plus a held-out cell.

#### 6.8.2 The sequence and the numbers

1. **PPO from scratch, staged curriculum** (E-9, E-10): two pilots, 12 runs of 10M steps; the
   agent learned to give up; plateau s1 40%, s2 0%.
2. **Diagnosis: exploration, not reward** (E-11, E-14): random play solved 2 of 1,200
   dilutions and 0 of 1,200 mixtures (200–800 legal moves per step, 6–12 correct moves in a row).
3. **Imitation of the planner** (E-15, E-16, E-20, E-21): fails without exact "hint" features,
   passes with them; an ablation showed the hints, not the teacher, cause the jump.
4. **Warm start, then PPO** (E-22): single dilutions 100% (40/40, cheaper than the teacher on
   7); single mixtures peaked at 97.5%, fell to 72.5% after the imitation term ended, finished
   at 85% (34/40).
5. **Network as a search prior** (E-33, E-36): on 99 hard validation problems, learned-prior
   search with planner completions beat the best planner on 85, uniform-prior search on 83 with
   a lower mean ratio (0.832 vs 0.842). The network alone solved 51 and beat the planner on 9.
6. **Expert iteration, 4 rounds, and an AlphaZero-style loop** (E-34, E-35, E-40, E-43, E-45):
   rounds 1, 3 and 4 failed their pass marks; round 2 passed but s2 success fell to 45%; the
   self-play loop did not climb over 8 turns.
7. **Why the value head cannot replace the planner** (E-46): on held-out s4–s5 sibling groups
   the median gap between the best and runner-up move was 16 cost units; the head's median
   error was 142. The head picked the best move 43% of the time (chance 35%); the planner
   completion 77%.
8. **More data** (E-49): 3,000 → 100,000 planner-labelled positions cut the error only from
   194 to 139 (about N^-0.10), against a decision gap of 7.
9. **Other heads** (E-48, E-50): a gain head (AUC 0.66) and a ranking-loss head (0.52, bar
   0.55) both missed their bars.
10. **Prior check on the final method** (E-82): the network ranked only 48 of 147
    search-chosen moves in its top tenth (flat prior: 10%).
11. **Decision** (D-79): the search drops the network. Matched-time comparisons found no
    consistent benefit (E-39, E-54).

#### 6.8.3 Lessons from the RL phase (from the 27 October report)

1. A cheap failure teaches the agent to give up: a failure penalty of only 1.09–1.33× the best
   plan made quitting attractive (F-11).
2. Exploration, not reward, was the wall (E-11).
3. The network cannot see number theory from decimal ratios: hitting 33/40 needs 1/8 first
   because 40 = 8 × 5; exact environment-computed features fixed it, 3.3× more data did not
   (E-15, E-16).
4. Teachers are not experts everywhere: imitation must fade so RL can leave the teacher (E-19,
   E-22).
5. Hoarding droplets was a symptom, not the cause (E-24, E-25, E-27, E-30).
6. Only an independent reference (optimum, bound, validator, replay) catches silent RL failures.

#### 6.8.4 The one-sentence reason

The choice between sibling moves turns on 1–2% of the plan cost, the learned value is off by
about 15%, and the planner computes the exact completion cost for free; a network trained to
predict that cost cannot rank moves better than the planner it imitates.

This does not show RL can never help; it shows the tested representations and training targets
could not resolve the fine cost differences this exact-arithmetic search needs.

## 7. Simulation platform and requirements

### 7.1 Software

- Python 3.11 or newer; environment manager `uv`.
- Libraries: NumPy, Gymnasium, PyTorch (learning experiments only), Hydra/OmegaConf, SciPy,
  pandas, PyArrow, Matplotlib, NetworkX, TensorBoard, Rich, tqdm.
- Testing/quality: pytest, Hypothesis, Ruff, mypy, pre-commit.
- Configuration: Hydra YAML groups under `configs/`.

### 7.2 Hardware (D-106: name only this)

- Workstation with an NVIDIA RTX A5000 (24 GB). Used for network training; the final search is
  CPU-bound (leaf evaluation runs combinatorial planners), and all budgets are CPU seconds per
  problem, independent of machine load (D-78).

### 7.3 Benchmark ranges (checked against the test files)

- Fluids: 2–6 (dilution sets: 2).
- Targets: 1–10. Demand: 1–4 per target. Droplet volume: 1 to `M`.
- Mixer size `M`: 3–10.
- Storage: 2–16 in limited sets (s5, held-out); 32 stands in for unlimited.
- Target denominators up to 256 (512 on e-MRCM's protocol); intermediates capped at 1,024.
- About half the targets exact, the rest within 1/200 or 1/1000.
- Main test sets: `test_s1_v1` … `test_s5_v1`, `test_heldout_v1`. Literature/protocol sets:
  `litbench_paper_v1`, `test_emrcm_v1`, `dmfb_sweep_v1`, `test_mtda_v2`.
- Stage definitions and per-set distributions: tables "The stages" and "The benchmarks" in
  `notes/report_sources/progress_2026-11-18.md`.

### 7.4 Reproducibility and checks

```text
uv run pytest -q
uv run ruff check
uv run mypy src/meda/core
```

Safeguards: frozen, versioned benchmark files; deterministic seeds; exact rational arithmetic;
one validator for all outputs; generated figures and tables; append-only experiment log with
decision/evidence IDs; separate development, test, held-out and literature-protocol sets; pass
marks fixed before every run (D-69 to D-71); no tuning on test sets (D-24, D-68).

## 8. Results and discussion

### 8.1 Correctness and small exact cases

- Exact search validates the core rules on hand-checked cases. `[E-1]`
- On 399 small problems, exact search proved 65 optima in 60 s each; proof coverage drops
  sharply with delivery count. `[E-5]`
- So full-size results are paired comparisons with strong feasible references, not optimality
  claims.

### 8.2 What the search adds on top of our planner

Present this after the published comparisons (8.4), as the ablation that shows the search's
contribution (D-107). The search starts from the plain sharing pass's plan, so it never ends
above that. The reference below is the cheapest of the four planner variants run separately.
Fluid-prioritized results at 900 CPU seconds:

| Set | Instances | Lower / equal / higher than the reference | Mean cost ratio to the reference |
|---|---:|---:|---:|
| Single dilution | 100 | 57 / 43 / 0 | 0.868 |
| Single mixture | 100 | 53 / 47 / 0 | 0.880 |
| Repeated demand | 100 | 70 / 30 / 0 | 0.926 |
| Multiple targets | 100 | 68 / 14 / 18 | 0.954 |
| Limited storage | 105 | 58 / 38 / 9 | 0.921 |
| Held-out (multi-target dilutions, demand, limited storage) | 100 | 59 / 15 / 26 | 0.975 |

Source: `paper/tables/stages.tex` (with 60 s columns and intervals), from `[E-91]`.

- Search lowered the mean cost in every set; every interval lies below 1.
- The held-out set is two-fluid dilutions only, despite its "combination" name.
- On held-out, 60 → 900 s moved the count from 31/16/53 to 59/15/26; s4 from 35/19/44 to
  68/14/18: compute budget matters on large problems.
- All 605 instances had a plan by 900 s (2 on s4 and 2 on s5 had none at 60 s).

### 8.3 The fully combined constraint subset (on top of the planner)

The last 15 limited-storage cases (cell "mixture-many-multi-limited") jointly require multiple
multireagent targets, repeated demand and limited storage.

- 60 s: 14 plans, 4/1/9, mean ratio 1.158 [1.018, 1.333].
- 900 s: all 15 plans, 7/2/6, mean ratio 0.993 [0.939, 1.060].

Correct conclusion: the method plans every case under the full constraint set; on these
largest cases the search adds little on top of the strongest planner variant (on par). No
published method accepts these problems. Per-instance costs: `paper/data/joint-mixtures.csv`.

### 8.4 Published-method comparisons

At 900 s, on each method's designated objective and applicable instances (B1):

- Lower cost against 12: DFM, FacDA, Generic, DFMM, MRCM, e-MRCM, robust aliquot, MTMD, DDMT,
  TVODA, WSPM, Fukui.
- Mixed: NFSP, MTWM, SIMOP. Too few applicable pairs: Dong.
- Full table with pairs and intervals: `paper/tables/specialists.tex`.

Across all four benchmarks (table "1. Every published method, on its own goal and its own
ground" in the 18 November report):

- Papers' own worked problems (B2a, 132): beats 11, level with NFSP and Dong. `[E-85]`
- e-MRCM's protocol (B2b, 2,847): beats FacDA (0.637), MRCM (0.835), e-MRCM (0.802), zero
  losses to any of them; does not reproduce e-MRCM's printed aggregates for 4–5 fluids. `[E-96]`
- 1:1 DMFB dilutions (B3, 491): a correctness check, not a contest; passes; FacDA, SIMOP and
  NFSP are 1–5% cheaper on some deep dilutions. `[E-86]`
- MTDA's protocol (564): 553 wins, 11 ties, 0 losses under the MEDA cost; MTDA's rotary mixer
  counts a different physical operation, so this is cross-platform, not universal dominance.
  `[E-108]`

Qualifications: applicability differs by method, so denominators differ across rows.

### 8.5 Distance from proved optima and time

- Above the proved optimum (fluid): s1 6.0% (37 proved), s2 2.5% (10), s3 0.4% (14), s5 6.6%
  (14); papers' problems 1.6%; e-MRCM protocol 12.7% (65); 1:1 dilutions 7.3% (180). `[E-91,
  18 November report]`
- Time is CPU time per problem; 900 s is a cap. On the 1,042 pairs where search beat every baseline, median time to
  the final winning plan: about 2 s (s1), 13 s (s2), 30 s (s3), 70 s (s5), 5–6 min (s4, held-out); published heuristics answer
  in about a second; on the same 1,042 winning pairs our four planner variants together take a
  median of 4.6 s. `[E-101]`
- Published-method verdicts already hold at 20–60 s. `[E-76]`
- Time table to reuse: "3. Time" in the 18 November report.

### 8.6 Where the search's gain comes from

1. **Correlation `[E-78]`:** search beat its reference on 211 of 322 development problems; 192
   of those wins (91%) contained a novel reused intermediate, against 2 of 98 ties. Mean gain
   19.7% with such an intermediate, 4.8% without.
2. **Intervention `[E-80]`:** on 46 of 59 selected wins, completing just after one novel mix
   instead of just before it explained at least half the gain.
3. **Recipe coverage `[E-80]`:** 247 of 253 novel intermediates (98%) are made by no target's
   own recipe.
4. **Against published plans `[E-100]`:** 80% of 4,352 novel intermediates appear in no
   published plan, and 89% of 1,012 wins keep at least one; both short of the prespecified 90%
   bar. Report honestly.

### 8.7 Recipe ablations

On the 110-instance development subset (`paper/tables/removals.tex`, `[E-114]`):

| Removed component | Mean cost ratio to default | Main consequence |
|---|---:|---|
| Backward chain (chain depth 1) | 1.061 | Higher cost |
| MRCM tree | 1.134 | Largest cost penalty |
| Split tree | 1.000 on 33 pairs | No plan on 77 instances |

The split tree is a feasibility mechanism; conditioning only on the 33 that still solve would
hide its contribution.

### 8.8 Search and hyperparameter ablations

- 256 simulations per move had the lowest mean over 32–2,048 (non-monotone curve); at 256 the
  search committed a median of six moves. `[E-110]`
- `C_PUCT = 1.5` had the lowest mean over 0.5–8; neighbours are 1–2.4% dearer, inside the noise
  band. `[E-117]`
- Chain depth 4 was 1.7% cheaper at equal 900 s on jointly solved cases, but depth 5 had no plan
  on 12 of 110 and overshot the budget badly. Depth 3 is the deepest that always plans within
  the first second; kept as a time trade (user, 2026-11-21). `[E-115]`
- Greedy beam width 1 cost 3.9% more than tree search at 900 s; width 16 narrowed the gap to
  1.5%, interval containing parity. `[E-124, paper/tables/beam.tex]`
- Four target orders: more orders inside the timed search left fewer leaves and slightly dearer
  plans. `[E-109, E-111]`
- A larger MRCM budget helped the standalone planner but not the search at equal time.
  `[E-118, E-119]`
- Finisher-switch settings lie in a flat region. `[E-116]`
- Identical runs agree; random tie-breaking is 3% dearer. `[E-106]`
- One-page table of every decision and its evidence: `notes/justification_onepage.md`.

Figure: `paper/figs/sweeps.pdf`.

### 8.9 Why learning failed

Results of section 6.8, presented as a result: the learning table (18 November report), the
E-46 numbers (gap 16 vs error 142; picks best 43% vs planner 77%), the E-49 scaling curve, and
the E-36 comparison (85 vs 83 of 99). Candidate figure: the E-22 success curve per update, from
the table in `notes/paper_log.md` E-22.

### 8.10 Limitations

- Full-size plans are not certified globally optimal.
- Search can use 900 CPU s; the standalone planner takes seconds.
- On the largest problems (the 15 fully combined cases, some s4–s5) the search commits few moves
  and adds little on top of the planner; the stronger planner variants run separately can end
  cheaper there (E-81, E-124).
- `test_s5-096` (6 fluids, 9 targets, 27 droplets, storage 7, no published method accepts it)
  shows the scale of the problem class. Use it for scale only: one of the separately run planner
  variants is cheaper than the search on it (3,909 vs 5,351; building each target alone costs
  8,590). Do not present it as a search improvement.
- Some published methods have narrow applicability; reconstructed random protocols are not the
  authors' own draws.
- The e-MRCM four-/five-fluid aggregate gap remains open.
- Cost weights are relative and may not match a given laboratory's economics; weight
  sensitivity was not run.
- Physical execution of the plans on the chip is outside this report (future work).

## 9. Conclusion

### 9.1 Core conclusion

The project built a complete and validated sample-preparation design stack for MEDA biochips.
It represents compositions exactly, enforces volume and storage constraints, produces validated
mixing DAGs, and compares diverse methods under one engine. The final method combines an
anytime tree search with a sharing-aware completion planner. Search can create an intermediate
before any target-specific recipe asks for it and judge that choice through all later
deliveries. It is cheaper than 12 of 16 published methods on each method's own goal and plans every one
of 4,075 test problems, including cases no published method accepts. On top of our own
planner, the search lowered the mean cost in every test set; on the largest, fully combined
cases it adds little.

The project also produced a detailed negative result: reinforcement learning, imitation and
expert iteration were investigated in depth, and the learned values were too imprecise to rank
nearby decisions; a learned prior did not improve a uniform search under matched compute.

### 9.2 Future work

1. Reduce planning time with cheaper completion estimates that keep exactness where it matters.
2. Make the search deeper on long plans instead of leaving most of the plan to the planner.
3. Improve four- and five-fluid mixture preparation and close the e-MRCM aggregate gap.
4. Run sensitivity to the cost weights.
5. Routing: execute the plans on the chip (scheduling, placement and droplet routing). This is
   the only place routing is mentioned (D-106).

## 10. References — core list for the report

Generate the bibliography from `paper/refs.bib`. Core papers:

1. Dinh, Yamashita, Ho, *A Network-Flow-Based Optimal Sample Preparation Algorithm for Digital
   Microfluidic Biochips*, ASP-DAC 2014. (NFSP)
2. Li et al., *Droplet Size-Aware and Error-Correcting Sample Preparation Using MEDA Digital
   Microfluidic Biochips*, IEEE TBioCAS 2017. (WSPM)
3. Shalu, Kumar, Singla, Roy, Chakrabarty et al., *Demand-Driven Single- and Multitarget Mixture
   Preparation Using Digital Microfluidic Biochips*, ACM TODAES 2018. (MTMD)
4. Liang et al., *Sample Preparation for Multiple-Reactant Bioassays on MEDA Biochips*,
   ASP-DAC 2019. (MRCM)
5. Liang et al., *Multitarget Sample Preparation Using MEDA Biochips*, IEEE TCAD 2020. (e-MRCM)
6. Poddar et al., *Robust Multi-Target Sample Preparation on MEDA Biochips Obviating Waste
   Production*, ACM TODAES 2020. (robust split-less)
7. Kamal et al., *Architectural Design of Flow-Based Microfluidic Biochips for Multi-Target
   Dilution of Biochemical Fluids*, ACM TODAES 2020. (MTDA)
8. Poddar et al., *Demand-Driven Multi-Target Sample Preparation on Resource-Constrained
   Digital Microfluidic Biochips*, ACM TODAES 2021. (DDMT)
9. Bera et al., *SIMOP: A Simulation-Guided Optimization Mechanism for Sample Preparation with
   Digital Microfluidic Biochip*, SN Computer Science 2021. (SIMOP)
10. Kundu, Roy, Bhattacharjee, Saha et al., *Mixing Models as Integer Factorization*, IEEE TCAD
    2022. (DFM, FacDA, TVODA)
11. Poddar, Fink, Haselmayr, Wille, *A Generic Sample Preparation Approach for Different
    Microfluidic Labs-on-Chips*, IEEE TCAD 2022. (Generic)
12. Kundu and Roy, *MEDA Biochip Based Single-Target Fluidic Mixture Preparation with Minimum
    Wastage*, DSD 2022. (DFMM)
13. Kundu and Roy, *Multi-target Fluid Mixing in MEDA Biochips*, ACM TODAES 2023. (MTWM)
14. Dong, Chen, Chen, *Reactant and Waste Minimization ... Using Splitting Trees*, JETTA 2024.
15. Fukui and Yamashita, *An Efficient Cost Reduction Method By Reusing Intermediate Droplets in
    MEDA Biochips*, ISOCC 2024.
16. Silver et al., *Mastering the Game of Go without Human Knowledge*, Nature 2017. (PUCT)

Kumar et al., ICCD 2016 (KMS) is in `refs.bib` for the paper (verified 2026-12-07: pages
273–280, DOI 10.1109/ICCD.2016.7753290); cite it only if the report discusses rotary mixers.
Add PPO and imitation-learning references for section 6.8 (not yet in `refs.bib`).

## 11. Figures and tables already available

| Asset | Use |
|---|---|
| `paper/figs/paired-plans.pdf` | Opening example: planner vs search plan |
| `paper/figs/recipes.pdf` | Split tree vs chain vs MRCM recipe families |
| `paper/figs/sweeps.pdf` | Simulations, exploration and chain-depth sensitivity |
| `paper/tables/stages.tex` | Main six-set result |
| `paper/tables/specialists.tex` | Published-method comparisons |
| `paper/tables/removals.tex` | Recipe ablation |
| `paper/tables/beam.tex` | Search-policy comparison |
| `paper/tables/mtda_time.tex` | Cross-platform cutoff result |
| 18 November report tables | Coverage, inputs, stages, benchmarks, four-benchmark comparison, optimum gap, time, learning attempts |

Figures still to make:

- A MEDA chip diagram: reservoirs, active grid, mixers, detectors, waste.
- A four-layer method diagram: exact engine → recipes → sharing planner → tree search.
- A step-by-step build of the 734 → 147 example, one mix at a time (suits the supervisor).
- A project timeline: PPO → imitation → search with learned prior → expert iteration → frozen
  uniform-prior search, with the key number at each step.
- The E-22 learning curve (s1 and s2 success per update).
- Optional: the "How one search step works" loop from the 18 November report, redrawn.

## 12. Proposed 12-slide presentation map

Content map only.

1. Title, team, supervisor.
2. MEDA biochip and the sample-preparation problem.
3. Why multiple targets, demand, storage and reuse make it hard; the coverage gap.
4. Formal state, actions, cost and the exact-arithmetic simulator.
5. Method overview: engine, recipes, sharing planner, tree search.
6. Three recipe families with the 242/160/91 example.
7. Search-created reusable intermediate: the 734 → 147 worked case.
8. Frozen benchmark and the published-method comparison (the headline).
9. What the search adds on top of our planner (six-set result; adds little on the largest cases).
10. Ablations: what each part and setting contributes.
11. What we tried with RL and why it failed (timeline + the 16 vs 142 number).
12. Conclusions, limitations, future work (one line on routing).

Pacing: about 40–45 s per technical slide, 60–90 s for the conclusion.

## 13. Likely viva questions and evidence anchors

1. **Why use MCTS if a planner already exists?** The planner picks recipes target by target.
   Search can make an intermediate outside those recipes and measure its downstream value.
   `[E-78, E-80]`
2. **Is the final method reinforcement learning?** No. RL was investigated in depth; no learned
   part helped under matched compute, so the frozen method uses a uniform prior and exact
   planner completions. `[E-36, E-82, D-79, D-105]`
3. **Why did RL fail?** Exploration first (random play almost never solves a mixture), then
   precision: the value error (142) is about 9× the gap between the best two moves (16), and
   33× more data cut it only from 194 to 139. `[E-11, E-46, E-49]`
4. **Did you tune the RL enough?** Eighteen experiments, most with a pass mark fixed in advance:
   PPO, imitation, warm start, expert iteration, AlphaZero loop, four head variants, a data
   scaling run. `[18 November report, learning table]`
5. **What is novel compared with e-MRCM or Fukui?** The outer state search can make a legal
   intermediate before choosing a target recipe and judge it under repeated demand and storage.
   Qualify with the reviewed scope and the e-MRCM reproduction gap.
6. **Why exact rational arithmetic?** Floating error near a tolerance boundary can accept an
   illegal delivery or reject a legal one; exactness also makes hashing and replay reliable.
7. **Why weights 64/8/1?** Sample scarce, reagent intermediate, buffer cheap, following e-MRCM's
   geometric scheme; results under steps and waste goals are also reported.
8. **Are results optimal?** Only where exact search proves it (0.4–6.6% above optimum on the
   stage sets). Full-size results are paired comparisons.
9. **Why is 900 seconds acceptable?** It is a cap for offline protocol design; median wins come
   in seconds on small problems and minutes on large ones; 60 s results are reported too.
10. **What remains?** Faster completion estimates, deeper search on long plans, 4–5 fluid
    mixtures, weight sensitivity, and executing plans on the chip (routing).

## 14. Claim ledger for final drafting

| Claim | Status | Evidence |
|---|---|---|
| Final method is tree search over our planner, no learned part | Decided | D-79, D-83, D-105 |
| Exact environment supports multi-target, demand, partial takes and storage | Verified | `SPEC.md`, core tests |
| Search lowers mean fluid cost on top of our planner in all six sets | Verified at 900 s | E-91 |
| Fully combined constraint cases are planned | Verified, 15/15 at 900 s | E-124 |
| Search adds a clear gain on the 15 combined cases | **No; on par** | E-124 |
| Never worse than the search's starting plan (plain sharing pass) | By construction | D-79 |
| 12/16 published comparisons support lower cost | Verified under prespecified rule | E-91 |
| Valid plan for all 4,075 test problems | Verified | E-85, E-86, E-91, E-96 |
| Search gains are often caused by novel reused intermediates | Supported on selected development wins | E-78, E-80 |
| All four planner variants give 734 on val_emrcm-0007 | Verified (re-run 2026-12-07) | E-78 |
| Learned guidance improves the final search | **Not supported** | E-36, E-46, E-51, E-54, E-82 |
| RL agent solves single dilutions | Verified, 40/40 | E-22 |
| Search globally optimal on main benchmark | **False; do not claim** | Exact coverage limited |
| Routing or execution results | **Out of scope** | D-106 |

## 15. Source map

- Formulation and design: `SPEC.md`, `notes/method_explained.md`.
- Decisions and results: `notes/paper_log.md`; open and closed questions: `notes/questions.md`.
- Supervisor-ready explanations: `notes/report_sources/progress_2026-11-18.md`.
- Current paper: `paper/main.tex`, `paper/sections/*.tex` (the paper still lists the Xeon CPU and
  other details the report leaves out; follow this file for the report).
- Numbers: `paper/data/b1-summary.txt`, `paper/data/joint-mixtures.csv`,
  `paper/data/j4-cutoffs.csv`, `paper/tables/*.tex`.
- Literature: `paper/refs.bib`, `notes/lit_bench/*.md`.
- Benchmark design: `benchmarks/README.md`, `notes/benchmark_plan.md`.
- Ablation rationale: `notes/justification_onepage.md`, `notes/justification_audit.md`.
- Learning history: `notes/paper_log.md` E-9 to E-54, E-82; `notes/training_regime_research.md`.
- Code: `src/meda/core/`, `src/meda/solvers/`, `scripts/`.

## 16. Next drafting actions

1. User: title choice, names, roll numbers, supervisor details, department, logo.
2. Codex: convert sections 3–10 into the 15–20 page report and section 12 into slides, keeping
   evidence markers in the draft.
3. Codex or Claude: make the figures listed in section 11.
4. Claude: review the draft against this file, the log and the data; final say on content.
5. Rehearse to 9 minutes.

## 17. Corrections made in the 7 December audit

For the record (Codex drafts should not reintroduce these):

- Routing and execution material removed (D-106): former 6.9, 7.4 grid configuration, 8.9,
  routing literature, routing claims, viva questions and slide.
- Hardware reduced to the A5000 workstation (D-106); the earlier text listed two machines,
  though the log records one workstation.
- Target denominators are at most 256 (512 on e-MRCM's protocol); 1,024 is the cap on
  intermediates, not a target denominator.
- E-22 single mixtures: peaked at 97.5%, dipped to 72.5%, ended at 85% (not "fell to 85%").
- Opening example: the waste difference (32 → 8) added; all four planner variants confirmed at
  734.
- Held-out set described as two-fluid dilutions.
- Reference list: MTMD (Shalu 2018), SIMOP (Bera 2021) added; Kamal 2020 labelled as MTDA;
  KMS noted.
- `test_s5-096` kept for scale only (a separately run planner variant is cheaper there).
- Planner and search reframed as one method (D-107): published methods lead; the planner
  comparison shows what the search adds.
- Every other number in the 6 December version was checked against the log, `paper/data/` and
  the test files and is correct.
