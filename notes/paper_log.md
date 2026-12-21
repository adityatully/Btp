# Paper log

The running record of everything this project could put in the paper: the claim, decisions and
why they were made, experiments with their numbers, failures and what they taught, and ideas for
figures. It is written for the person who will write the paper months from now and has
forgotten the details.

**How to maintain it**
- Add an entry the same day something happens: a decision, an experiment result, a bug that
  changed behaviour or numbers, a failed run, a literature finding.
- Give every entry a date, an ID (D-, E-, F-, L-), the evidence (commit, SPEC version, file
  path, run folder) and the numbers. Write the numbers down here; logs and scratch files get
  lost.
- Never rewrite history. If a later result overturns an entry, add a new entry and mark the old
  one *superseded by …*.
- Mark anything unverified as **unverified**. Mark example numbers that were made up for
  illustration as **illustrative**.
- SPEC.md stays the source of truth for the design. This file records *why* and *what
  happened*, which SPEC does not keep.

*Started 2026-10-25 from every project chat (2026-09-06 to 2026-10-25), SPEC 0.22, `notes/`
and git history. Last updated 2026-10-26 (E-27, SPEC 0.26).*

---

## 0. Status at a glance (2026-10-26)

- **Built:** exact rules engine, mixing-DAG validator, Gymnasium env with masking, generator
  with feasibility witnesses, exact search with a proved lower bound, split-tree construction,
  sharing pass (teacher and "finish from here" planner), candidate hint columns, evaluation
  harness, PPO with a size-free set encoder (obs/net v2), imitation warm start with a fading
  imitation term, 5-stage design `track2_v1`, three training regimes, `workers` collector.
  SPEC 0.26.
- **Trained:** two 6-run regime pilots (stages 1–3) that never learned mixtures (E-9, E-10).
  Then imitation of the sharing pass with hint columns (E-20, E-21) and a 3M-step warm-start
  PPO run on stages 1–2 (E-22): s1 100% and cheaper than the teacher on average, s2 85% after
  peaking at 97.5%.
- **Open:** why s2 decays after the imitation term ends (E-22); stages 3–5 (sharing-aware
  hints, certifying the teacher on mixtures); the regime question; paper benchmarks.

---

## 1. Paper framing

### 1.1 Problem
Sample preparation on MEDA (micro-electrode-dot-array) digital microfluidic biochips. Unlike
DMFBs, MEDA droplets have variable integer volumes, so mixing is k:l with k + l ≤ M, and a
droplet can be partly taken. The task: given fluids (sample, reagents, buffer), a set of target
ratios with per-target demand and droplet volume, and chip limits (M, storage), produce a mixing
DAG that meets every demand at low cost (fluid, mixes, waste).

### 1.2 The claim (fixed by the user, 2026-10-21)
> One policy produces near-best-known plans for MTMD mixture preparation on MEDA with a storage
> limit, a class no published method handles, while matching specialised methods on the
> sub-classes they do handle.

- MTMD = multi-target, multi-demand. Mixture = N ≥ 2 fluids.
- The user's framing: fill the MTMD gap; be competitive with every existing heuristic on the
  subsets of constraints it covers. The supervisor named no anchor baseline.
- Generalisation (one policy across M, F, T, storage, accuracy, no retraining) is a
  **requirement** of the agent, not the headline. Classical heuristics already work for any M
  and any ratio without training, so "it generalises" alone is weak against them (2026-10-21
  analysis). The headline is the frontier.
- How it is reported (SPEC 1.5): gap-vs-axis curves (M, F, T, demand, storage, accuracy), inside
  and beyond the trained ranges, plus success rate and inference time.

### 1.3 Literature positioning (narrowed wording, 2026-10-22)
Suggested sentence after reading the local PDFs (L-3):
> To our knowledge, no MEDA sample-preparation method accepts a per-target droplet demand vector
> over multiple targets or for multi-reagent mixtures, and none enforces an on-chip storage
> limit. The closest are TVODA, which takes a total output volume for a single dilution target,
> and multi-target methods (e-MRCM, MTWM, incremental WSPM), which produce one droplet per
> target. Demand-driven, storage-aware planning (DDMT) exists only for 1:1 DMFBs.

**Caveat until read:** the robust-aliquot ILP (Poddar et al., ACM TODAES 26(1), 2020) and Dong,
Chen, Chen 2024 (JETTA 40(1)) PDFs are not on disk. They are the remaining risk to this
sentence.

### 1.4 Why RL at all (argument to make in the paper)
The transition function is known and exact, so "the model is unknown" is not the reason (the
user's own commit d0da1f9, 2026-10-13: "we have the transition function, Q learning is
pointless"). The case for learning:
1. **Amortisation and tractability.** Exact search is intractable past tiny problems (E-4, E-6);
   a trained policy answers in milliseconds for any new target set.
2. **The learned value is the missing heuristic.** V* is the perfect A* heuristic, and no
   heuristic exists for MEDA k:l mixing with many targets, demand and storage.
3. **Later, the cost becomes genuinely unknown** (completion time from the router), which is the
   original project thesis (PROJECT_CONTEXT).

### 1.5 Candidate contributions (draft, revise as results come in)
1. An exact, masked RL formulation of MEDA sample preparation with afterstate candidate features
   (the network never does arithmetic) and a validator for every plan.
2. A size-free policy network (set encoder with fluid tokens, compositions as fraction-weighted
   fluid embeddings, relation-biased attention, per-candidate scorer) that reads any F, T, M,
   storage with one set of weights.
3. A split-tree construction that witnesses every exactly reachable target (any F, any M,
   storage-aware, droplets up to M, tolerant targets), used as feasibility witness, failure
   penalty and baseline.
4. A grading protocol for problems no exact method can solve: an admissible, consistent lower
   bound (tolerance-aware, whole-unit draws, waste and mix terms) as an optimality certificate.
5. A measured map of where headroom exists (E-5): sharing and reuse across targets and
   deliveries, and tight storage; single-target dilution is near-solved by construction.
6. Training lessons: the give-up pathology of construction-based failure penalties (F-11) and
   the exploration wall in exact-ratio planning (E-11). (Negative results are publishable;
   PROJECT_CONTEXT says so explicitly.)

---

## 2. Timeline

| Date | What happened | Evidence |
|---|---|---|
| 2026-09-06 | Rung-1 prototype in a separate repo (`RL-experiment`): dilution env, BFS oracle, tabular Q. Agent "beat the oracle" → env bug. | F-1 |
| 2026-10-05/06 | M0–M3: scaffold, exact core, DAG + validator, Gym env. | `c6ec142`, SPEC 0.2–0.4 |
| 2026-10-10 | M4: sampler with witness plans, naive baseline, frozen sets. | `fa5a788`–`9b47627`, SPEC 0.5 |
| 2026-10-13 | M5 exact search, M6 tabular Q: 9/10 tiny optima; table breaks at M = 8. | E-1, E-2, `6c223f7`–`6c49d56`, SPEC 0.6 |
| 2026-10-15 | Train/val leakage fixed; benchmark tiers drafted. | F-5, `1fea2bc`, `eaff56a`, SPEC 0.7 |
| 2026-10-15/16 | M7 evaluation harness; exact search returns a proved lower bound; `val_stage1_v2` with intervals. | E-3, `460decf`–`8ee518a`, SPEC 0.8 |
| 2026-10-16 | Literature review on training regimes (`notes/training_regime_research.md`). | L-1 |
| 2026-10-16/18 | M8 v1: env snapshot/restore, PPO + set encoder; acceptance (a) and (c). | `2a4e15a`, `c24d953`–`0222ac7`, SPEC 0.9 |
| 2026-10-18/19 | Goals redefined: one general agent, no baked-in limits; obs/net v2 specified. | D-8, D-9, `1899bac`, SPEC 0.10 |
| 2026-10-20 | Obs/net v2 built; acceptance (d); split tree; depth step limit; MEDA-first; input ranges fixed. | F-6, D-10–D-15, `4571fd2`–`a669171`, SPEC 0.11–0.13 |
| 2026-10-20/21 | Capability-ceiling audit: droplets up to M, storage-aware tree, blends, tolerant targets, training from a generator. | F-7, `d74334b`–`b83e548`, SPEC 0.14–0.15 |
| 2026-10-21 | Claim fixed; experiments E1–E3 (coverage, headroom, grading). | E-4–E-6, `d2c1478`, `4999101`, `6bbc2fb`, SPEC 0.16–0.17 |
| 2026-10-22 | Stage design `track2_v1`, three regimes, val sets; throughput engineering; pilot 1 launched; paper checks; `workers` collector. | D-18–D-22, F-8–F-10, `8c431bf`–`8f20015`, SPEC 0.18–0.20 |
| 2026-10-23 | Pilot 1 fails (agent learned to give up); bound inadmissible on tolerant targets; both fixed. | F-11–F-13, `2593e3b`, `0680c62`, SPEC 0.21–0.22 |
| 2026-10-24 | Workstation checks pass (619 tests, bound check PASS); pilot 2 launched. | E-8 |
| 2026-10-25 | Pilot 2 plateaus; random-play diagnosis → exploration, not reward. User chooses imitation warm start. | E-10, E-11, D-30 |
| 2026-10-25 | Greedy "get closer" policy solves 20% of s1, 0% of s2: the agent sees the distance but lacks the algorithm. | E-14 |
| 2026-10-25 | Teacher used only where near-optimal (stages 1–2); imitation fades so RL can override; copy test first. | D-31, SPEC 0.23 |
| 2026-10-25 | Imitation copy test: agreement plateaus at 64% (train), s1 greedy 22–35%, s2 ~0%; misses are mix ratios (number theory the network cannot see). | E-15, `903802c` |
| 2026-10-25 | Pilot 2 final (9.83M): expanding best (s1 38–42%), s2 0% in every run; no regime chosen. | E-10 |
| 2026-10-25 | Network gets the first mix right 24% (s1) / 6% (s2) even on trained problems; an exact 'mixes left' feature lifts s1 greedy 25% → 67.5%. | E-16 |
| 2026-10-25 | Teacher study: sharing pass reaches the proved optimum on 51 of 65 (construction 34), never dearer; much closer to the bound on stages 3–5. | E-17, SPEC 0.24 |
| 2026-10-25 | Sharing pass from mid-episode states: always finishes, 4–9 ms (s4 1.8 s); the current penalty charges 2–25× the real cost to finish (no credit for intermediates). | E-18 |
| 2026-10-26 | Finish-from-here planner as penalty, hint columns and teacher (SPEC 0.25). Cheap moves + finish beat the teacher on 7/40 s1 problems (168 vs 475). | D-32, E-19 |
| 2026-10-26 | Copy test with hints + sharing teacher: s1 greedy 95% (70% before the last epoch), s2 72.5% (was 0%), 12 / 6 plans cheaper than best known. Step 1 passes. | E-20 |
| 2026-10-26 | Workstation rerun and ablation: hints are the cause (old teacher does as well); s1 copies at ~70–77% (E-20's 95% was noise), s2 ~65%. Step 2 launched from this network. | E-21 |
| 2026-10-26 | Warm start + PPO, stages 1–2, 3M steps: s1 100% (cheaper than the teacher on average), s2 peaks 97.5% just after imitation ends, settles at 85%; held-out cell 50% zero-shot. | E-22 |
| 2026-10-26 | s2 failures are exactly the 6 longest mixture plans (23–41 teacher steps); 11% of training s2 problems are that long. Plan rebuilt in `notes/plan.md`. | E-23 |
| 2026-10-26 | s2 replay: the warm-start agent does not loop; it hoards droplets (10–25 on chip, 0–3 discards vs the teacher's 7–18) and dithers with low confidence until the step limit. | E-24 |
| 2026-10-26 | RL un-learned discarding: on the teacher's own states the RL agent gives the teacher's discards probability 0.000 (s1) / 0.041 (s2), the copy network 0.85 / 0.96. | E-25 |

---

## 3. Decisions

Format: date · decision · alternatives considered · why · evidence.

### Formulation and environment
- **D-1 (2026-09-06) Unrepresentable mixes are illegal, never rounded.** Alt: round to the
  nearest grid value. Why: rounding makes the arithmetic inexact, breaks the oracle (the optimum
  of a lie), and errors compound. Every k/16 stayed reachable; the constraint only orders the
  work.
- **D-2 (2026-09-06) Reward −cost per step, γ = 1, no terminal bonus.** Why: V*(s) then equals
  minus the oracle's optimal cost, so Q-values can be checked entry by entry against brute
  force. "Choose the reward so the optimal value equals something you can verify."
- **D-3 (2026-10-05) Exact integer arithmetic in the core; cost weights as exact fractions**
  (0.5 read as 1/2). Why: targets have tolerance 0, and exact search must compare costs with no
  rounding. SPEC 0.2.
- **D-4 (2026-10-05) Action = index into the legal list (masking), with afterstate candidate
  features** computed exactly by the env (TD-Gammon idea). Why: the raw action space is huge and
  mostly illegal; the network should judge outcomes, not compute ratios (rule 1).
- **D-5 (2026-10-05) Unfinished episodes are charged a real cost-to-finish** (build the rest with
  a construction and price it), with no bootstrap after the episode ends. Alt: a constant
  penalty. Why: a constant is either too small (agent stalls) or the wrong scale across problem
  sizes. *Partly superseded by D-26 (factor 2).* Idea borrowed from AlphaTensor.
- **D-6 (2026-10-10) Every sampled instance carries a replayed witness plan,** so "solvable" is
  proved, not assumed; the witness cost is a known upper bound.
- **D-7 (2026-10-13) Tabular Q is a test of the env formulation, not a method** (user commit
  `d0da1f9`). It stays as the cheapest end-to-end canary in the slow tests.

### Goal and architecture
- **D-8 (2026-10-19) One general agent, no limit baked into the weights** (user: "one-stop
  solution", nothing that works only for M = 4 or F ≤ 8). Alt: fixed F_max = 4, T_max = 12
  columns (v1). Why: v1's per-fluid and per-target columns were hard ceilings; M is an open
  physical choice (literature 4–10); amortisation needs one policy across problems and chips.
  SPEC 0.10 §1.
- **D-9 (2026-10-19) Observation and network v2:** every count is a set of rows; compositions
  are fraction matrices embedded as Σ_f c_f·x_f over contextual fluid embeddings ("the weight
  matrix became data"); pair facts become per-head attention biases; volumes given as vol/M and
  vol/16; M and storage in globals; per-candidate scorer; size-free aggregation and LayerNorm.
  Precedents for pair-bias attention (cited from memory, **verify**): AlphaFold2, Graphormer,
  ALiBi, T5, Shaw et al. 2018, RAT-SQL. Built 2026-10-20 (`4571fd2`–`2105c55`), SPEC 0.11.
- **D-10 (2026-10-20) MEDA first; 1:1 (M = 2) is a sanity check only** (user: "MEDA ain't
  confined to 1:1"). Consequences: dyadic accuracy grids withdrawn; M trained 3–10; M8 (b)
  re-anchored off the M = 2 set; step-limit multiple re-measured on k:l problems.

### Problem distribution
- **D-11 (2026-10-20) Input ranges** (widest the literature supports, because generalisation is
  the argument; source PLATFORM_PARAMS.md). Train M 3–10 (probe 2, 12, 16); F 2–6 (probe 7, 8,
  10; baselines at ≤ 5); exact targets with M-smooth D ≤ 256 (probe 512); tolerant targets ε ∈
  {0.001, 0.005}; T 1–10, demand 1–4 (probe T 20, demand 6); droplet volume 1–M; storage 2–16 +
  unbounded (our count ≈ literature's k + 2). SPEC 0.16 §1.3.
- **D-12 (2026-10-20) Cost weights fixed at 64 / 8 / 1, mix 1, waste 1** (e-MRCM/CoDOS geometric
  scheme; buffer 1 not 0 because a free buffer gives degenerate plans). The user first chose
  weights-as-input, then reversed it: preference conditioning is later multi-objective work.
- **D-13 (2026-10-20) Target volume = demand × droplet volume, split fixed by the generator.**
  Total-volume input (TVODA style) deferred; it needs a core change.
- **D-14 (2026-10-20) Failure penalty uses the cheaper of naive and split tree per target**
  (user: "the more accurate the penalty, the better").
- **D-15 (2026-10-20) Step limit from the problem itself ("depth rule")**: limit = ⌈4 × Σ over
  deliveries (⌈log_M D⌉ + 1)⌉, raised to fit the witness if needed. Alts: multiple of the
  witness, fixed per stage, randomised, multiple of the best known. Why: independent of any
  construction's quality. *Amended by D-27.*
- **D-16 (2026-10-20) Droplet volume up to M, not M/2.** M/2 had no recorded reason; it was the
  ceiling of our constructions (F-7).
- **D-17 (2026-10-20) Generator = a weighted combination of samplers** (exact grid, ε-tolerant,
  structured experiments); random walk retired as a training sampler. User: "avoid both
  extremes, where the agent sees everything and where it sees nothing".

### Claim, grading, stages, regimes
- **D-18 (2026-10-21) Frontier grading does not block training.** User: a cell is frontier
  because no one has tried it; where possible we grade, where not, the agent is first. Grade
  with the lower-bound certificate, exact optima on small problems, and naive/tree. Stronger
  references (sharing search baseline, faster exact search, LP/ILP, adapted literature methods)
  recorded as options, not prerequisites. SPEC 0.17 §8.4.
- **D-19 (2026-10-22) Stages = constraint cells, one constraint added per stage:** s1 dilution →
  s2 + mixture → s3 + demand → s4 + many targets → s5 + limited storage (15 training cells).
  Gradient targets for half the multi-target dilution draws (most headroom in E-5).
- **D-20 (2026-10-22) Held-out cell: dilution + many targets + demand + limited storage**
  (`heldout_combo_v1/v2`). Alt: hold out the headline mixture cell. Why not: the headline
  result would then come from an agent that never saw the headline problem.
- **D-21 (2026-10-16 and 2026-10-22) Settle the training regime by experiment, with the decision
  rule fixed before running.** User (2026-10-16): "no point making assumptions… let the results
  answer". Regimes: `sequential` (baseline, expected to forget), `expanding` (candidate:
  newest stage 50%, earlier stages share 50%, headroom weights 10/20/70 at the end), `mixed`
  (challenger: all stages from step 0). Rule: reject any regime under 95% success on any stage;
  then lowest gap to best known; if close, the simpler one, then less forgetting. Promotion on
  **validation** success (≥ 95% and gap plateau over 3 rounds), forced after a budget share and
  logged as forced. Earlier, the user also rejected the automatic ladder: stages are a
  diagnostic, not the goal (2026-10-16).
- **D-22 (2026-10-22) Collectors.** `workers` (synchronous per-worker policy copies, still
  exactly on-policy, DD-PPO style; not IMPALA/V-trace) for speed. Rule: never mix collectors
  inside one comparison; runs are reproducible within a collector, not bit-identical across.
- **D-23 (2026-10-15) Grade unprovable problems against an interval [lower bound, best known];
  M8 (b) uses gap to best known.** `gap_to_optimal` is only ever filled from a proved optimum.
- **D-24 (2026-10-15) Training never draws benchmark problems** (`exclude` wired; chip-agnostic
  `problem_hash`). F-5.
- **D-25 (2026-10-21) Report sample units saved next to cost.** Under 64/8/1, one sample unit
  dominates small plans.

### Fixes that changed the training signal
- **D-26 (2026-10-23) `failure_penalty_factor` = 2** (failing costs twice the construction's cost
  to finish). From F-11. A slow test requires a deliberate failure to cost ≥ 1.8× the best known
  plan on every validation problem.
- **D-27 (2026-10-23) Step limit `depth_support`:** counts (fluids − 1) mixes per delivery and
  is floored at 2× the witness. From F-12.
- **D-28 (2026-10-23) `max_stage_fraction` 0.2, and configs that cannot fit every stage are
  refused.** From F-13.
- **D-29 (2026-10-21) n-input mixes for baselines need no core change:** a chain of 2-input mixes
  uses identical fluid and zero extra waste, costing n − 2 extra mixes (checked in the engine).
  Plan: translate baseline plans to chains and report a merged mix count.

### Current
- **D-30 (2026-10-25) Next training approach: imitation warm start from the construction, then
  PPO.** Alts: potential-based reward shaping; easier mixture sub-stages (random play failed even
  on 3-fluid mixtures); MCTS-guided exploration (AlphaGo Zero style, heavier). Why: E-11 shows
  successes are too rare for RL to start from; we have a teacher that solves every problem and
  can generate unlimited demonstrations. Analogy: AlphaGo (supervised on expert games, then RL).
  Difference: our teacher is not optimal, so the RL phase must improve on it. Plan: short test
  on stages 1–2, one seed, ~2M steps; pass bar = stage 2 above 0% and stage 1 past 40%; only
  then re-run the regime pilot. *Plan and pass bar amended by D-31.*
- **D-31 (2026-10-25) Imitate the teacher only where it is near-optimal; RL must be able to
  override it.** The user: AlphaGo learnt from experts, not average players, so the teacher
  must be good on the problems it teaches; and the agent should not start with habits it does
  not need. Evidence on teacher quality (`cheapest_construction`): single target with loose
  storage, median headroom 0% (≤ 1.4% on dilution, E-5), so it is an expert on stages 1–2;
  tight storage, medians 1–82% per cell (up to 149%); multi-target, 50–135% above the proved
  optimum, because it never shares droplets (E-5); medium problems unprovable, interval 28–60%
  wide (E-6). So on stages 3–5 it is an average player. Decisions: (1) demonstrations come
  from stages 1–2 only; (2) the imitation term fades to 0 during PPO, so RL can move away from
  the teacher; (3) before any PPO run, an **imitation-only copy test**: can the network copy the
  teacher's moves on unseen stage 1–2 problems (move agreement and greedy success on
  `val_s1_v2`, `val_s2_v2`)? If it cannot, the warm start is pointless and the problem is the
  network, not exploration; (4) PPO test pass bar: s1 ≥ 90% success, s2 well above 0%, and
  some plans cheaper than the teacher's; (5) a separate teacher study measures a sharing pass
  and published sharing methods (e-MRCM, MTWM, WSPM) against the proved optima, the medium
  sets and the large `val_s4`/`val_s5` problems; (6) stages 3–5 are then run two ways, pure RL
  from the stage 1–2 skills and imitation of the best teacher found; if both stall near the
  teacher's cost, try self-imitation (Oh et al. 2018), then MCTS (M9). Alts: imitate the
  construction on every stage (rejected: teaches the no-sharing habit the agent must later
  unlearn); exact optima as demonstrations (only small problems are provable, E-5). SPEC 0.23
  §11.4.

- **D-32 (2026-10-26) Finish from here: one planner for the penalty, the hints and the
  teacher** (user, after E-16–E-18; SPEC 0.25). The missing fact in E-15/E-16 and in the
  penalty is the same: from this state, using the droplets on chip, what does finishing cost?
  (1) **Penalty** `cost_to_finish: share` = the cheaper of the sharing pass started from the
  state (`finish_from`) and the rebuild; factor 2 kept. (2) **Hint columns** (10 of D_cand
  27): fewest mixes from each Mix result to an open target along the tree's and the sharing
  pass's recipe, and along a depth-2 pure-fluid chain. Not the whole planner per candidate:
  4 ms × hundreds of candidates per step is too slow (E-18). (3) **Teacher** = the sharing pass
  (never dearer than the construction, E-17). Alts: MCTS straight away (needs the same
  leaf value and a prior that the network does not have yet, so it comes after); more data or
  a bigger network (E-15: 3.3× data, +9 points). **Changed guarantee:** the D-26 test bar
  ("failing costs ≥ 1.8× best known") assumed a penalty that ignores progress; it is kept for
  `construction` and replaced for `share` by a per-state one (the charge is the factor times a
  completion that replays from the final state), because an accurate penalty rightly charges
  little for a failed episode whose moves were good (E-19).

- **D-33 (2026-10-26) Fix the cause, not the stage 2 score; then move to stages 3–5** (user,
  after E-22–E-24). Stage 1 counts as learned (comparison with published heuristics still
  open). Polishing s2 from 85% to 95% is not a goal in itself, but the failure mode (hoarding
  and dithering on long plans, E-24) will get worse with more targets and demand, so its cause
  is fixed first. Proposed fix, **not yet adopted**: charge waste up front (every unit is
  charged as waste when it lands on the chip and refunded when delivered), a potential-based
  shaping (Ng et al. 1999) that leaves every finished plan's cost unchanged, makes discarding
  neutral, and closes the gap where the `share` failure penalty does not charge leftovers. The
  user asked for more conclusive evidence before this change: experiments D1–D4 (discard
  behaviour, discard probability on the teacher's own states for the copy network vs the RL
  agent, a "janitor" intervention, and the size of the uncharged leftovers). Dropped for now:
  the constant imitation anchor (run B), a crutch that may stop the agent beating the teacher.
  In parallel: the zero-shot check on stages 3–5 (plan 3.1). The user also noted that "keep a
  droplet only if it is useful later" is a lookahead question, which points toward MCTS
  (plan 4.2).

- **D-34 (2026-10-26) Measure the headroom above the sharing pass before any further agent
  fix** (user, after E-27 and a discussion of what RL is for; plan step 2.0).
  (1) The fair janitor test (E-27) rules out hoarding as the cause; the up-front waste charge
  (D-33) is not adopted. (2) E-27's reading (3), "the agent avoids the costly moves that make
  progress", is one of two readings. The other, **unverified**: the agent is blind once it
  leaves the hint map. The hint tables are fixed per target (the tree's and the sharing pass's
  recipes plus depth-2 pure-fluid chains, `solvers/hints.py`), the recipe hint caps at "4 or
  more", and `val_s2-000`'s map holds 15 compositions, 9 of them "4 or more". Against reading
  (3): with `gamma` = 1 the ×2 finish penalty pays for a real progress move even in a failing
  episode; the agent is unsure (p 0.31–0.64), not confidently cheap; and the observation holds
  the steps left, so a ×2 limit changes its behaviour, which muddies E-27's cost comparison. A
  replay of hint coverage along the failures would separate the two; deferred.
  (3) The user's concern: the recipe hint is drawn by our own planners, at inference too, so
  the agent is "RL guided by heuristic features"; and the sharing pass already solves every
  stage 3–5 problem, at the optimum on 51 of 65 proved problems and within 2–25% of the bound
  on medium dilutions (E-17). Learning is only worth it where the sharing pass can be beaten,
  and that has not been measured. Hint provenance for the paper: the recipe hint is
  planner-derived; the chain hint is arithmetic on the problem alone (cf. AlphaGo's
  hand-computed ladder features, removed in AlphaGo Zero, added back in KataGo for speed).
  A copy test without the recipe hint is a candidate later step.
  (4) Decision: run the headroom check (plan 2.0) first; the agent fixes (1.2), training on
  stages 3–5 and any hint redesign wait for its result. Alternatives discussed and deferred:
  progress shaping (reward += planner's finish cost before − after the move; one planner call
  per step, ~5 ms on s2 and ~2 s on s4, E-18), a constant imitation weight, and MCTS at
  decision time. MCTS is favoured if headroom exists, because lookahead targets the sharing
  pass's known miss (building two intermediates ahead and blending them, E-17).

- **D-35 (2026-10-27) Plan rebuilt around stages 3–5; the best planner is the bar and the
  teacher** (user, after E-28; `notes/plan.md` §4 rewritten). (1) **What the agent must show:**
  cheaper plans than the best planner on stages 3–5, above all on tight storage and many
  targets (E-28). The user's argument: if the agent beats the planner while using its hints,
  the hybrid is a valid result; it must be stated plainly, and the recipe-hint ablation becomes
  a reported analysis (plan 5.3), not a blocker. (2) **Best planner** = per problem the
  cheapest of the sharing pass, its lookahead 3 and its extra target orders (E-28); the proved
  optimum where one exists. It is the **competition** in every grading (answer keys `_v3`) and
  the **teacher** for stage 3–5 demonstrations; new multi-target hints are built from it. The
  failure penalty keeps the plain pass (training only, already ~2 s per failed episode on s4,
  E-18). (3) Facts behind it, checked 2026-10-27: every benchmark problem is planner-solvable
  by construction of the generator, so "problems the planner cannot solve" is no argument at
  our ranges; at inference the planner enters only through the recipe hint, a fixed
  per-target map that ignores what is on the chip and reuse across targets. (4) Order: fix
  F-16, hint coverage (3.2) before any hint redesign (3.3), copy tests stage by stage, then
  warm start + PPO. (5) **Defaults** until the user changes them: expanding regime as a
  stand-in (regime pilot 3 once stages 1–5 are learnable, with the user's curriculum design),
  pass bars move agreement ≥ 70% / greedy success ≥ 60% for copy tests, success ≥ 90% (s3) /
  ≥ 80% (s4–s5) and median cost within 5% of the best planner for PPO. (6) Parked: stage 2
  polish, the up-front waste charge, the second seed on stages 1–2. The user found the volume
  of open decisions overwhelming; from now on a decision is brought to them only when its
  step is reached.

- **D-36 (2026-10-27) A mini literature comparison on stages 1–2 before the full benchmark**
  (user; plan 2.4, `notes/questions.md` Q-49). Five or six published heuristics that claim
  single-target dilution or mixture preparation are implemented from their PDFs (SPEC 10.4) and
  checked against a worked example or table in each paper. They run on `val_s1_v2`,
  `val_s2_v2` and the proved E2 s1/s2 problems, next to the sharing pass, the best planner and
  the agent (E-22). Why now: no comparison with the literature exists (E-17 task 3, E-23), and
  stage 1–2 methods are the most numerous and the simplest to check. The full comparison stays
  plan 6.3. Run in its own session and branch. Agent and planner costs on these sets already
  exist (`notes/headroom/records.jsonl`): against the best planner the agent is cheaper on 7 / 8,
  equal on 19 / 12, dearer on 14 / 14 problems, and fails 0 / 6 (s1 / s2). Its wins save 1–3
  sample units where the planner draws many (Q-100).

- **D-37 (2026-10-27) Test search before training stages 3–5; stop adding heuristics**
  (user; plan 4.2 brought forward, Q-8, Q-105, Q-106). Why: the agent learns beyond copying
  (E-22) but ends level with the planner on average, and on proved s2 problems exactly where
  the planner ends (1.425 vs 1.430 × optimum, MRCM 1.018; E-29). Each fix so far improved the
  planner or its hints (sharing pass, variants, hints; MRCM was next), which raises the agent's
  floor but ties its ceiling to our heuristics, and stages 4–5 have no published method to
  borrow from. Alternative considered: MRCM's trees as a planner option and teacher for
  mixtures (Q-104), kept as a baseline only for now. Test (`scripts/search_check.py`): MCTS
  over the env on problems where a cheaper plan than the best planner is known (A: 23 proved
  E2 problems where it is > 2% above the optimum; the greedy agent solves 15, beats the planner
  on 1, reaches the optimum on 0. B: 13 `val_s2_v2` problems where MRCM is cheaper). Variants:
  `net` (network prior, planner finish as leaf score), `uniform` (flat prior, planner finish),
  `zero` (network prior and value head, no planner call during play), 64 and 256 simulations.
  Reading fixed in advance, on A at 256: (1) `net` below the best planner on ≥ 1/3; (2) `net`
  below on more problems than `uniform`; (3) `zero` below on ≥ 1/3. (3) → search as the
  network's teacher (expert iteration) is next; (1) without (3) → the gains come from planner
  finishes after a few searched moves (as E-19), not from learning; neither → rethink before
  stages 3–5. `zero` was added after a Mac smoke test with a random network: a flat prior with
  planner finishes found plans below the planner on 2 of 2 dilution problems at 8 simulations,
  so lookahead with planner finishes alone cannot tell learning apart.

- **D-38 (2026-10-28) Expert iteration, round 1: search as the teacher** (user; plan 4.2,
  E-33). Why: search with planner finishes finds the planner's misses (E-33), but takes minutes
  per problem, and the network, taught by the planner, adds nothing. If the network can learn
  the search's plans, learning earns its place (fast play, and a better prior for the next
  search); if not, the method is search + planner. Alternatives: report search + planner and
  drop learning; PPO with search plans as an anchor (later rounds). Design: ~1,000 new practice
  problems (30 per E2 cell at indices ≥ 1000, the cells of the search test's set A, plus 400
  fresh stage 1–2 draws held out from every val set; any equal to a search-test problem
  dropped). Each is planned by the sharing pass and by flat-prior search with planner finishes
  (256 simulations, 300 s cap), the search plan kept only if cheaper (`scripts/expert_iteration.py`).
  Two copy arms from the E-22 weights, same problems and settings
  (`scripts/imitation_check.py demos=... init=... arm=search|planner`, 20 epochs): A copies the
  search's plans, B (control) the planner's. Re-test with `scripts/search_check.py` (sets A and
  B, `net` and `zero` at 256) and the val greedy grading. **Pass bar, fixed in advance:** on set
  A, arm A's greedy agent is below the best planner on ≥ 8 of 23 (E-22: 1) **or** its `zero`
  search is (E-33: 3); arm A beats arm B on that measure; val_s1 success ≥ 95% and val_s2
  ≥ 80% (E-22: 100%, 85%). Readings: pass → round 2 (the new network as the search's prior);
  A ≈ B → the gain is the new problem kinds, not the better teacher; neither improves → the
  network cannot absorb the search's plans; report search + planner.

- **D-39 (2026-10-28) Stages 3–5 first; stages 1–2 as the testbed** (supervisor Tom, meeting
  with the user). Tom agrees with the direction so far, and asks for more attention on the
  multi-target, multi-droplet problems (stages 3–5). Stages 1–2 stay as experimental problems
  for trying methods quickly, not a goal in themselves. In practice: every experiment reports
  stages 3–5 next to 1–2, and a method is judged by its effect there. Consistent with D-35 (the
  claim is about stages 3–5) and D-34 (stop polishing stage 2). First application: expert
  iteration round 1 (D-38) grades the copy arms on all five val sets (`stages=5`), not only
  stages 1–2; its pass bar is unchanged, and the stage 3–5 numbers are reported against the
  zero-shot E-26 baseline (s3 32/40, s4 11/40, s5 16/42).

- **D-40 (2026-10-29) Expert iteration round 2: test the loop, and teach the value head to
  judge** (user, after E-34; plan 4.2). Why: round 1 was half a turn of the AlphaZero loop
  (search observed, the network copied the moves); the loop itself (the new network guides the
  next search, which teaches again) was never run, and the value head, which a search without
  the planner runs on, was never trained on what search observes (a gap in D-38's design). Of
  the open questions this answers the most: whether learning climbs past search + planner, and
  whether the planner can leave the judging role on stages 4-5, where no published method
  exists. Deferred until it reads: a stage 3-5 comparison of search alone against the planner
  at equal time, the stage 2 drop of E-34, regimes and the full training run.
  **Design.** (1) *Search:* the round 1 search-taught network (`copy_search`) as the prior,
  planner finishes as the judge, 256 simulations, 600 s cap, ties at random (seeded per
  problem). Practice problems all new: 30 per E2 cell at indices ≥ 2000 and 500 fresh draws
  over stages 1-5 (`upto=5`, seed 1; D-39). (2) *What it observed* (`samples=1`): at every
  position visited ≥ 64 times, the visit counts; at those and up to 16 other positions per
  problem, the remaining cost of the cheapest whole plan seen through it (an achievable upper
  bound). (3) *Two copy arms from `copy_search`*, same data and settings
  (`imitation_check.py arm=visits`, 10 epochs, stages=5): **V** trains the policy toward the
  visit counts and the value head toward -(remaining) x 0.01 (`value_coef=0.5`, PPO's own
  weight and scale); **P**, the control, the policy only (`value_coef=0`). 5% of the problems
  are held out for the value's error in cost units. (4) *Re-test* as E-34: `search_check.py`
  (sets A and B, `net` and `zero` at 256, greedy at 1) and the greedy val grading on s1-s5.
  **Pass bar, fixed in advance** (R1 = round 1's `copy_search`, E-34), on set A at 256:
  **(a) the value head judges:** V's `zero` search below the best planner on ≥ 8 of 23 (R1: 5)
  and on more than P's (ties: lower mean ratio to the optimum). **(b) the loop climbs:** V's
  greedy agent solves ≥ 21 of 23 at a lower mean ratio to the optimum than R1 (1.447), and V's
  mean greedy success over val s3-s5 is at least R1's (59.2%: 85, 45, 47.6). Readings: (a) →
  round 3 with the value head as the judge (the no-planner search writes the answers; the
  planner stays only as the bar); (b) without (a) → the loop climbs with the planner as judge,
  round 3 as round 2 with more value data; neither → stop the loop: the method is
  network-guided search with planner finishes, and learning's role is speed. s1-s2 reported as
  the testbed (D-39), not in the bar.

- **D-41 (2026-10-30) Before round 3: test search where the claim is, full-size stages 3-5**
  (user, after E-35). Why: every search result so far (E-33-E-35) is on set A (23 *small*
  proved problems, 18 of them stage 4-5 cells) and set B (stage 2 mixtures); the claim (D-35)
  is about full-size stages 3-5, which were only graded with the network alone. E-35's "17 of
  23 without the planner" may not carry over. No new training. **Design.** Set C: `val_s3_v2`,
  `val_s4_v2`, `val_s5_v2`, minus the 23 of 122 where the best planner is within 2% of the
  lower bound (already optimal): **99 problems** (C3, C4, C5). Round 2's V network
  (`outputs/expert/round2/copy_v`), `search_check.py sets=C sims=1,256 uniform=256
  seconds=900`: `net` (prior + planner finish), `zero` (no planner; at 1 simulation = the
  network alone), `uniform` (flat prior + planner finish: lookahead without learning). Time
  per problem is reported; the planners take milliseconds, so "equal time" is read as cost at
  the reported time. **Reading, fixed in advance**, on all of C at 256 (D-37's three
  questions): (1) `net` below the best planner on ≥ 1/3 (33 of 99); (2) `net` below on more
  than `uniform` (ties: lower mean ratio to the planner); (3) `zero` below on ≥ 1/3. **(1) and
  (3)** → round 3 is worth running; **(1) without (3)** → the value head does not carry over to
  full-size stages 3-5, so round 3 must train on them before it can judge there; **neither**
  → search does not beat the planner where the claim is; rethink before round 3. Caveat
  known in advance: on long plans (up to 232 steps) the flat-prior search will often hit the
  cap, which weakens the (2) comparison; the cap count is reported.

- **D-42 (2026-10-30) Fair-time test: is E-36's gain lookahead or time?** (user, after E-36).
  Why: in E-36 the search ran up to 900 s per problem against the planner's ~1 s, so "16%
  cheaper" may only be "more time". The planner gets the same 900 s: `scripts/fair_time.py`
  restarts the sharing pass with random choices (a random target order, a quarter of the time
  one of its own; for each delivery group one of the 4 cheapest candidates, the i-th with
  weight 2^-i), seeded per problem, keeping the cheapest plan; it starts from the best
  planner's cost, so it is never dearer. Cost recorded at 1, 10, 60, 300 and 900 s. Set C as
  E-36 (99 problems). Leans the planner's way: the search often finished early (C3 median
  162 s). **Reading, fixed in advance**, on all of C, `net` at 256 (E-36's records) against the
  planner at 900 s, ratio = mean search / planner cost: **ratio ≤ 0.95 and search cheaper on ≥
  50** → lookahead is real, not time; **ratio ≥ 0.99** → the gain was time; otherwise partly,
  reporting how much of the 16% survives. Smoke run (3 problems, 30 s): the restarts found
  nothing below the planner (28 to 859 tries).

- **D-43 (2026-10-30) Cost-vs-time race: does the network make search faster?** (user, after
  E-37). Why: E-36/E-37 show the gain is lookahead, and the network adds no quality at 900 s
  (85 vs 83 of 99). If it has a role as a guide, it is speed: a good plan sooner. This is the
  amortisation claim's first test, with no training. **Design.** `search_check.py` now records
  each search's cheapest whole plan over time (`trace`), so one run at the 900 s cap gives every
  shorter budget. Cost at t = the cheaper of the best planner and the search's plan by t. Round
  2's V network, sets C (99) and B (13), `net`, `zero` and `uniform` at 256 simulations.
  **Reading, fixed in advance**, on all of C: **the network makes search faster** if at 10 s
  or at 60 s `net`'s mean cost / planner is at least 0.02 below `uniform`'s and `net` is
  cheaper than `uniform` on more problems than the reverse; otherwise no speed gain at these
  budgets. B (mixtures) reported the same way, no bar. Faster → the guide's role is speed, and
  round 3 trains for it; not faster → the network adds nothing as a guide on full-size problems
  and its only remaining role is the judge (round 3) or none.

- **D-44 (2026-10-30) No weaker-planner finish in the search** (user, after E-38). A depth-2
  finish inside the search (10-18× faster, 7-10% dearer, E-38) would be one more open line to
  manage. Parked: it can return as a no-learning baseline for round 3's value head if needed.
  Planner speed work stops at E-38's safe changes (identical plans). Order: D-43's race, then
  round 3.

- **D-45 (2026-10-31) Expert iteration round 3: teach the value head full-size stages 3-5**
  (user, after E-39). Why: the network adds nothing as a guide on full-size s3-s5 (E-39); its
  remaining role there is the judge, which works on small problems (E-35: 17 of 23) but gets
  stuck on 48 of 99 full-size ones (E-36, E-39), likely because round 2 practised on ~100
  full-size problems per stage. One change from round 2, the practice mix, plus the value data
  it needs. **Design.** (1) *Search:* round 2's V network as the prior, planner finishes, 256
  simulations, 600 s cap. Practice problems all new: 1000 stage draws with the design's final
  weights (`weights=final`: s3 0.2, s4 0.35, s5 0.35, s1 and s2 0.05; seed 2) and 10 per E2
  cell (`first=3000`). Up to 64 value positions per problem (`value_cap=64`; round 2: 16). (2)
  *One copy arm* from V: policy toward visit counts, value toward the remaining cost
  (`value_coef=0.5`), on round 2's data and round 3's together (a replay, as AlphaZero keeps
  recent games), 10 epochs. (3) *Re-test:* `search_check.py sets=A,B,C sims=1,256 uniform=0`.
  **Pass bar, fixed in advance** (R2 = round 2's V, E-35/E-36/E-39), at 256: **(a) the judge
  works at full size:** `zero` on C below the best planner on ≥ 33 of 99 (R2 29) and
  unfinished on ≤ 24 (R2 48); **(b) kept on small problems:** `zero` on A below on ≥ 14 of 23
  (R2 17). Gate: R3 replaces R2 only if (a) and (b) hold. **Readings:** (a) and (b) → the value
  head can judge full-size problems; next, race `zero` against `net` at equal time on C (is
  the judge faster than the planner's finish?). Not (a), but unfinished on C ≤ 36 → more
  full-size data helps; one more round of the same. Otherwise → judging full-size problems
  does not come from this kind of data; stop the loop on s3-s5: the method is search with
  planner finishes, learning where the planner is weak (mixtures, E-39). Reported, no bar:
  val greedy success s1-s5 (watch s2), set B.
- **D-46 (2026-10-31) Dead-end check before any further round (Q-115)** (user, after E-40).
  Why: by construction the value data has no position that cannot be finished
  (`Search.samples` drops every position with no whole plan seen through it), and the
  no-planner search fails by walking into such positions. More data of the same kind made it
  worse (E-40). Before changing the training, check that this is the cause. `scripts/dead_ends.py`:
  (1) count what the practice search drops (56 fresh final-weight stage draws, round 2's V
  prior, as round 3's generation); (2) replay round 3's no-planner games on set C and, at every
  position, compare the value head's remaining cost with whether the planner can still finish.
  **Reading, fixed in advance:** (2) the head does not see the cliff (median head estimate at the
  first unfinishable position / at the position before ≤ 1.1) and (1) the practice search drops
  ≥ 1% of its positions → keep dropped positions in the value data with the worst value. (2)
  without (1) → take dead ends from the no-planner search's own failed games. Not (2) → the head
  sees the cliff; the failures come from elsewhere, and Q-115 is not the cause. A first local
  try (2 problems, flat prior, 16 simulations) dropped 155 of 610 positions on one of them, so
  dropped positions are not rare; this is the check, not the measurement.
- **D-47 (2026-11-01) Expert iteration round 4: teach the value head dead ends** (user, after
  E-42). Why: E-42 shows the head scores positions the planner can no longer finish as no worse
  than the move before (0.98), and the practice search almost never meets one (0.5%), so the
  dead ends must come from the no-planner search's own games (D-46's rule). **Design.** (1)
  *Labels* (`dead_ends.py part=label`): round 3's network plays 400 fresh stage draws (final
  weights, seed 4, never a test problem) with the no-planner search (256 simulations, 600 s
  cap); every position of each game is a value target: the planner's remaining cost where it
  can still finish, else the env's failure penalty (`failure_penalty_factor` 2 × the planner's
  remaining cost at the last finishable position, SPEC 5.8). These are also the positions the
  network itself reaches, which rounds 2-3 never trained on. (2) *Copy* from round 3's network
  on rounds 2 and 3 plus the labels (labels last, so the held-out 5% are its positions),
  `arm=visits value_coef=0.5`, 10 epochs, on the GPU. (3) *Re-test* as round 3, plus
  `dead_ends.py part=zero` on the new network. **Pass bar, fixed in advance** (as D-45, at
  256): **(a)** `zero` on C below the best planner on ≥ 33 of 99 and unfinished on ≤ 24;
  **(b)** `zero` on A below on ≥ 14 of 23; **(c, the mechanism)** the head sees the cliff:
  median head estimate at the first unfinishable position / one move before > 1.1. Gate: R4
  replaces R2 only if (a) and (b). **Readings:** (a) and (b) → the judge works at full size;
  race `zero` against `net` on C. (c) without (a) → the head now sees dead ends but the
  failures have another cause (14 of E-42's 53 stayed finishable to the end); report, and the
  network stops on s3-s5. Not (c) → the labels did not teach it: a learning problem (Q-111:
  the value head reads only the global token); the network stops on s3-s5 and the question goes
  to the supervisor.
- **D-48 (2026-11-01) Fit check before deciding (Q-111, user, after E-43).** Why: the guide and
  the judge both fail on s4-s5, which points to one cause in the network, but the numbers so
  far cannot say which: the copy log's training agreement (87.5%, the search's most visited
  move on training positions) and its per-stage `val_agree` (~50% on s4-s5, the *sharing
  pass's* move on the validation sets) measure different things, so comparing them
  says nothing. `scripts/fit_check.py` measures one thing on both: per stage, top-move
  agreement with the search's most visited move, value error, and **pair order** (at two
  sibling positions of one problem with targets > 1% apart, how often the head says which is
  cheaper: what the search needs from a judge), on sampled training problems and on the
  held-out 5% the copy step kept out. Run on round 3's network (its held-out problems have
  visit counts; round 4's are labels only) and on round 4's (value only). **Reading, fixed in
  advance, on s4-s5:** guide: training agreement < 0.6 → cannot fit (the network: Q-111's
  architecture branch); held-out < training - 0.15 → fits but does not generalise (data or what
  it reads); else fits and generalises. Judge: the same with pair order (< 0.7; - 0.1);
  held-out pair order < 0.6 → its ranking of alternatives is close to a coin flip.

- **D-49 (2026-11-01) AlphaZero loop pilot: train on the outcomes of its own play** (user,
  after E-44: "learning the planner is fundamentally wrong"). Why: E-44 shows the network
  copies what it is shown; what it was shown is the planner's view: visit counts of searches
  judged by planner finishes (so the guide points where a flat prior plus the planner already
  goes) and value targets that are the cheapest plan seen through a position, finished by the
  planner (noisy: a rarely tried position gets a dearer target). AlphaZero trains on its own
  games: visit counts at the positions it played, and as value the real outcome. **One change:
  the training signal.** Hints stay as they are (planner tables, a later separate test); the
  network starts from round 3's (a warm start, as AlphaGo's copied policy). `scripts/
  zero_loop.py`. **Play:** the no-planner search (256 simulations, 120 s cap, Dirichlet root
  noise α 0.3, ε 0.25) plays fresh problems: 10 per small E2 cell (indices 5000 + 100 × turn)
  and 300 stage 1-3 draws (seed 1000 + turn), never a test problem (curriculum: where the
  no-planner search finishes most; s4-s5 only if it climbs). Targets only on the positions
  played: visit counts, and the remaining cost of the cheapest whole plan the search itself
  reached through the position; where none, the failure penalty `failure_penalty_factor` (2) ×
  the cheapest construction of the whole problem, raised to 2 × the dearest finish on the same
  line if that is dearer, so giving up is never cheaper than finishing badly. No planner in
  play or targets. **Train:** `imitation_check.py arm=visits value_coef=0.5`, 2 epochs, GPU, on
  the last 3 turns' games, from the previous turn's network. **Eval:** the no-planner search on
  A, B and C3 (66 problems, best planner known), 256 simulations, 300 s cap; turn 0 = round 3's
  network. 8 turns. **Reading, fixed in advance, on all 66 at the last turn vs turn 0:**
  *climbs* if below the best planner on ≥ max(5, 20% of turn 0's count) more problems and no
  more unfinished → the targets held the network back; extend to s4-s5, race against planner
  finishes. Unfinished falls without the cost gain → it learns to finish, not to economise.
  Neither → own-outcome targets do not lift it at this scale either; stop, report.

- **D-50 (2026-11-01) Resolution check: is there anything for the network to do?** (user,
  after E-45: "what are we missing?"). Five attempts changed what the network is taught
  (planner copy, dead-end labels, own outcomes) and none helped, though it fits what it is shown
  (E-44). Two guesses that do not depend on the teacher, measured on the searches' own data
  before anything is built on them. **Policy:** in Go a position has ~250 moves and a search
  without a prior drowns; if ours have only a few, 256 simulations try them all and no prior
  can steer (a flat prior matched the network, E-36, E-41). **Value:** in Go one move shifts the
  win chance a lot; our head predicts the whole cost to finish, and sibling moves may differ by
  a few percent of it, less than the head's error (16% on new s4-s5, E-44); then no target
  could make it rank them. If so, predict only what varies (cost above the planner's finish:
  AlphaGo blended its value net with rollouts rather than replacing them). `scripts/
  resolution_check.py`, on the rounds 2 + 3 demos and round 3's network, split as the fit
  check. Per stage: candidates per position and the share tried; per sibling group (children
  of one position, compared on whole-plan cost = spent + remaining, as the search compares
  them): best vs runner-up gap, the head's error, how often the head and the planner finish
  pick the best sibling against chance, and |target - planner finish|. (E-44's pair order
  compared remaining cost only, without the move's own cost, and grouped by depth rather than
  parent; this measure does not.) **Reading, fixed in advance, on held-out s4-s5:** policy:
  median candidates <= 8 and median share tried >= 0.8 → the search tries nearly every move,
  a prior has little to steer; value: median runner-up gap < median head error → the head
  cannot resolve the choice that matters; residual: median |target - planner| < half the
  median target → cost above the planner is the smaller quantity to learn.

- **D-51 (2026-11-02) Value head on the cost above an exact bound: check first** (user, after
  E-46). E-46: the head predicts the whole cost to finish (median 777 on s4-s5), is off by
  ~142, and sibling moves differ by ~16, so it cannot rank them; and its targets are mostly the
  planner's own finish. Proposal: keep the network, change what the value head predicts. The
  conservation lower bound (`fluid_bound_heuristic`, SPEC 10.2, exact) gives the large fixed
  part of the cost; the head predicts only the excess above it (target - bound), and a
  position's value is bound + head. No planner needed at the leaves. The policy head is
  unchanged: it is trained, as before, on the visit counts of searches judged by the new value.
  Alternatives: excess above the planner's finish (keeps the planner at every leaf); a ranking
  loss over siblings. **Before building it**, the resolution check gains bound columns (same
  data, round 3's network): the bound and the excess at each position, how often bound alone
  picks the best sibling, how often and by how much the search's target beats the planner
  finish, and a projection of the head's error on the excess (its present relative error times
  the median excess). **Reading, fixed in advance, held-out s4-s5:** median excess < half the
  median target → the bound carries most of the cost (else it is loose and the change gains
  little); projected error < runner-up gap → at its present relative error the head could
  resolve sibling moves (a projection, not a measurement; the build decides).

- **D-52 (2026-11-02) Gain head: learn where the planner's finish can be beaten** (user, after
  E-47). E-47: a head on the whole cost, or on the cost above the bound, is too coarse to rank
  sibling moves (error ~142, projected ~62, gap ~16) and the trained head ranks no better than
  the bound; but at 24% of s4-s5 positions the search found a finish cheaper than the planner's,
  by a median 65. **Change: the value head's target.** At each position, gain = planner finish
  - the cheapest finish the search saw from there (>= 0; zero at about three positions in four).
  Same network, same policy target (visit counts); no new head. In the search a position is
  worth spent + planner finish - predicted gain; the planner's own finish is still offered as a
  plan, so the search can never return worse than with the planner alone. The planner stays at
  every leaf: the method is a hybrid (the network corrects the planner), not planner-free.
  **Steps, each with its bar, the next only if it passes:** (1) labels: replay up to 300
  problems per stage of the rounds 2 + 3 demos, planner finish at every position, store gains
  (~1.5 h on coe9 at E-46's rate). (2) copy: from round 3's network, value target = gain,
  `arm=visits`, GPU, held-out = last 5% as before. (3) offline check on held-out s4-s5, the
  sibling-pick test of E-46: planner - predicted gain must pick the best sibling >= 5 points
  more often than the planner alone (0.77 → >= 0.82), and the head must rank positions with a
  gain above those without (AUC >= 0.7). (4) only then the search on set C at equal time vs
  today's planner-finish search (84 of 99 below the planner, E-36): more below, or a lower cost
  ratio on the same problems. Caveats: a gain is only what the search happened to find (a lower
  estimate of the true one); targets are cheapest-seen, so "planner picks best" is partly
  circular (E-46). *Built 2026-11-02:* `scripts/gain_check.py` (`part=label`, then the
  copy step `imitation_check.py arm=visits value_coef=0.5 epochs=10` from round 3's network on
  the label file, then `part=check`); the label file keeps the held-out problems last so the
  copy step's held-out 5% is a subset of them, and the check runs on exactly those.

- **D-53 (2026-11-02) Data scaling check: is the value head held back by how much it sees?**
  (user, after E-48: "let us experiment and find out" whether a value head can replace the
  planner on s3-s5, or the claim becomes search over a planner with learning where it is
  weak). Every value target so far was noisy (what one search happened to find) and came from
  ~1,600 problems; AlphaZero and AlphaTensor trained on millions of clean labels. Before
  building bulk label generation (AlphaTensor's backward-generated problems, which give the
  cost of a known plan, not an optimum), test whether more data helps at all. **Labels:** the
  planner's own cost to finish at each position (clean, no search). **Positions:** round 3's
  network plays fresh s4-s5 problems by sampling (a line stops at twice the planner's plan
  length); at 8 random positions on the line, the position, the played move and 5 other random
  legal moves are labelled, so siblings form groups (~50 positions per problem, so 300k
  positions are ~6,000 problems). **Train:**
  the value head alone (`imitation_check.py arm=visits value_coef=1`, no visit counts), from
  round 3's network, on nested sets of 10k, 30k, 100k and 300k positions (epochs 40, 15, 6, 3,
  so the small sets are trained to fit). **Measure** on 60 separate held-out problems: how
  often the head's choice among siblings (spent + predicted finish) is the planner's. This is
  the least a replacement must do. **Reading, fixed in advance:** agreement rises >= 0.05 at
  every tripling → data is the bottleneck: build bulk labels; rises < 0.02 from 10k to 300k →
  not data: stop trying to replace the planner on s3-s5 and change the claim; otherwise data
  helps slowly (decide then). Bound and chance picks are reported alongside. *Built
  2026-11-02:* `scripts/scaling_check.py` (`part=label`, the four copy runs, `part=check`). *Changed
  2026-11-02, before any result (user: "do whatever feels right"):* labelling ran at ~2
  positions/s on coe9 (workers waited on batches; fixed: problems stream, a stopped run
  resumes), and even fixed 300k would take ~21 h more, so the sizes are 3k, 10k, 30k, 100k
  (epochs 100, 40, 15, 6). The bar is unchanged: +0.05 at every tripling, or under +0.02 from
  the first to the last.
- **D-54 (2026-11-03) Two new value heads, offline: one that reads the moves, one trained to
  rank** (user, after E-49: "we try these"). E-49 leaves two changes never tried. (1) The value
  head reads only the global token, which never sees the candidate moves or the hint columns
  (they enter only the policy's scorer, `networks.py`): it estimates the cost to finish blind
  to which droplet is one mix from a target, the blindness the hints fixed for the policy
  (E-16). (2) Every head so far was trained to hit the cost; the search needs only the order
  of siblings, whose gap is ~1% of the cost. **Arms** (`scripts/head_check.py`), all from round
  3's network, whole network trained, E-49's data (`train_100000.jsonl`, graded on its 60
  held-out problems), 6 epochs: `global` (today's head, squared error: the control, expected
  near E-49's 0.39), `moves` (attention + mean pooling over the scorer's last hidden layer of
  the legal candidates, with the global token, into a new MLP; squared error), `rank` (today's
  head; per sibling group, cross-entropy between softmax(-(spent + predicted finish) / 10) and
  the cheapest sibling), `moves_rank` (both). `SetEncoderNet.candidate_inputs` split out of
  `forward` (outputs unchanged). **Measure:** as E-49, how often spent + predicted finish picks
  the planner's cheapest sibling; also `top2` (cheapest among the head's two best: what pruning
  children before planner finishes would need). **Reading, fixed in advance:** an arm is
  useful if it picks the cheapest sibling >= 0.55 on the held-out problems; then it goes into
  the search (pruning which children get a planner finish, a speed-up). None useful → the head
  cannot rank siblings even seeing the moves and trained to rank; Q-125 (the claim) is next.
  Limit stated up front: trained on planner labels, a head can at best rank as the planner
  does; its use is speed, not quality.
- **D-55 (2026-11-03) Finisher test: does the search improve a published planner put at its
  leaves?** (user: "start working on this insight"; an experiment, not a claim change: Q-125
  stays open). The search returns the cheapest whole plan it sees and its root's first leaf is
  the finisher's own plan from the empty chip, so it is never dearer than its finisher (the
  "fortified rollout" of Bertsekas, Tsitsiklis & Wu 1997); whether it is *cheaper* is
  empirical. So far only our sharing pass sat at the leaves. **Finisher:** MRCM from the
  current chip (`meda/solvers/baselines/paper_finish.py`, `MrcmFinish`): droplets on chip are
  offered as e-MRCM offers droplets an earlier target made (an exact child match costs nothing),
  e-MRCM's target order, demand 1 only; built through the sharing pass's builder (leftovers
  discarded only for room, exact cost). On an empty chip it is MRCM's own plan (equal cost on
  the 5 fast B problems, tested). MRCM's mixing models per (composition, volume) are cached
  across leaves: same trees, 10-30× faster on repeat calls (first call up to 23 s on B).
  Known limit: a droplet left part-way through an n-input mix is not reused (MRCM never names
  it). **Run** (coe9): set B (13 `val_s2_v2` single-target mixtures where MRCM beats our best
  planner), flat prior, 256 sims, 900 s cap, finishers `share` and `mrcm`
  (`search_check.py sets=B finishers=share,mrcm sims=256`). **Reading, fixed in advance:**
  `uniform/mrcm` below MRCM on >= 1/3 of B (>= 5 of 13) → the search improves MRCM; 1-4 → a
  weak gain; 0 → MRCM's misses are not reachable by lookahead with its own finishes at this
  budget. A plan dearer than MRCM is a bug (raised). Reported, no bar: the `share` finisher on
  the same problems. Smoke run (Mac, 2 problems, 16 sims, 60 s, not a result): val_s2-000
  176 vs MRCM 234 (one searched move, then MRCM's finish), val_s2-003 equal.
- **D-56 (2026-11-03) Does the network guide the search where our planner is weak, at full
  size?** (user: "we test this first"; an experiment, Q-125 stays open). The network helped the
  search only on set B (E-39: 13 s2 mixtures where MRCM beats our planner, 0.59 vs 0.68 of the
  planner at 60 s) and not on set C (E-36, E-41), which was chosen as "planner above the bound",
  not "planner weak". No full-size counterpart of B was ever tested. **Set D**
  (`search_check.py sets=D`): the `val_s3-s5_v2` problems on which e-MRCM or NFSP (from
  `lit_bench_full.py`, L-8, run first) is cheaper than our best planner; chosen by outside
  methods, so neither search is favoured. **Run** (coe9): round 2's V network (the one the gate
  keeps, E-40), `net` vs `uniform` at 256 sims, 900 s cap, as E-39. **Reading, fixed in
  advance:** D-43's race rule on D: the network helps if at 10 s or 60 s `net`'s mean cost /
  planner is >= 0.02 below `uniform`'s and `net` is cheaper on more problems than the reverse;
  otherwise it does not. With fewer than 10 problems in D, reported only (no reading).
  Reported, no bar: how many of D the search brings below the published method.
- **D-57 (2026-11-03) Goal check: does the planner, and the search over it, fall short under the
  literature's other goals?** (user: "the cost change ... is the property of the literature";
  an experiment, Q-125 stays open). E-51: wherever planner finishes aim at the right goal, the
  search fixes the planner's misses and the network adds nothing. A network can only matter where
  planner finishes mislead. Our planner was built for priced fluid; the literature's other two
  objective families (L-6, `notes/lit_bench/objectives.md`) are **steps** (mix operations first:
  DFM, Generic, MTMD, DDMT) and **waste** (STWM, MTWM, NFSP-W). Each is written "this first,
  then fluid"; here as weights (`configs/costs/steps_first.yaml`, `waste_first.yaml`): one mix
  (or one wasted unit) costs 65,536, the 64/8/1 fluid weights break ties. The run raises if any
  plan's remaining cost reaches 65,536 (then the weights would not be lexicographic). **Run**
  (`scripts/goal_check.py`, coe9): E2's 399 small problems, goals `fluid` (today's, optima on
  record), `steps`, `waste`; per problem the three planners (share, share_look3, share_orders),
  exact search seeded with the cheapest (600 s) where no optimum is on record, and, where the
  optimum is proved and the best planner is > 2% above it, the flat-prior search with planner
  finishes (256 sims, 900 s; elsewhere the search can be at most 2% better, so it is not run).
  No network: step 1 only asks whether room is left. **Reading, fixed in advance, per goal, on
  its proved problems** (plan 2.0's thresholds): the search leaves room if after it the share of
  problems > 2% above the optimum is >= 1/4, or the mean gap is >= 5%; then step 2 trains a
  network on that goal and asks whether it closes the gap. No room under either new goal → the
  search over a planner suffices when the goal changes, and the network has no role there.
  Fewer than 20 proved problems for a goal → that goal is inconclusive. Reported, no bar: the
  planner's own gap per goal, and how many problems were proved.
- **D-58 (2026-11-04) Scale check: does the planner finish become too slow to search with?**
  (user, 2026-11-04; an experiment, Q-125 stays open). The second place a network could
  matter (D-57 tests the first): where each planner finish at a leaf costs so much time that
  the search affords only a few leaves, while a network costs the same at any size. On set D
  this was already partly true (E-51: the flat-prior search took a mean 247 s for 256 sims,
  about 1 s a leaf, so roughly 60 leaves by the race's 60 s) and the network still added
  nothing; so the bar sits well above that. **Step 1, timing only, no training, no
  network:** one `finish_from` per position, at the root and halfway along the root finish's
  own plan (the same finish the search calls), 10 problems per size: `val_s5_v2`'s many-target problems (inside SPEC 1.3's
  ranges), then probes outside them, the same s5 cells with 20 and 40 targets and demand up to
  8 (generator settings in the script; configs and 1.3 unchanged). One finish is capped at
  1800 s and recorded as over the cap, never dropped (rule 9). **Reading, fixed in advance:**
  the finish is unaffordable at a size if the median finish there (start and midpoint
  together; over the cap, or a midpoint skipped for it, counts as over) takes >= 10 s (then
  the race's 60 s holds at most 6 leaves). Script `scripts/scale_check.py`. No size reaches
  it → this second place is closed too: the planner finish stays affordable as far as we probe, and the network has no role on this problem type at these
  sizes. A size reaches it → step 2, only on the user's go-ahead: round 2's network (`net`
  and `zero`) against the flat prior at that size, D-43's race rule. The network was trained
  on s1-s5 sizes, so a loss there may be generalisation rather than the idea; reported as
  such. Reported, no bar: finish time against target count, demand and D.
- **D-59 (2026-11-04) Race at 40 targets (D-58 step 2; user: "Yes, build step 2").** E-53:
  one planner finish takes a median 26 s at 40 targets, so search with planner finishes gets
  about 2 leaves by 60 s. **Set T** (`search_check.py sets=T`): the scale check's 10 probes
  with 40 targets (`scale_check.problems("t40", 10, 0)`, the same problems as E-53). No
  planner records exist at this size, so the reference `planner` is the sharing pass from the
  empty chip, computed before the search's clock starts (on C and D it was the best of three
  planners). The env's `T_pad` is raised to 40 for these problems (a memory setting; the
  network is a set encoder and stores no padding). **Run** (coe9): round 2's V network
  (`outputs/expert/round2/copy_v/imitation.pt`), `net` and `zero` at 1, 16 and 256 sims,
  `uniform` at 256, 900 s cap. `zero` at 1 sim is the network alone, playing its top move: the
  cheapest use of a network at any size. **Reading, fixed in advance:** D-43's rule for each
  of the six network arms against `uniform` (at 10 s or 60 s, mean cost / planner >= 0.02
  below `uniform`'s, and cheaper on more problems than the reverse); **the network makes
  search faster at 40 targets** if any arm passes; otherwise no gain even where the planner
  is too slow. Six arms against one control: a single passing arm is reported with that
  caveat. The network never saw more than 10 targets, so a loss may be generalisation; and
  a `zero` plan must beat the planner's own cost, which the race gives every arm at t = 0.
  Smoke run (Mac, random-weight network, one problem, 16 sims, 180 s; not a result): `zero`
  scores about 40 leaves a second and plays 16 sims a move, but did not finish a plan in
  180 s; `uniform` scores 4 leaves in 120 s.
- **D-60 (2026-11-06) Finisher test for the other published methods (Q-132; user: "Yes,
  option 2"; an experiment, Q-125 stays open).** E-55: the search improves MRCM put at its
  leaves. Does that hold for most published heuristics? **Finishers:** DFM, FacDA, Generic and
  DFMM (single-target graph methods) finishing from the current chip (`GraphFinish` in
  `paper_finish.py`): the method's own graph for the target, computed once (it does not depend
  on the chip); a node whose composition is on chip with enough volume is taken from that
  droplet, with everything only it needed; the rest is built as `emit` builds it, through the
  sharing pass's builder (cost exact, final leftovers not charged). From an empty chip it is
  the method's own plan: same cost on all 128 method/problem pairs of `val_s1_v2` and
  `val_s2_v2` the methods take, and a legal finish from every prefix of that plan. Unlike
  MRCM, these methods never choose their graph around what is on chip, so the search can gain
  only by making one of the graph's nodes more cheaply than the method does. **Set F:** per
  method, the 13 `val_s1_v2` / `val_s2_v2` problems it takes on which it does best against our
  best planner (lowest method cost / planner), from the E-22 lit-bench records; the method's
  cost is the reference. **Run** (coe9): flat prior, 256 sims, 900 s cap, finishers `share` and
  the problem's own method (`search_check.py sets=F finishers=share,paper sims=256`).
  **Reading, fixed in advance:** per method, the search improves it if below it on >= 1/3 of
  its 13 (D-55's bar); **the search improves most published methods** if it improves >= 3 of
  these 4 (with MRCM, E-55, then >= 4 of the 7 we compare with); 1-2: some; 0: none of these.
  Not covered: e-MRCM on several targets (on one target it is MRCM; `MrcmFinish` follows its
  sharing rule) and NFSP (an ILP over 1:1 dilutions; finishing from a chip would change the
  method). Smoke run (Mac, 2 problems per method, 16 sims, 30 s, not a result): runs in about
  45 s; plumbing and reading work.
- **D-61 (2026-11-06) MRCM's tree as a fifth recipe in our planner (Q-133; user: "lets make
  our planner better and try to beat the methods that beat us", then "yea design and implement
  this experiment"; an experiment, Q-125 stays open).** Where published methods beat us: MRCM
  on single-target mixtures (s2, 13 of 40, 0.66 of our cost, E-29), and e-MRCM / NFSP on 13 of
  122 full-size problems (E-51). Our planner's single-target recipe is a fixed split tree; MRCM
  searches cost-weighted trees. **Change** (`share.share_plan(..., mrcm=True)`, variant
  `share_mrcm`): for each delivery group, besides direct reuse, one mix, chains and the split
  tree, MRCM's cheapest tree for the exact aim (1 or the most deliveries a droplet serves),
  with the pool's droplets offered as free children (e-MRCM's sharing, `mrcm_droplet`); the
  cheapest per delivery wins as before. MRCM's models are cached per run. Off by default: the
  plain pass, the search's finishes and every earlier result are unchanged. Generality is kept
  by design (a candidate that does not apply is skipped); whether it costs elsewhere is
  measured, since a cheaper-per-delivery choice can still be dearer over a whole plan.
  **Check** (`scripts/planner_check.py`): both planners on the six val sets (242) and
  `litbench_s2_v1` (100). **Reading, fixed in advance:** check: at or below MRCM on all 13 of
  set B (by construction on one target with demand 1: 13 of 13 on the Mac before the run, a
  miss is a bug); **(1) gain beyond MRCM's problems:** cheaper than `share` on >= 1/4 of s3-s5
  + held-out (162); **(2) keeps generality:** dearer than `share` on <= 5% of the 242 and mean
  ratio <= 1. Both → it joins the planner (user's go-ahead); (2) only → it joins as a fix for
  s2; (1) only → a separate variant; neither → drop it. Reported: per set and method, problems
  it beats `share` on and `share_mrcm` on; time. Mac check on B: same cost as MRCM on 13 of 13,
  0-15 s per problem (plain pass under 0.1 s).
- **D-62 (2026-11-06) Recipe choice: does lookahead fix the greedy losses of MRCM's recipe?
  (Q-134; user: "is this even a right way? ... we are now just making a combination of
  heuristics" → recipe choice over more recipes, then "proceed"; an experiment, Q-125 stays
  open).** Adding methods to the menu only to match them on their own problems would be a
  portfolio, not a result; what E-57 showed that is ours is the pass lifting a one-target
  method to s3-s5 (11%). Its one cost: dearer than the plain pass on 17 of 242, all with many
  targets, where the cheapest recipe per delivery leaves a worse pool. Choosing among 5-10
  recipes is a small decision, where search or a network might have a job. **First step,
  cheap:** the pass's existing lookahead (`lookahead=3`: each group's 3 cheapest recipes rolled
  out to the end) on `share_mrcm` (`share_mrcm_look3`), with `share_look3` as the fair control,
  all four planners on the 242 val problems (`planner_check.py sets=val planners=...`).
  **Reading, fixed in advance:** the greedy choice was the problem if `share_mrcm_look3` is
  dearer than `share` on <= 5% (12) with mean ratio <= 1: it joins the planner, and a faster
  chooser (search or a network) is the next question; otherwise not only the greedy choice:
  stop. Reported: against `share_look3`, how many of the 17 it fixes, time.
- **D-63 (2026-11-06) The stronger planner joins; does the search still beat it? (Q-135; user:
  "proceed" on adding it, then re-checking the search).** By D-62's rule (E-58) `share_mrcm_look3`
  becomes a fourth variant of the best planner (`headroom_share.py`, `lit_bench.py`,
  `search_check.py`, `planner_check.py`; records written before lack it and keep the old
  best). The search's leaves still use the plain pass (15x faster). Our main full-size result
  (E-36/E-39: the search 16% below the best planner on set C) was measured against the weaker
  planner. **Check, no new search:** E-39's race records against min(old best planner,
  `share_mrcm_look3` from E-58's records), per problem (`planner_check.py search=... look=...`).
  **Reading, fixed in advance:** the search (`uniform`) still earns its place if it is below the
  new planner on >= 1/3 of C (D-37's bar); otherwise the planner's greedy choices were most of
  what the search was fixing. Reported: per stage and arm, below / ratio against the old and the
  new planner. Code and notes as separate commits; an experiment, Q-125 stays open.
- **D-64 (2026-11-06) Search over the stronger planner (Q-136; user: "proceed" on option 1,
  search over the new planner first, then a faster recipe chooser).** E-59: the search is 3.7%
  below the new planner on set C, but its leaves were finished by the plain pass. Does a better
  finisher make the search add more, even though each finish is about 15x slower and far fewer
  leaves fit in 900 s? **Run:** `search_check.py sets=C finishers=strong` (flat prior, 256
  sims, 900 s cap as E-39; `strong` = `finish_from` with lookahead 3 and MRCM's tree, SPEC
  0.32), read with `planner_check.py search=<E-39 race>,<this> look=<E-58 records>`.
  **Reading, fixed in advance:** a stronger finisher makes the search add more if its mean
  cost / new planner is at least 0.02 below the plain-finish search's (0.963) and it is below
  the new planner on more problems (54); otherwise the search adds about as much whichever
  finisher, and its gain over our best planner is E-59's. Then (user's order) a faster recipe
  chooser. An experiment, Q-125 stays open.
  Mac trial (one problem per stage, 120 s cap, not a result): runs end to end; the strong
  finisher fits 35-60% of the plain finisher's leaves (75-1,323 vs 212-2,285), not 1/15, since
  finishes from later states are short; equal on C3 and C4, cheaper on C5 (338 vs 401).
- **D-65 (2026-11-07) Does the search need the planner's lookahead? (Q-137; user: "proceed").**
  E-60's strong finisher has two upgrades over the plain pass: MRCM's tree (most of the
  planner's gain, E-57: 0.893; 0.1 -> 0.6 s) and lookahead over 3 recipes (1.4% more, E-58:
  0.879; 0.6 -> 1.5 s). The search itself tries alternatives, so it may make the recipe choice
  that lookahead makes. **Run:** `search_check.py sets=C finishers=share_mrcm` (MRCM's tree,
  greedy recipes), else as D-64. **Reading, fixed in advance:** the search makes the recipe
  choice itself if its mean cost / new planner is at most 0.01 above the strong finisher's
  (E-60: 0.916): then the method is search over the greedy MRCM pass, and no faster chooser is
  needed; otherwise lookahead matters inside the search and a faster recipe chooser is next.
  (Correction to the 2026-11-06 framing: a chooser could at best save lookahead's 2.5x, not
  15x, which was against the plain pass.) An experiment, Q-125 stays open.

- **D-66 (2026-11-07) Do published methods still beat our method? (Q-138; user: "yes proceed").**
  After E-61 the method is search over the greedy MRCM pass; every comparison with the
  published methods so far was against an older version (left after E-58: FacDA 7, NFSP 4,
  DFMM 1 on val; DFMM's litbench_s2 wins not rechecked). **Set W:** every lit-bench problem
  (s1-s2 val, litbench_s1/s2/paper, and s3-s5 val from `runs/full`) where a published method
  is cheaper than the old best planner (154 s1-s2 problems locally, plus s3-s5 on coe9). Each
  first runs the new planner off the clock; where a method still wins, the search runs as E-61.
  **Run:** `search_check.py sets=W finishers=share_mrcm uniform=256 sims=256`. **Reading, fixed
  in advance:** on the problems the new planner leaves, the search at or below the best
  published method on all → no published method beats our method on these sets; on >= 2/3 →
  most closed, the rest listed; fewer → published methods keep real wins. Mac trial (5
  problems, 16 sims): the new planner closes 4, the search catches FacDA's on val_s1-007 (76 vs
  77). An experiment, Q-125 stays open.
- **D-67 (2026-11-07) Paper benchmark plan (user: "make a plan of how would we benchmark our
  method accurately across all stages, all papers and methods ... unbiased and true").**
  Development ends at E-63; results come only from fresh frozen test sets with the method
  frozen (`method-v1`), answer keys computed before our method runs, readings fixed in advance,
  every problem reported, each method also on its own metric, cost with time. Build order B1
  stage test sets, B2 the papers' own experiments, B3 DMFB sanity, B4 scaling, B5 assays.
  Plan and rules: `notes/benchmark_plan.md`. First decision: the headline time budget (Q-139).
- **D-68 (2026-11-07) B1 test sets: seeds and size fixed before drawing.** `test_s1_v1` ...
  `test_s5_v1` and `test_heldout_v1`, track2_v1's stage generators (as the val sets), 100
  problems each split evenly over the stage's cells, seeds 20261107 + stage index (s1 0 ... s5 4,
  held-out 5), excluding every problem in any set already in `benchmarks/`. Answer keys as the
  val sets ([lower bound, best of naive and split tree]); nothing of ours in them. Built by
  `make_benchmark.py test_s<k>_v1`. Never used to tune the method. Both time budgets are
  reported (60 s and 900 s, read from one run's trace; Q-139, the headline is Tom's call). The PPO agent is not a producer (user: "Leave it out").
- **D-69 (2026-11-07) B1 run and reading, fixed before it runs.** `scripts/bench.py` on the six
  test sets × 3 goals (fluid, steps, waste). Per problem and goal, in order: answer key from
  producers not ours (root bound, cheapest construction, exact search seeded with the
  construction, 60 s / 1M nodes, counted only if it proves the optimum); the seven published
  methods (once; each plan costed under every goal); our planner alone (4 variants); our method
  `method-v1` (flat-prior search, greedy MRCM finishes, 256 sims, 900 s; cost at 60 s and 900 s
  from its trace). PPO agent left out (user). **Reading, per published method under its own
  goal (DFM, Generic: steps; FacDA, MRCM, e-MRCM, NFSP: fluid; DFMM: waste) at 900 s, on the
  problems it accepts, paired per problem:** our method *beats* it if the 95% bootstrap interval
  of the mean cost ratio (ours / its) is below 1 and we lose on at most 10% of them; *loses* if
  the interval is above 1; otherwise *level*; fewer than 10 problems: too few. Reported, no bar:
  the same at 60 s and under the other goals; ours against the planner alone and against the
  bound / proved optimum per set and goal; coverage (problems each method accepts). Mac trial
  (1 problem per set, 15 s): runs end to end; on the held-out problem (5 targets, 13 droplets,
  M 10) `share_mrcm_look3` alone takes over 2 min, so planner time is reported, uncapped.
- **D-70 (2026-11-07) B2, the papers' own experiments: sets and reading fixed before building.**
  Read from the PDFs: NFSP's experiments (its Tables I and II) are on 1:1 chips (M = 2), so they
  move to B3 (DMFB, a sanity check, never a win; SPEC 8.4). B2 has two parts. **(a)
  `litbench_paper_v1`** as frozen (132 problems, written 131 at first: Poddar's x/64 at 4X and 8X with M 4 and 8, and
  the worked examples of FacDA, Generic, DFMM and MRCM), under all three goals. It was seen in
  development (E-29, E-62) and cannot be redrawn (the papers fix the problems), so it is labelled
  that way. **(b) `test_emrcm_v1`**, e-MRCM's protocol (TCAD 2020, Section VI): precision
  1/512, each target 4 units (4X), mixes of at most 8 units, demand 1, storage 32; reactants S,
  R1 ... R(N-2), B. One target: N = 2 all 511 targets; N = 3, 4, 5 512 random targets each.
  Many targets: 50 random sets per (N, T), N 2-5, T 2-5. 2,847 problems, seed 20261108, random
  targets drawn as `emrcm_table3.draw` (uniform cut points), a repeated problem redrawn. Our
  weights are per fluid kind (64/8/1), so every reagent costs 8 where e-MRCM's are geometric
  per reactant: every plan is graded under ours, and e-MRCM's printed mixes and waste (Table III)
  are shown next to e-MRCM (our reading) and ours, not graded (L-7: they do not reproduce).
  `test_emrcm_v1` runs under the fluid goal only (e-MRCM's family). **Reading:** D-69's rule,
  per set and per published method under its own goal at 900 s (60 s reported).
  NFSP is not run on `test_emrcm_v1` (its ILP times out at 1/512 and its experiments are B3's).
  Mac probe: `share_mrcm_look3` alone takes up to 6 min on N 5, T 5; time is reported. Mac
  trial (4 problems, 15 s, 8 sims): runs end to end; MRCM and e-MRCM decline N 5 ("search
  exceeded 2,000,000 candidates"), so coverage there is low.
- **D-71 (2026-11-08) B3, the 1:1 engine check (tier 2): set and checks fixed before building.**
  A test of the engine, never a win (SPEC 8.4). **`dmfb_sweep_v1`** as SPEC 8.4 defines it: every
  n/2^d for d = 4..8 (15 + 31 + 63 + 127 + 255 = 491 targets), one 1-unit droplet, tolerance 0,
  chip `dmfb_m2` at precision 2^d (so 2/32 at d = 5 is its own problem, as in the DMFB papers).
  Producers: bit scanning, NFSP (600 s per solve), the other published methods where they
  accept, our planner, our method, exact search (60 s); fluid goal (`costs/geometric`).
  **Checks (any failure is a bug to fix before the paper):** (1) every plan replays and
  validates, none below the bound or a proved optimum (runner); (2) bit scanning's mixes are
  d - tz(n), the textbook count; (3) NFSP is optimal in fluid cost among 1:1 graphs and its
  plans lie in our space, so no plan of ours uses less fluid cost (64 sample + buffer) than NFSP
  where NFSP solves, and no proved optimum costs more than NFSP. **Reported, not graded:** our
  method against bit scanning and NFSP. **NFSP's own tables are not rerun:** Table I is d = 10
  (our HiGHS model does not solve one target at d = 8 in 120 s on the Mac, L-8), and Table II
  does not give how its droplet counts are drawn and goes to 100 targets. What can be checked
  of Table I is its bit-scanning column, offline over all 1023 targets at d = 10: sample 5.00
  (paper 5.00), buffer 5.00 (4.01), waste 9.01 (8.01), mixes 9.01 (8.01). Sample matches; the
  other three are exactly one higher here on every average, a counting convention the paper
  does not state (likely the first S + B mix not counted), not an engine difference.
---

- **D-72 (2026-11-09) Pilot A: the search's leaf finisher picked by speed (Q-142, E-67).**
  User: "lets try A first and then we can think about alternate architectures". E-67: at N = 4-5
  the greedy MRCM finisher takes 9 s to 400 s a leaf, so v1's search finishes 2-105 leaves in
  900 s and adds almost nothing over the planner. **A** = v1 with one change: each finish
  with MRCM's tree is timed, and once one takes more than 2 s (`AUTO_LIMIT`; the root's, which
  fills MRCM's cache, more than 60 s, `AUTO_ROOT_LIMIT`) every later leaf uses the plain
  sharing pass (`search_check.AutoFinish`, `bench.py finisher=auto`). Otherwise A is v1.
  Mac timing on `val_emrcm_v1` (one problem each, root finish): MRCM N3-T1 37 s, N4-T1 42 s,
  N5-T1 73 s, N4-T3 301 s, N5-T3 378 s; the plain pass 0.01-1.2 s, the **same cost on all
  five**. A root-only switch would have moved N = 3 off MRCM too, hence the two limits. The
  planner stage and the final "cheaper of planner and search" are unchanged. Considered and
  set aside for now: dropping the 4 planner runs (the search alone lost to them on 27 of 100
  held-out, Q-140) and a search over the planner's decisions (target, recipe) instead of
  single moves (user: think about architectures after A).
  **Problems:** `val_emrcm_v1` (new development set, 120 problems: e-MRCM's protocol, seed
  20261109, N3-T1 20, N4-T1 30, N5-T1 30, N3-T3 / N4-T3 / N5-T3 10 each, N4-T5 / N5-T5 5 each,
  none in any frozen set) and `val_s3_v2` + `val_s4_v2` + `val_s5_v2` (stages 3-5, 120: A must
  not hurt where v1 works). B2's `test_emrcm_v1` is test data and is not used to tune A.
  **Runs:** `bench.py` fluid goal, v1 and A side by side, same machine, 900 s.
  **Pass bar, fixed in advance:** on `val_emrcm_v1` N = 4-5, A is cheaper than v1 on average
  (mean ratio A / v1 below 0.98 with its 95% CI below 1) and loses to DFMM on fewer problems;
  on the stage 3-5 sets A is level with v1 (mean A / v1 CI contains 1 or lies below it).
  **Pass:** A becomes method-v2 for the B1 / B2 rerun. **Fail:** report N = 4-5 as a limit
  of the method and go to the architecture question.

- **D-73 (2026-11-09) Trial v3: planner jumps in the search, to drop the 4 planner runs.**
  E-68: the search alone loses to the 4 runs on 8-27 of 100 s4 / s5 / held-out problems, where
  target order and later recipes decide; it spends its sims on single actions early in the
  plan. User asked for a middle ground between single actions and a search over the
  planner's decisions only ("not search planners move and also not tiny decisions"). **v3** =
  pilot A plus **jumps**: at every node, besides the env's single actions, the planner's 3
  cheapest next delivery groups for each open target (`share._options`), each one move that
  plays its run of actions (`search_check.PlannerJumps`; `SamplePrepEnv.step_action`).
  Jumps get half of each node's prior (flat over them), single actions the other half. Each
  leaf is still scored by finishing with the planner. The search keeps every single action,
  so nothing it can reach now is lost; the 4 runs are paths of jumps (run 3: the target
  order; runs 2 and 4: a recipe among the 3 cheapest). Risk: the sims spread over more moves.
  Fixed before any run: k = 3, share 0.5, `finisher=auto`, 900 s, 256 sims.
  **Run:** `bench.py ... finisher=auto jumps=3` on pilot A's sets (`val_emrcm_v1`, `val_s3_v2`
  to `val_s5_v2`), read against pilot A's v1 and A records. **v3's answer is the search alone**
  (its trace); the planner runs are computed only as the reference.
  **Pass bar, fixed in advance:** (1) v3's search alone is dearer than the best of the 4 runs
  on at most 2% of the problems; (2) v3's search alone against v1's method (cheaper of runs and
  search): mean ratio at most 1.00, 95% CI upper end below 1.01. **Both:** v3 without the
  planner runs is method-v2's candidate (one search, no best of 5). **(2) only:** keep the runs
  and the cheaper of the two. **Neither:** jumps do not pay; report and keep A.
  *Mac trial before the run (5 problems of val_s4_v2 / val_s5_v2, 60 s, with and without jumps),
  two fixes, both mechanics, the bar unchanged:* (a) jumps are computed when the search first
  comes back to a node, not for every leaf (most leaves are never revisited; the finisher's
  MRCM switch then runs before any jump picks a recipe); (b) a jump can finish the plan, and
  the search was committing to such finished moves and stopping early (val_s5-000: 463 vs
  338, run over in 14 of 30 s): with jumps on, the search commits to the busiest unfinished
  move. After both: same cost on 3 of 5, val_s5-000 339 vs 338, **val_s4-007 534 vs 271**
  (jumps dearer); more leaves with jumps on all 5. No gain seen at 60 s on these small
  problems (T 1-3, where E-68 finds the runs add nothing); the coe9 run decides.

- **D-74 (2026-11-10) Pilot A2: both finishers at once, no switch (E-69, Q-142).**
  E-69: pilot A wins big at N = 4-5 but its 2 s switch also fires on N = 3 and s3-s5, where
  MRCM's finish is better and fast on average; v1's time per leaf overlaps across groups (N3
  0.25-6.5 s, N4 0.86-630 s, s4 median 3 s, s5 up to 941 s), so **no time limit separates
  them**. User: "yea we can experiment with the new one now". **A2** = v1 with the leaf
  finisher `tiered` (`search_check.TieredFinish`): every leaf gets the plain sharing pass and,
  while greedy MRCM has used at most half the time since the search began, MRCM as well (the
  root always); the cheaper answer counts. Where MRCM is fast it checks most leaves (like
  v1), where it is slow a few (like A); nothing has to guess which kind of problem it is.
  *Mac trial (60 s, 5 problems) changed one thing:* a first version re-checked only leaves
  whose plain finish was within 5% of the best plain so far; on val_s5-000 that gave 401 vs
  v1's 338 (MRCM is cheap there but the plain pass ranked its best leaves badly). Without the
  margin: val_s5-000 338 (v1 338), val_emrcm-0000 175 (v1 177), val_emrcm-0020 766 (766),
  share 0.5 better than 0.8 (more leaves); val_emrcm-0080 (N3-T3) 354 vs v1's 330, not
  judged at 60 s (only the root's 35 s MRCM finish fits). Fixed for the coe9 run: share 0.5,
  900 s, 256 sims. Also user's framing for the paper (not a code change): the
  method is "build, then improve" (planner plan as the start, the search only improves it),
  not a best of 5.
  **Run:** `bench.py finisher=tiered` on pilot A's sets, read against E-69's v1 and A records
  (same machine, same 242 problems).
  **Pass bar, fixed in advance (D-72's, plus N3):** on `val_emrcm_v1` N = 4-5, A2 / v1 mean
  below 0.98 with CI below 1 and fewer DFMM losses than v1; on N = 3 and on each of s3, s4,
  s5, A2 / v1 level or better (CI of the mean contains 1 or lies below it). **Pass:** A2 is
  method-v2 for the B1 / B2 rerun. **Fail:** look at where it loses before any other change.

- **D-75 (2026-11-10) Pilot A3: one finisher per problem, switched on MRCM's average time
  (E-72, E-73, Q-142).** E-72: mixing the plain pass and MRCM in one tree loses v1's quality
  where MRCM is the better finisher; E-73 (offline, hindsight): choosing v1 or A2 per problem
  by v1's average seconds per leaf keeps the N 4-5 gain and is level elsewhere for X 10-20 s.
  User: "Yes, build A3". **A3** = v1 with the leaf finisher `switch`
  (`search_check.SwitchFinish`): greedy MRCM at every leaf until MRCM's leaf finishes (the
  root's left out, it fills the cache) average more than 20 s, counted over at least 3 leaves
  (so a single finish over 60 s switches at once); from then on A2's tiered finisher, keeping
  MRCM's cache. Fixed before the coe9 run: 20 s, 3 leaves, tier share 0.5, 900 s, 256 sims.
  X = 20 was picked on the val pilot records (E-73), so the pilot on the same problems checks
  that the early decision matches the hindsight one; the B1 / B2 rerun is the real test.
  **Run:** `bench.py finisher=switch` on pilot A's 242 problems, against E-69's v1 records.
  **Pass bar (D-74's):** N 4-5 A3 / v1 below 0.98 with CI below 1 and fewer DFMM losses; on N3,
  s3, s4, s5 level or better (CI contains 1 or lies below it). **Pass:** A3 is method-v2.
  *Mac trial (120 s, unloaded, 6 problems):* at 20 s nothing switched, also not N4-T1 (12
  leaves) and N5-T1 (7): unloaded, MRCM takes ~10 s a leaf there, against 24+ s on the loaded
  coe9 (E-69). Costs equal v1's (177, 330, 766, 1003, 271, 338). With a 5 s limit both switch
  (at leaf 3 and 2) and A2's path works: N4-T1 766 (4,409 leaves), **N5-T1 977 vs 1,003**.
  So the switch depends on the machine's speed and load, like the 900 s budget itself; the
  coe9 pilot keeps 20 s, the value E-73 found under coe9's load. A machine-free form (switch
  when MRCM's projected leaves in the budget fall below some count) is noted for method-v2.

- **D-76 (2026-11-11) The "unexpected moves" check (Q-127).** User: the method "still is
  feeling about best of 5", the planner cannot make AlphaGo-style unexpected intermediates,
  the search has no prior and its finisher is greedy: "how is everything adding up?". Whether
  the search's plans hold intermediates the planner never makes was queued since 2026-11-03
  and never measured. User: "proceed". **Check** (`scripts/novel_check.py`): per problem, the
  4 planner runs, the search's finisher alone from the empty chip, and method-v2's search
  (A3, `switch`, 900 s, 256 sims), plans kept and replayed. An **intermediate** is a droplet a
  mix makes and no output delivers; a search intermediate is **novel** if its exact
  composition is made by none of the 4 runs nor by the finisher alone (else the finisher, not
  the search, made it), and **reused** if a later mix takes from it; one feeding 2+ later mixes
  is counted apart (sharing). The reference the search must beat is the best of the 4 runs and
  the finisher alone. **Problems:** val s1-s5 v2 and `val_emrcm_v1` (322, development only).
  **Reading, fixed before the run:** the story holds if, on the problems where the search is
  cheaper than the reference, at least half hold a novel reused intermediate and that share is
  at least 20 points above the share on ties; otherwise the gains come from ordinary choices
  made better. *Mac smoke (20 s, 4-6 problems), mechanics only:* the finisher-alone control
  was added after the first try (on val_emrcm-0001 it took the novel count from 9 to 0 in one
  run); the finisher alone cost the same as the best run on all 4 problems where the search won.

- **D-77 (2026-11-11) Fair time for the search alone on s4-s5 (E-75, E-77).** User: drop the
  4 runs only if the search does not lose performance; find the root cause and fix it. E-77:
  the search alone loses to the runs on 10 of 82 val s4-s5 problems (0.7% / 2.7%), starved of
  leaves, against runs that took up to 15,223 s. User: "yea we can test it". **Run:** method-v2
  (A3, `finisher=switch`) with a 3,600 s search on `val_s4_v2` and `val_s5_v2` (82), fluid;
  the 4 runs are recomputed as the reference; the trace gives the search alone at 900 s too.
  **Bar, fixed before the run:** at 3,600 s the search alone is dearer than the best run on at
  most 2 of 82 problems. **Pass:** the losses were time; the search alone becomes the method
  candidate with the longer budget on big problems. **Fail:** the next lever is a faster
  finisher on many-target problems.
  *Same day, before the run:* coe9 is full (another user's GROMACS jobs, ~36 cores, running
  for 5-31 h), and a clock-bound search on a loaded machine is not a fair test. Run first on
  the 10 problems where A3's search lost (E-77), search only (A3's recorded best run as the
  reference; the runs are deterministic), 3 workers to fit the free cores, 3,600 s. The other
  72 already tie or beat the runs at 900 s. Bar unchanged in spirit: at most 2 of the 10 still
  dearer than the best run.

- **D-78 (2026-11-11) Search budgets in CPU time, not wall time.** coe9 is shared: on
  2026-11-11 another user's GROMACS jobs held ~37 of 40 cores (some 243 h of CPU), and every
  result so far is a search on a wall clock, so a busy machine gives the search fewer leaves
  and a worse plan, and "900 s on coe9" cannot be reproduced. User: "proceed" (instead of
  raising our priority over another user's jobs). **Change:** `search_check.CLOCK =
  time.process_time` for the search's deadline and trace, the finishers' timings (A, A2, A3's
  switch), and planner / published-method seconds in `bench.py` and `novel_check.py`; progress
  logs stay on the wall clock. Records from before SPEC 0.42 are wall time.
  *Mac check (val_s4-007, 20 s search, A3's finisher, 8 cores):* quiet: wall 674 leaves / 271,
  CPU 688 / 271 (20.2 s wall). With 24 busy processes: **wall 119 leaves, cost 350**; **CPU
  395 leaves, cost 271** (70.7 s wall). CPU time removes most of the load's effect, not all:
  shared caches make each CPU second worth less under load (395 vs 688 leaves), so runs should
  still use no more workers than free cores, and report the machine's load.

- **D-79 (2026-11-11) Method-v3: the search alone, built (not yet frozen).** E-75: the search
  alone carries every published-method verdict; E-78: its wins come with novel shared
  intermediates; the user found the "best of 5" weak ("take 5 heuristics ... take the min, it
  aint smth that great") but asked not to give up performance on s4-s5 (D-77 decides).
  User: "proceed ... start building". **Method-v3** (`bench.METHOD`): the flat-prior search
  alone, 256 sims, A3's `switch` finisher, CPU-time budget (D-78), and a **first plan**: the
  plain sharing pass from the empty chip before the root, so every problem has a plan at once
  (E-76: without the 4 runs, the root's MRCM finish left some s2-s3 problems without a plan
  for up to 300 s). The root's own finish still sets the score's scale, so the search itself
  is unchanged. The 4 runs stay in every record as baselines with their own times (so Q-144's
  serial-or-parallel question no longer applies to our method). Each record also holds the
  novel reused intermediates (E-78's test, against the 4 runs' plans and the root finish).
  `reuse=` takes the answer key (bound, exact search, the published methods already run) from
  earlier records, so the final runs compute only our method, the 4 runs and the 9 new
  published methods. Not frozen: the budget on big problems waits for D-77.
  *Mac trial (30 s, B1 answer keys reused, 3 problems):* test_s1-000 first plan 276 at 0.005 s,
  ours 80 (best run 145), 1 novel of 3; test_s3-000 first 1,237, ours 1,236 (= best run);
  test_s4-000 first plan at 3.1 s (the plain pass is seconds, not milliseconds, at T 7-10),
  ours 1,516 vs best run 1,328 at 30 s (the D-77 question).

- **D-80 (2026-11-11) Causal check of the novel intermediates (E-78).** E-78 shows the search's
  wins come with novel reused intermediates, but a different plan always has different
  droplets, so it does not show they cause the gain. User: "proceed" (Mac kept light: code and
  a 2-problem test only; the run goes to coe9). **Check** (`scripts/causal_check.py`), on E-78's
  winning problems with a novel intermediate (up to 10 per set, 4 runs under 120 s in total),
  method-v3's search at 300 s CPU: **(a)** is each novel intermediate outside every
  single-target recipe (each target planned alone on an empty chip, plain and with MRCM's
  trees)? **(b) ablation:** replay the search's plan to just before the move that makes it and
  finish with the search's own finisher (`before`), and through that move (`after`); the best
  single move's (before - after) over the gain on the reference (best of the 4 runs and the
  root finish), and the share from the first novel move on (all novel moves together).
  **Reading, fixed before the run:** the novel intermediates cause the gain if one novel move
  alone explains at least half the gain on at least half the problems, and most novel
  intermediates lie outside every single-target recipe.
  *Mac test (10 s, 2 problems):* val_s5-000: three novel moves, all outside the single-target
  recipes; finishing before the first costs 463 (the reference), after it 402, after the
  second 338 (the search's cost): one move explains 51% of the gain, the two together 100%.

- **D-81 (2026-11-12) Is the greedy leaf finisher the root cause of the s4-s5 losses (E-79)?**
  E-79: an hour does not fix 5 of A3's 10 losers, and 3 of them stop improving after the switch.
  The winning runs are mostly `share_mrcm_look3` (lookahead 3, E-77); the search finishes each
  leaf greedily. Guess: on long plans the tree picks only the first moves and the greedy finish
  does the rest. User: "Yes, build it". **Check** (`scripts/finisher_check.py`): run method-v3's
  search (900 s CPU) on the same 10, take its best plan, and finish the tree's part (the plan
  minus the finisher's tail) three ways: plain sharing pass, greedy MRCM, MRCM lookahead 3.
  **Reading, fixed before the run:** the greedy finisher is the root cause if the lookahead-3
  finish of the search's prefix is at most the best run on at least 8 of 10; otherwise the
  search's own moves are part of the problem. A pass points to a stronger finish on the final
  plan (or on the best leaves) as the fix.

- **D-82 (2026-11-12) Can the network narrow the search's choices on big problems (E-81)?**
  E-81: on s4-s5 the tree reaches only 0-2 moves, as each leaf needs a minutes-long finish and
  every step has dozens of legal moves. User: "do we reintroduce the network for this? just a
  thought", then "Build the check" (an experiment, not the Q-125 claim decision). The value
  head cannot rank siblings (E-46, E-47, E-50), so the narrower role tested is the policy head
  as a filter: the finisher still judges, the network only says which moves to try. **Check**
  (`scripts/prior_check.py`, round 2's network `copy_v`, offline, CPU): on val s3-s5, run
  method-v3's search (300 s CPU), keep plans that beat A3's best run, and rank each move the
  tree chose under the network among all legal moves (s3 as the contrast). **Reading, fixed
  before the run:** on s4-s5 the network can narrow the choices if the search's moves sit in
  its top 10% of legal moves at least half the time and in its top 5 on at least half the
  positions with 50+ legal moves; otherwise the network stays out of the method.

- **D-83 (2026-11-12) Method-v3 frozen (SPEC 0.44).** E-79 (an hour does not fix the s4-s5
  losses), E-81 (the cause is depth: the tree picks 0-2 moves of 22-174, the rest is one
  planner variant), E-82 (the network cannot narrow the moves). On s4-s5 every loss is to one
  of our own planner variants, not a published method (few apply there: E-51; every
  published-method verdict holds without the runs: E-75); the search still beats the best run
  on about 2 of 3 s4-s5 problems (E-78, E-82). User: "we can fix the method". **Method-v3 as
  built in D-79**, 900 s CPU on every set, no final lookahead finish (it would fix 2 of E-81's
  9, at up to 2,342 s more CPU after the budget; offered as a note, not part of the method).
  The 4 runs are reported as ablations of our own planner. Reported limit: on long plans the
  search is depth-limited and up to ~2% dearer than the best planner variant on a few
  problems. D-77 closed by E-79 and E-81. Next: the final runs B1-B3 with all published
  methods and `reuse=`.
- **D-84 (2026-11-12) Execution harness: classical first, scheduling is engineering (SPEC
  0.45).** Sample prep is closing (method-v3, D-83); the next stages are scheduling, placement,
  routing and washing, designed from the user's document "MEDA execution after the sample-prep
  DAG" (2026-11-10). Decided with the user: (1) **no RL scheduler by default.** Scheduling a
  DAG is classical resource-constrained scheduling (list scheduling, ILP, GA, storage-aware
  SRS/RMS; doc §4: learning it has low novelty); MTMD changes its inputs (storage, identical
  droplets, split timing, detector changeover), not the problem. (2) **Every stage: classical,
  measure the gap and where time goes, then search over the classical stage; learn only where
  search is too slow** (sample prep's lesson: E-36 to E-61, the network added nothing over
  search, E-39, E-54, E-82). The router is the likely place for learning (called thousands of
  times live, many droplets, contamination). (3) **The research question for the later stages
  is MTMD-specific:** do the savings from shared intermediates (E-78, E-80) survive execution,
  and if not, can planning that sees execution cost keep them (Q-145)? Alternatives: RL agent
  per stage (old plan, PROJECT_CONTEXT §5; rejected as default: no evidence it is needed),
  routing-based synthesis first (doc §5: needs a MEDA mixing model that does not exist).
  Built next: M10 (platform, operation graph, list scheduler, validator, ILP check), after the
  user reviews SPEC 14. Durations are placeholders (Q-146). Plan phase 8.

- **D-85 (2026-11-12) Scheduling gap: is list scheduling close enough to the optimum (plan
  8.2, Q-147)?** `scripts/schedule_gap.py`: the sharing pass's plans on `tiny_exact_v1` and
  `val_s1_v2` ... `val_s5_v2` (development sets), default platform with `changeover_ticks = 0`
  (the ILP has no changeover). Per plan: makespan of list scheduling under `critical_path` and
  `plan_order`, their better one, and the ILP optimum (60 s limit; a timeout is reported, not
  dropped). **Reading fixed in advance:** *scheduling is done* if the better list schedule
  averages <= 1.05 x the optimum and is within 10% on >= 90% of plans; then 8.3 runs with list
  scheduling. Otherwise the next step is a search over priorities (still no RL), judged the
  same way. Also reported: how often each priority is the better one (E-83 hinted plan order
  sometimes wins), ILP time, and per stage.

- **D-86 (2026-11-13) Does sharing cost run time on the chip (plan 8.3, Q-145)?**
  `scripts/sharing_time.py`: per problem of `test_s1_v1` ... `test_s5_v1`, `test_heldout_v1`,
  each producer's plan is turned into chip steps and scheduled (`meda.pipeline`, the better of
  the two list priorities, E-87), on the default platform and two variants (mix 4 ticks;
  detect 8 and changeover 4) so no verdict rests on one guessed duration. Producers: our
  method (method-v3 search, **60 s** CPU: the paper's short column, Q-139; 900 s is too long
  for the free cores), the plain sharing pass and `share_mrcm_look3` (our planner), the cheapest
  construction (naive or split tree: no droplet shared between targets; it always has a plan,
  while naive and most published heuristics decline many-target problems), and the fast published heuristics DFM, FacDA, Generic, DFMM,
  MRCM, e-MRCM. Per plan: makespan, `storage_ticks`, `storage_peak`, `detector_wait`, fluid
  cost (fluid goal), sharing count (12.1). **Reading fixed in advance**, per comparator, on
  the problems both solve, paired, default platform, stages 3-5 + held-out (many targets)
  and s1-s2 reported apart: makespan ratio ours / comparator, mean with 95% bootstrap CI.
  *Sharing costs time* if the mean is > 1.05 with the CI above 1.00; *no cost* if the CI lies
  within [0.95, 1.05]; *saves time* if the mean is < 0.95 with the CI below 1.00; otherwise
  *unclear*. Reported beside it: the fluid-cost ratio (what the time buys) and the
  `storage_ticks` ratio. The verdict counts as robust if both variants give the same one.
  First run on the Mac without our method (planner vs the rest), then the full run on coe9.
- **D-87 (2026-11-13) Pilot: leftover time on small problems (Q-148).** User, after E-85/E-86
  and an honest look at the gaps (s1 6.0% above proved optima, E-64; d 7-8 dilutions 0.7-5.3%
  above NFSP, E-86; NFSP only level on fluid, E-85): "lets try the cheap fix once". None of the
  earlier pilots (A, A2, A3, v3) aimed at these gaps. Cause guessed: method-v3 stops once 256
  sims per move have played the plan to its end, seconds into a 900 s budget (60 s = 900 s on
  every small set). **Fix:** when a pass ends early, search again from the root with 4x the
  sims, up to 4,096 (`search_check.Search.run(grow, max_sims)`, `bench.py grow=4
  max_sims=4096`); the cheapest plan of any pass counts, so it is never dearer, and the first
  pass is method-v3 itself (`ours.rounds`). **Pilot:** val s1-s3 v2, fluid, coe9 (4 free
  cores); never the test sets. `dmfb_sweep_v1` is every d 4-8 dyadic CF, so it has no val
  twin: the B3 rerun is a true test. **Bar (`scripts/grow_check.py`, fixed before the run):**
  joins the method if cheaper than pass 1 on at least 10% of the problems pooled, or a third of
  the mean gap to proved optima is closed; else dropped and method-v3 stays (D-83). If it
  joins: SPEC change, then B1 s1-s3, B2(a) and B3 rerun (small problems; B1 s4-s5 and B2(b)
  use the full budget already).
- **D-88 (2026-11-14) M11 design: the grid harness (SPEC 0.47, 14.6-14.10, plan 8.4).** After
  E-89 (sharing costs no schedule time but droplets wait 1.3-3.9x longer) and the user's points:
  a mixer count is a DMFB idea (on MEDA a mixer is any free patch of electrodes, so mixers,
  waiting droplets and paths share one area); travel time was zero; and scheduling runs once
  while routing runs again and again (doc §7). **Decisions:** (1) the grid replaces the mixer
  count: modules are placed anywhere free, and a full chip makes an op wait (area is the
  resource); (2) module-based mixing (doc §5's harness default), one 8 x 8 module size, products
  wait in place; (3) the M10 schedule is computed once and gives the order; the executor runs
  list scheduling on the grid and finds the real times with travel, space and routes, so a
  failed route is a wait and retry (the doc's loop 1) and never a broken promise; (4) classical
  router: prioritised space-time A* behind the doc's fixed contract, 8 directions, spacing in
  space and time as a mask, all-or-nothing per op; (5) out of M11: washing (M12), shape
  velocity, morphing, mixer size by volume, heaters, wear, split error. **Time base:** 1 tick =
  one move of one cell; M10 durations x 20 (40 cells travelled per mix); that ratio is unknown
  for MEDA (Q-149), so it is swept. **Measurement after the build (8.4, reading fixed now):** the
  E-89 producers and test sets run on the grid, on 30 x 30 and 60 x 60 and with 10, 40 and 160
  cells per mix. Per comparator, paired: (a) *runs*: the share of problems that finish without
  deadlock; sharing *costs feasibility* if ours finishes on at least 5 points fewer; (b) grid
  makespan ratio ours / comparator on problems both finish, read with D-86's rule; (c) beside
  it: `storage_cell_ticks` ratio and the travel overhead `makespan / schedule_makespan`. A
  verdict counts as robust if every grid variant where both finish on at least 90% gives the
  same one. Many targets and s1-s2 reported apart, as D-86.
  *Amended the same day, before any code, after the literature check (L-19):* chip size is a
  platform value, default 60 x 60, swept 30 / 60 / 100 with the smallest size that runs a plan
  reported; the unit-cell convention (one cell per volume unit); mixers from the published MEDA
  SAR library by volume (3 x 3 for <= 4 units, 4 x 4 for <= 8), not one 8 x 8 block; time in
  ticks of one 1 x 1 move with ops in library units x `unit_ticks`, swept so a 3 x 3 mix = 3, 15
  or 60 cells (replaces 10 / 40 / 160 cells per mix and the 30 x 30 / 60 x 60 grid above).
- **D-89 (2026-11-15) Routing direction and the routing gap first (SPEC 0.48, L-20).** After
  the literature map (L-20) and a talk-through of the pipeline with the user. **Direction
  (user):** routing is the next contribution; a MARL router (doc §8/§13: one shared network,
  MAPPO, CTDE) with the published shape-dependent velocity, morphing and splitting (L-20 B: Shiro
  2022 onward, Eenhakkattu Mana 2024, Li 2016/17), for many
  droplets at once; L-20 found no RL router with that physics (RL routers keep shapes fixed and
  every move equal; that physics is only in exact 1-2 droplet work). **Module- vs routing-based
  synthesis stays open** (doc §15 #1; it hinges on a MEDA mixing-during-transport model, #2);
  the router work is needed for both. **Order (each gives the next its input or a go/no-go):**
  (1) measure the routing gap; (2) shape physics in the grid model and the contract; (3) A*
  on that physics, checked against the Dijkstra router (Nakamura et al. 2026) on 1-2 droplets; (4) record
  router calls from executor runs as a benchmark; (5) a routing gym on the same physics code;
  (6) MARL. **Step 1 built:** `FreeRouter` (shortest paths on the empty chip, ignores other
  droplets and modules, never fails) and `trip_floor` in `run_metrics`; `grid_time.py free=1`.
  Routing gap per plan = (A* makespan - free makespan) / A* makespan, same placer and order.
  **Reading (fixed before the full run), 60 x 60, u5, all producers pooled, many targets and
  s1-s2 apart:** mean gap < 10%: routing conflicts are not where the 2.4-2.7x goes, so the
  router's claim is physics and per-call quality, not makespan; >= 25%: a better router is a
  makespan result; between: unclear, read by stage and chip size. Beside it: the free
  makespan / schedule (travel and placement that no router can remove) and the share of trip
  ticks spent on detours and waits inside paths.
- **D-90 (2026-11-15) Step 2, part 1: shape-dependent speed (SPEC 0.49, L-21).** The physics is
  the published model, not a calibrated one (L-21); its basis: Li et al.'s chip-validated
  size-to-speed model, and the Ritsumeikan group's rule built on it (time per move = volume /
  cells on the leading edge), used in ~10 papers. **Decisions:** (1) default `move_rule: extent`:
  a horizontal move takes the droplet's width in ticks, a vertical one its height; this changes
  a default physical assumption (M11 had one tick for every shape, kept as `uniform`); (2)
  diagonal = the longer side (`diagonal_rule: max`, Nakamura 2026 and the group's later papers:
  newest, closest to the force argument, and lets A* be checked against the Dijkstra router);
  width + height (`sum`, Shiro 2022) is a sweep; the user had no preference; (3) the step is
  split in two (user): part 1 = speed only; part 2 = shape change and split/merge as router
  actions; (4) a droplet holds its anchor until a move lands (spacing checked every tick).
  Found while building: the split exemption window (a piece may stay close to the droplet it
  left) counted cells as ticks, so a 3 x 3 droplet (3 ticks a move) stayed blocked by its own
  remainder and val_s1-004 deadlocked; the window is now those cells at the slowest move
  (SPEC 0.49). All 44 pipeline tests pass, the slow val sweep included.
  **Measure:** re-run E-93's routing-gap pilots with the new speed; same reading as D-89.
- **D-91 (2026-11-16) Headroom of shape actions before building them (D-90 part 2).** E-94: a
  better path-finder saves little, but travel now depends on shape. Before adding shape change
  and split/merge to the rules and to A*, measure what they could save at most: `FreeRouter`
  (no conflicts) may also **turn** (rotate, `morph_ticks` = the longer side, Nakamura 2026; arrive
  in its own shape) and **split** (into 1 x 1 pieces at the source, one tick a cell, merging at
  the goal; `ceil(log2 volume)` rounds of `split_ticks` each way). Each trip takes the fastest
  allowed option; optimistic (no space for pieces). `grid_time.py free=2` records
  `free_turn_makespan`, `free_split_makespan`. **Reading (fixed before the run), E-94's 12 big
  problems, 60 x 60 u5, all producers pooled:** headroom = (A* - free_split) / A* per plan, mean.
  >= 20%: part 2 is worth building and is the router's makespan claim; < 10%: shape actions are
  not where the time goes either, the weight moves to placement or routing-based mixing (Q-151);
  between: unclear, read by chip size and speed. Beside it: the share from turning alone and
  from conflicts alone (E-94's gap).
- **D-92 (2026-11-16) Step 2, part 2a: turning in the rules and in A* (SPEC 0.50).** Splitting
  waits for the supervisor talk (Q-153); turning is published, needed under every split option,
  and what the Dijkstra check (step 3) needs, so it goes first (user). **Decisions:** (1) a turn
  rotates h x w -> w x h at the same top-left anchor in `morph_ticks` = the longer side
  (Nakamura 2026: 2 for 2 x 1), only for droplets that are not square (2, 5-6 and 10 units
  under the default footprints); (2) mid-turn the droplet holds the turn box, the square of its
  longer side: covers both shapes, conservative by the corner cells, since no paper models the
  shapes in between; (3) it must arrive in its own shape, so placement, modules and the
  executor stay as they are (as D-91's headroom assumed); (4) default `turns: true` (changes a
  default physical assumption; `false` = 0.49). **Built:** `Body.shapes` / `RouteResult.shapes`
  (footprint per tick, empty if it never turns), A* over (anchor, orientation, tick) with the
  heuristic opening an anchor if either orientation fits (admissible), placement and the
  executor's look-ahead read footprints per tick, `validate_run` rule 1 checks turns (keeps
  the anchor, box for >= `morph_ticks`, lands turned, no move mid-turn, ends in own shape),
  `trip_floor` allows turns, `grid_time.py turns=0/1`. Found while building: the checker's
  shortcut that skips still pairs looked at anchors only, so a turn in place would have gone
  unchecked; it now compares footprints. Tests: 4 new (A* turns on a long sideways trip, 10
  ticks vs 12; does not turn when it does not pay; passes a one-cell gap only turned; checker
  rejects fast turns, moves mid-turn, ending turned, a square droplet turning). Smoke run on 9
  val plans (s1, s3, s5, 3 each, 60 x 60 u5): all validate; makespan same or shorter (up to
  7%: val_s3-002 834 -> 778), routing 1.3-1.9x slower.
  **Measure:** E-94's 12 big problems with turning A* (E-98: 5.3% shorter on 60 x 60 u5, 0.7%
  on 30 x 30 u5).
- **D-93 (2026-11-17) Turns and diagonals follow the Dijkstra paper (SPEC 0.51, E-99).** The
  check (plan 8.6 step 3) showed our A* optimal under our rules but three rules stricter than
  Nakamura et al. 2026 (E-99). The user chose to align with the paper (the supervisor's
  group's model): (1) a turn pivots about any of the droplet's four corners (was: the top-left
  only); (2) mid-turn it holds its old footprint and lands, like a move (was: the 2 x 2 turn
  box, which the paper does not have and which blocked Exp. 3); (3) no diagonal move from
  where a dead cell lies next to the droplet in a cardinal direction (the paper's condition 9;
  was: only a dead cell in the move's way). No options kept for the old rules: they were ours,
  not published. Splitting stays out (Q-153). Tests: `tests/pipeline/nakamura_reference.py`
  (the paper's graph, written from the paper, with optional 2 -> 1 + 1 split) and three tests
  in `test_grid.py` (five paper chips, 40 random chips, the checker's pivot and diagonal rules).

- **D-94 (2026-11-17) Check the novel intermediates against the 16 published methods
  (`scripts/published_novel_check.py`, commit `d5bfc8e`, E-100).** E-78/E-80 called an
  intermediate novel against our own planner runs and single-target recipes only; for the doc
  to Tom the claim needs "no published method makes them". Every published method runs on each
  problem with a novel intermediate, whole and on each target alone (demand 1); a composition
  counts as made if any `Mix` in the method's plan produces it. Bar fixed before the run (not
  approved by the user): >= 90% of the wins' novel intermediates stay novel and >= 90% of the
  wins keep one. (Written as "D-93" in the script and its first run log; renamed because D-93
  was taken the same day.)
- **D-95 (2026-11-17) Electrode degradation joins the MARL scope (Q-155).** User's call: model
  degradation in the routing gym. It is the setting where the published RL routers beat the
  offline router (L-20 A); on a healthy chip our routing gap is small (E-93: 1.5% on 60 x 60
  u5). Model candidate: Elfar et al., TCAD 41(8) 2022 ("Formal synthesis of adaptive droplet
  routing for MEDA"), fitted on fabricated PCB prototypes (R^2adj > 0.94): relative EWOD force
  of a microelectrode after n actuations F = tau^(2n/c), degradation D = tau^(n/c), sensed health
  H = 2^b * D (b-bit sensor); a move in direction d succeeds with probability mean F over its
  frontier set (the cells pulling that way), else the droplet stays; c ~ U(200, 500), tau ~
  U(0.5, 0.9), optional faulty cells (uniform or 2 x 2 clusters). Liang et al. ICML 2021 use a
  cruder tau^floor(n/50), tau in [0.6, 1). Plan: healthy chip stays the default (configs/chip);
  degradation is an option of the gym (8.6 step 5); the fair baseline is A* that replans after a
  failed move. Which paper the user means is still to confirm.
- **D-96 (2026-11-17) Order check: does the sharing pass need all its target orders? (Q-156;
  user: "Yes, build it").** The pass runs once per distinct target order (given, dearest first,
  cheapest first, nearest neighbour; `share.orders`) and keeps the cheapest, and the search's
  finisher calls it at every leaf. Never measured which order wins (E-28 only added 32 random
  orders). Distinct orders per val problem (counted, no planning): s1-s3 always 1 (one
  target); s4 2 on 21, 3 on 8, 4 on 11 of 40; s5 1 on 24, 2-4 on 18 of 42; `val_emrcm_v1` 1 on
  80, 2-4 on 40 of 120. So fewer orders can speed up only multi-target problems, at most
  about 3x, which is where the search runs short of time (E-81). Also found in the code:
  `finish_from` drops finished targets from each order but does not drop orders that become
  equal, so mid-plan it can rerun the same order (same answer, wasted time). **Check**
  (`scripts/order_check.py`, `share.named_orders`; val only, the test sets stay untouched): on
  every val s4, s5 and `val_emrcm_v1` problem with >= 2 orders, a 60 s flat-prior search
  (plain pass at its leaves, 32 sims) records the states it finishes from; the root, up to 19
  more leaves (evenly spaced) and 10 cuts along its best plan (deep states a 900 s search
  reaches) are finished once per order, plain pass and (coe9) greedy MRCM with its cache
  filled by the root. **Part 1:** share of finish time spent on repeated orders. **Part 2,
  reading fixed in advance:** fewer orders are worth a search pilot if a set of at most 2
  rules is cheapest-or-tied on >= 95% of the finishes with a choice (>= 2 distinct open
  orders) and its mean excess over the cheapest is < 0.5%, on root, leaf and cut finishes,
  plain and MRCM; otherwise every order earns its place. The best set is picked on the same
  data it is judged on (10 sets of 1-2 rules; small bias, said so). Method-v3 is frozen and
  the final runs are done (D-83): a pass leads to a pilot (a possible method-v4, which would
  need the finals rerun), not to a change of method-v3.
  *Mac trial (2 problems per set, 20 s search, 8 states, 6 cuts; not a result):* repeats
  1.3% of finish time; no single order wins (cheapest-or-tied on leaves: given 17, dear 11,
  cheap 24, near 11 of 34); best 2 rules (dear + cheap) 88-100% depending on the scope.
- **D-98 (2026-11-18) Justification sweeps: every choice of method-v3 gets a reason (Q-158 to
  Q-160; user: "we need to justify everything we did", "lets start running these ablations").**
  `notes/justification_audit.md` lists 62 decisions (search, finisher, planner, engine,
  evaluation) with their evidence: 25 justified, 18 partly, 17 never measured, plus one check
  and one argument still to write. Missing evidence is grouped into runs J0-J9 (Part 2 there). Rules: dev sets only (the
  test sets stay untouched); method-v3 stays frozen (D-83), so a better setting is reported as
  sensitivity and a change of method is the user's call. **Subset, fixed before any run:**
  `notes/ablation/subset_v1.json`, 110 problems (val s1 10, s2 10, s3 20, s4 20, s5 20, `_v2`;
  `val_emrcm_v1` 30), seed 20261118, spread evenly over each set's cells, fluid goal.
  **Runner:** `scripts/ablation.py` (imports `search_check`; variants are a subclass of its
  `Search` or a module setting, so the method's code is unchanged); records the moves the tree
  committed (`depth`, E-81). **J1, the noise floor:** method-v3 three times and with random
  tie-breaking under seeds 1 and 2. **J2:** sims per move {16, 64, 256, 1024} x C_PUCT {0.5,
  1.5, 4}. **Reading, fixed in advance:** per config, paired cost ratio to method-v3 (repeat
  0), mean and 95% bootstrap CI; the noise band is the largest |mean ratio - 1| of J1's other
  runs per group (s1-s2, s3, s4-s5, emrcm); level = CI contains 1 or mean inside the band,
  else better / worse; a value is justified when its neighbours on each side are level or
  worse. *Mac trial (1 problem per set, 5 s, 3 configs; not a result):* runs end to end;
  seed 1 is cheaper on 2 of 6 (0.15-0.3%), so tie order alone moves results a little.
- **D-101 (2026-11-19) Every number gets a convergence curve, not a neighbour check (user:
  "I cannot prove a number to be optimal ... I need to show convergence, that either the
  results saturate after a particular limit"; "why only 4 orders, not 5 or 6", "why 3-step
  lookahead, not 10", "why 256 simulations").** D-98's sweeps checked one value on each side of
  each number; they cannot show saturation. Now each number is swept well past its value
  (`notes/justification_audit.md`, "Every number and the curve that justifies it"): chain depth
  1-6, blend partners 0-12 and all, lookahead k 1-10, extra steps 1-8, search budgets x0.25-16,
  the recipes added one at a time (`scripts/justify_planner.py`); target orders from 1 rule to
  every order of the problem (`orders=1`: each problem planned once per order, all
  permutations when at most 24, else 32 random); simulations per move 8-2048 and C_PUCT
  0.25-8 (`scripts/ablation.py runs=J2`, two one-factor curves at method-v3's other value).
  Where a curve has a natural end it is reached and counted: lookahead k at or above the
  candidates per delivery group is exhaustive, blend partners at or above the idle droplets
  take every one, every order of a problem with <= 4 targets includes the best order.
  **Reading, fixed in advance:** per curve, base and group, the mean of cost / the per-problem
  best over the curve's values (problems every value finished), and the median time over the
  base's. Saturation point = the smallest value from which no larger value is more than 0.5%
  cheaper (a larger, dearer value does not stop it: the greedy pass is not monotone). A number
  is justified if it is at or past its saturation point; below it, the curve states the gain
  left and its time cost. For sims and C_PUCT (fixed 900 s budget, more is not always better)
  the reading is the plateau: values within 0.5% of the best, with the moves committed. Not
  provable: a 6th recipe (no list of candidates to sweep); argued from E-17, E-57.
  *Mac trials (2-4 problems, not results):* chain depth saturates at 3 (4 and 5 equal, 6 dearer,
  8-290x the time); lookahead saturates at k = 1 (k = 2 is 0.16% cheaper, under the 0.5% line); the 4 order rules often give only 2 distinct
  orders, and on val_s4-001 a random third order is 4.2% cheaper than every rule.

- **D-102 (2026-12-04) Routing physics settled: splitting 2 -> 1 + 1 only, chip sizes, Elfar
  degradation (Q-153, Q-155; user: "ya we do this").** (a) Splitting is option B of Q-153: a
  droplet may split only as the Dijkstra paper does, into two equal halves, once on the way,
  merging at the goal; no repeated halving (A) or splits into any sizes (C). Reasons: it is the
  published model we already match (E-99, D-93); it gives most of the gain there (20-50%
  faster on the paper's chips); equal halves are the accurate split on MEDA, and repeated or
  unequal splits add volume error; one droplet becomes at most two agents for MARL. A stays a
  possible ablation if B's gain turns out small. The pieces' gap is the existing split window
  (14.10). (b) Chip size: 60 x 60 stays the default, the 30-100 sweep is the scaling study; 60 x 30
  joins if that is the real MEDA prototype's size (to check in the literature). (c) Degradation
  model: Elfar et al., TCAD 41(8) 2022 (force tau^(2n/c), move success = mean force over the
  frontier set, b-bit health sensing), fitted on fabricated chips; Liang et al. ICML 2021's
  tau^floor(n/50) is not used. Decided by the user before the supervisor talk; Tom is asked
  only whether he objects. Next: plan 8.6 part 2b (the split in router, executor and checker),
  then the gym (step 5).

- **D-103 (2026-12-04) Paper setup: LaTeX in the repo under `paper/`, IEEEtran journal mode,
  built locally with Tectonic.** Alt: Overleaf (git sync is a paid feature; slower loop),
  a full MacTeX install (not needed). Why: the user asks for each edit in chat, the assistant
  edits the `.tex` and rebuilds, and the user views the PDF in Skim (reloads on file change),
  which works like Overleaf's preview. Target venue TCAD (user, not final: direct submission or
  the ESWEEK journal track is still open). Rules: figures and tables are generated by
  `paper/scripts/` from run folders, never by hand; every number in the text comes from a
  generated table or carries a comment naming its E-/D- ID here. Fonts: TeX Gyre Termes with
  newtxmath (Times, as IEEE prints; IEEEtran's default Times does not load under XeTeX).
  Evidence: `paper/main.tex`, `paper/Makefile`, `paper/README.md`.

- **D-104 (2026-12-05) First manuscript draft (Codex), revised by Claude against the log.** The
  user had Codex write a full draft in `paper/` (9 pages, 10 sections, Fig. 1 recipes, Fig. 2
  sweeps, Tables I-IV from `paper/scripts/exhibits.py` and `paper/data/b1-summary.txt`).
  Claude spot-checked every table and the key text numbers against E-78, E-80, E-85, E-91,
  E-96, E-100, E-108 and the test-set files: all match. Revision: abstract rewritten around the
  gap (no MEDA method with demand for several multireagent targets under a storage bound);
  contributions list and the RL-to-search story added to the introduction; Algorithm 1 (search
  with planner completions); the development path (E-22 PPO with imitation warm start, E-36
  expert iteration: network alone 51 of 99 with a plan, learned vs uniform prior 85 vs 83 of 99)
  opens Section VIII; Discussion gains "Do the savings survive execution?" (E-92) and "Search
  time" (E-63, E-101); a visible TODO for the workstation's CPU. Framing used: Q-125's option A
  (method and frontier) with B (novel shared intermediates) as the mechanism, C as a section;
  **Q-125 stays open until the user confirms it.**

- **D-105 (2026-12-07) The claim: tree search over our planner; RL is a negative result (user,
  closes Q-125).** User: "I am completely going off claiming anything about reinforcement
  learning here. And our final method is obviously now tree search over our custom made
  planner. RL will just appear in the report or the presentation as a complete detailed section
  of what we tried and why did it even fail." So: the method is MCTS (uniform prior) with
  storage-aware sharing-planner completions (method-v3, D-83); reused intermediates are the
  mechanism (E-78, E-80, E-100); RL and learned guidance get their own section reporting why
  they failed (E-22, E-36, E-46, E-49, E-82). Nothing in the paper, report or slides claims an
  RL method or a gain from learning. Alt: "search over a planner, with learning where it is
  weak" (Q-125's original wording), dropped because no learned component helped under matched
  compute. Codex had already marked Q-125 closed on 2026-12-06 (E-124) without a decision entry;
  this entry is the user's confirmation. Applies to the TCAD draft and the end-sem report (D-106).

- **D-106 (2026-12-07) End-sem B.Tech. Project-I report and slides: scope (user).** Evaluation
  2026-12-10; 15–20 page report, 10–15 slides for 10 minutes. **No routing:** routing appears
  only as one future-work line; the execution and routing results (E-92, E-122–E-125) and the
  sourcebook's sections 6.9 and 8.9 are left out. **Hardware:** name only the RTX A5000
  workstation. Raw material: `notes/end_sem_report_sourcebook.md` (Codex, 2026-12-06), audited
  2026-12-07 against this log and the data files and revised by Claude the same day (claim,
  scope, corrections in its section 17). Workflow (user): Codex drafts the report and slides,
  Claude reviews and has the final say. The 18 November progress report for Tom is copied to
  `notes/report_sources/progress_2026-11-18.md` as reusable material. Found in the audit:
  `test_s5-096`, the progress report's "hard example", is a loss (search 5,351 vs best planner
  3,909, `paper/data/joint-mixtures.csv`); all four planner variants give 734 on
  val_emrcm-0007 (re-run on current code).

- **D-107 (2026-12-07) The planner and the search are one method; published methods are the
  competition (user).** User: "The planner is also mine, and we are searching on top of my
  method only. And there doesn't exist any published baselines for that. So basically, I don't
  want my two methods to be competing to each other." So the report and slides lead with the
  published comparisons (E-85, E-91, E-96, E-108) and show the planner comparison as what the
  search adds on top of the planner (E-91: 0.868–0.975 by set). Facts kept: the search starts
  from the plain sharing pass's plan (D-79), so it always has a plan and never ends above it;
  the table's reference is the cheapest of four planner variants run separately, which can end
  below the search on the largest problems (15 combined cases on par, E-124; `test_s5-096`
  3,909 vs 5,351, used for scale only). No win/loss counts between the two in the abstract,
  headline or slides. Applies to the end-sem report (D-106); the paper's framing is to be
  checked against it later.

- **D-108 (2026-12-07) End-sem report written in LaTeX under `report/` (user).** Alt: an MCP
  doc (Codex cannot read claude.ai docs; adds a sync layer), Word. Why: same Tectonic and Skim
  loop as the paper (D-103); figures, generated tables and `refs.bib` are used from `paper/`
  without copies, so numbers stay in step. Workflow: Codex drafts one chapter at a time from
  `notes/end_sem_report_sourcebook.md`; Claude reviews against the log and data, edits
  directly and records each review in `report/REVIEW.md`; one writer at a time. Slides later,
  from the finished report (user). Evidence: `report/README.md`, `report/main.tex`.

- **D-109 (2026-12-08) End-sem slides in Beamer under `slides/` (user).** Alt: Canva through
  an MCP (no text diff to review, two agents would overwrite each other, figures copied by
  hand), a generated PowerPoint (hand edits lost on regeneration). Why: same Tectonic loop and
  review workflow as the report (D-108): Codex drafts one section at a time from the finished
  report, Claude reviews against the log and records it in `slides/REVIEW.md`, the user edits
  wording. Figures come from `report/figs/` and `paper/figs/` without copies. Rules: D-105 to
  D-107, intuition first, visual first with overlays, speaker notes in `\note{}`. Evidence:
  `slides/README.md`, `slides/main.tex` (metropolis, 16:9).
  Amended the same day (user): the talk is **10 minutes** plus Q&A, so 11 main slides; numbers
  appear only in the Results part and no formula on any main slide; every other slide is
  diagrams and the build-up of ideas. Numbers, formulas and tables move to backup slides.
  Amended again the same day (user): Codex's first draft showed bare figures and two-word tiles
  with the explanation only in the notes. The deck now follows the mid-sem deck's flow and
  design (summary slide, history timeline, worked example, gap, method build-up, results,
  conclusion; kicker + sentence title, explanation cards, takeaway bar, navy/teal/coral
  palette, notes as WHAT TO SAY / IF ASKED), with more content: 17 main slides, explanation
  on every slide. Evidence: `slides/README.md` (design system and slide-by-slide plan).
  Then (user): the talk may run to about 15 minutes; time is not to limit the explanation, so
  the 17 slides stay and nothing is cut to save time.
  Amended again the same day (user): numbers from the report and the progress report may be
  used on any slide where they build intuition, not only in Results; backup Q&A slides are
  removed and their content moves into the main slides and their notes. The user found the flow
  thin next to the mid-sem deck. Claude proposed slide plan v3 (`slides/README.md`): 33 content
  slides; a method-at-a-glance diagram; a growing search tree; a forest plot of the 16
  published methods; the optimum gaps; ablations; the learning roles with their numbers.
  Trimmed the same day (user: about 15 minutes) to 21 content slides by merging; merged-out
  details go into the slides' notes. The user kept three merged-out points on the slides
  (storage makes order matter; a one-line DMFB vs MEDA contrast; illegal moves are never
  offered) and dropped the time curve. Approved by the user the same day; speaker-note content
  per slide to be planned later.

- **D-110 (2026-12-19) Sample preparation without the chip: storage and step limits become
  optional (post-review redesign, plan 9.1; SPEC 0.61).** The 2026-12-10 review: the storage
  limit and the order of steps belong to scheduling, and storage needs and mixing area should
  be derived from the plan. Decision: `ChipLimits.storage_capacity` and `Instance.step_limit`
  may be None, meaning no limit. Then no mix is refused for room; `Discard` is not a legal
  action (it only sends a leftover to waste earlier, at the same cost, so it never makes a plan
  cheaper, and dropping it shrinks every search); actions close only when all demand is met;
  a DAG's `step` is only construction order and the validator skips STORAGE.
  `Instance.without_execution_limits()` gives the chip-free problem from any benchmark file.
  Alternatives: delete the limits (`storage_capacity` is used in 53 files, `step_limit` in 41;
  the constrained setting is the baseline for later replanning, and old results must still
  reproduce); rename `ChipLimits` to a mixing model now (cosmetic, over 70 files; deferred to
  after the paper's results); keep Discard as a legal no-op (a wider search for nothing). No
  default changes: every chip config and benchmark keeps its limits, and the RL env refuses a
  limit-free instance (it needs N_pad and truncation). M stays an input, part of the mixing
  model, never chosen by the algorithm (proposal to the supervisor, 2026-12-16; to confirm).
  Worked example (7/100 sample, M = 5, one unit, geometric weights): the 5-mix plan 1/2, 1/10,
  3/10, 7/50, 7/100 costs 81 (1 S, 6 B, 5 mixes, waste 6) and replays and validates chip-free
  (`tests/core/test_rules.py::test_seven_hundredths_without_limits`); after its last mix three
  droplets wait, so with S = 2 it needs a discard first. Scratch run (not in the repo; 9.3
  reproduces it): exact search proves 81 at S = 2 in about 5 s; at S >= 3 it times out after
  25 s at the incumbent 216, which is also the greedy planner's cost; root lower bound 67. So
  chip-free optima will be harder to certify (Q-167). Evidence: branch
  `stage-a/optional-limits` on 95ace02, SPEC 0.61; tests in `tests/core/`,
  `tests/solvers/test_share.py`, `test_tree.py`, `tests/envs/test_env.py`,
  `tests/pipeline/test_schedule.py`. Full suite on the cloud copy (Python 3.13, 4 CPUs,
  pytest-xdist): 1,173 pass and the same 3 fail as on 95ace02 itself. Two only fail under xdist
  (`test_fit_check`, `test_gain_check` end-to-end: multiprocessing cannot pickle
  `imitation_check.SearchTargets`; both pass run alone); `test_tvoda::test_fig_9_no_worse_than_the_paper`
  fails on 95ace02 too (drawn units (10, 7), the test expects (9, 8)), not touched here.
  Correction the same day: the two pickling failures are not specific to xdist. A full serial
  run on 95ace02 fails the same 3 (1,131 pass, 13.7 min); the two pass only when their files
  run alone. The final Stage A commit `f847250` gives the same 3 failures, 1,222 pass.

- **D-111 (2026-12-19) Our method as a library solver (plan 9.2; SPEC 0.62).** method-v3
  (D-79, D-83) moves out of `scripts/search_check.py`, where it ran through the RL environment
  (observations padded to the storage limit, so it could not search a chip-free problem), into
  `meda.solvers.search.SearchSolver` on `core.rules` directly. Kept exactly: flat-prior PUCT,
  C_PUCT 1.5, 256 simulations per move, the tree kept across moves, ties to the first candidate,
  value `max(-1, (c0 - total) / c0)` with `c0` the root's own finish, an unvisited child valued
  at its parent's value, the `switch` leaf finisher (D-75: greedy MRCM until MRCM's leaf
  finishes average over 20 s across at least 3 leaves, then the tiered finisher with share 0.5),
  the first plan (D-79) and the 900 s CPU cap (process time, D-78). Left out: the options
  experiments rejected (network prior or value, expert iteration, planner jumps, extra passes,
  the other finishers; D-105). The old script and every stored result stay unchanged.
  New, because the step limit is gone: without one the search could always mix again (a buffer
  dilution never runs out), so the solver caps plan length itself, a solver setting and not a
  problem rule: `max_plan_length`, default 4 x the first plan's length. A node at the cap that
  has not met all demand is a dead end for the search, a finish that would pass it is not an
  answer, and `cap_hits` counts both, so RE2 shows whether it binds. Why 4 x: on the RE1 sets
  the old step limits were 2.0 to 9.1 times the planner's plan length (median 3.2, 282
  problems), so the cap is looser than the old limit on most problems and tighter on some.
  Alternatives: a fixed number (does not scale with the problem), the old step limit (a chip
  rule the redesign removes), no cap (unbounded depth). Also new: `mrcm=False` puts the plain
  sharing pass at every leaf, only for RE3's ablation (not method-v3); `solve` reports wall
  time in `SolveResult.wall_time` while the budget stays CPU time. Pass bar fixed in advance
  (plan 9.2): under the old limits, with a fixed number of simulations and the switch pinned,
  the same plan, cost, finish tail, leaves, trace costs and root finish as the old script on
  20 validation problems (`scripts/search_equivalence.py`). Tests:
  `tests/solvers/test_search.py` (14), including 7/100 at M = 5 (with and without the limits,
  81 <= cost < 216, the planner's first plan) and the old script's plan on val_s4_v2's first
  problem at 4 simulations. Amended the same day after a code review of the stack: if the
  sharing pass finds no plan from the empty chip, the cap is sized from the cheapest
  construction instead (before, a chip-free run stopped with an error there, which would have
  ended an experiment mid-set); with neither, it still raises, naming the instance. The cap
  only exists without a step limit, so runs under the limits are unchanged (one more test).
  Does 4 x cost quality? Chip-free, 8 simulations per move, switch pinned, on val_s5-000..002,
  val_s3-001 and val_s4-000: the same plan cost at 4 x and at 10 x the first plan's length on
  all 5 (the best plans had 3 to 9 actions); the cap bound on every problem at both settings
  (the search tries long useless paths), and 10 x played 2.5 times as many leaves for nothing.

- **D-112 (2026-12-19) The graph report: what a finished plan needs from a chip (Stage B,
  plan 9.4; SPEC 0.64).** The review asked that storage needs and mixing area be derived from
  the plan, not imposed on it. `meda.analysis.graph_report` reads a validated graph and never
  changes it: structure (depth, intermediates, fan-out, sharing, mix sizes), the mixer module
  each mix needs from the grid platform's library (up to 4 units 3 x 3, 5-8 units 4 x 4, 9-10
  units 4 x 5, the last extrapolated; placeholders) with the peak mixer area at full speed,
  and four storage numbers, kept apart because they answer different questions (the
  teammate's review, 2026-12-13): (1) inventory peak in the plan's own order, leftovers kept,
  only to compare with the old numbers such as the "57" trace statistic; (2) live peak in that
  order, useful products only; (3) the minimum live peak over every one-at-a-time order, the
  storage a sequential chip needs at least; (4) at full speed (every mix as early as it can):
  peak waiting products, their peak volume and the total waiting time. One rule for all: a
  product counts from the moment it is made until its last useful draw; a leftover goes to
  waste right after that draw. Alternatives: counting from the mix's start (12.1's
  `peak_droplets` does; it mixes mixer occupancy with storage), counting leftovers until the
  end (that is number 1, kept only for comparison), a fixed order instead of the minimum (it
  measures the plan's order, not the graph). Number 3 is exact by a minimax search over the
  sets of mixes done (outputs taken as soon as possible, which never raises a count); past
  500,000 sets it falls back to the better of the construction order and a greedy order,
  marked as an upper bound. The smallest chip a graph fits on needs placement: Stage C1.
  Checks (`tests/analysis/test_graph_report.py`, numbers worked by hand): 7/100 at M = 5
  (the 81 plan: depth 5, 4 intermediates, modules 3 x 3 three times and 4 x 4 twice, makespan
  6, inventory 3, live 2, minimum 2, full speed peak 1 of volume 4, waiting 2); two
  interleaved chains (1/8 and 7/8 at M = 2) whose order matters (inventory 6, live 2, minimum
  1); the exact search equals brute force over all orders on 24 random graphs of up to 10
  mixes, with inventory >= live >= minimum on each.

- **D-113 (2026-12-20) The Stage A runner after the teammate's review (plan 9.5; SPEC 0.66).**
  The teammate's review of PR #5 at `3cb4a4d` (handoff PDF, 2026-12-20) found four weak spots in
  `scripts/stage_ab.py`; all four were real, and all are fixed with tests on invented records
  only (no study run). (1) Restart: a problem counted as done if any of its rows was on file,
  so a half pair (RE2 with only the limits row, seen on val_s4-000 after a hand edit) was never
  completed and its comparison silently left the summary. Now a problem is done only with
  every expected row (RE1 per mode, RE2 per budget and mode, RE6 per M); incomplete problems
  and an unfinished last line (a crash mid-write) are run again after the file is copied to
  `<out>.bak-<time>`; duplicate, conflicting or unreadable lines stop the run; a problem's rows
  are written in one write and checked against the expected set first. (2) Run identity:
  nothing checked that a restart was the same run. Every record now holds commit, sets, limit,
  costs and the SHA-256 of the cost file, and the options with their defaults written out; a
  restart must match exactly (only `workers` may change), a file from before this has none and
  cannot be resumed, and uncommitted code cannot resume over existing records (two dirty trees
  share one label). (3) RE6 recorded any planner failure as "unreachable" and skipped the
  search. Now `impossible` only when proved (a target of two or more fluids whose droplet is
  larger than M: a mixed droplet holds at most M units), `unsupported` when the problem cannot
  be posed, else each method's own status (`ok`, `no_plan`, `no_start` with its reason,
  `timeout`); the search runs whatever the planner did, and the summary gives coverage per M
  and pairs costs only on matched successes. (4) The graph signature labelled a node by its
  inputs only, so two equal intermediates feeding targets {A, B} and {C, D} looked the same as
  feeding {A, C} and {B, D}. Now Weisfeiler-Lehman refinement over inputs and consumers; equal
  graphs always match, so "graphs changed" is a lower bound. Recounted on the stored RE1
  records (`re1.jsonl`, `f847250` = `b7040bf`): still 26 of 282, so E-129 stands. Alternatives:
  keying problems by every field (rejected: a missing row would still not be noticed), exact
  graph isomorphism (rejected: costly, and the refinement already separates the case found).
  Not changed: the teammate's proposed controls (S only, steps only), which change the study
  and wait for agreement; the CI proposal. Tests: `tests/analysis/test_stage_ab.py` (18).

## 4. Experiments and results

### E-131 (2026-12-20) RE6, planner part: cost against the mixer size M, chip-free

`scripts/stage_ab.py exp=RE6 search=0` at `f847250` (SPEC 0.65), cloud copy, records
`/mnt/project-files/stage-a-b/records/re6_planner.jsonl` (360). 40 problems (the first 8 by id
of each of val_s1-s5 v2), the plain sharing pass chip-free at M = 2 to 10 (M changed, every other
rule kept). The search part is for the workstation. Problems no plan reaches at an M are
recorded: almost all because a target droplet is larger than M (val droplets go up to 10 units),
a few because a denominator needs a prime above M.

| M | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Problems reached (of 40) | 5 | 15 | 19 | 26 | 32 | 35 | 36 | 37 | 40 |
| Mean cost / cost at M = 10, same problems | 1.395 | 1.104 | 1.128 | 1.123 | 1.023 | 1.032 | 1.001 | 1.049 | 1 |

- **Reading.** On the problems both reach, the planner's cost falls as M grows and is flat
  from M = 8 (0.06% above M = 10 on 36 problems). It is not monotone: from one M to the next,
  on the problems both reach, the plan got dearer 28 times, cheaper 42 and stayed 135 (and
  M = 9 is 4.9% above M = 10). A larger mixer only adds options, so the optimum cannot rise
  with M; the greedy planner can. The raw means per M are over different problems and are
  not comparable (the script prints them, labelled). Supports keeping M = 8 as the main
  setting (proposal, 2026-12-16); the search part will say whether the search smooths it.

### E-130 (2026-12-20) RE4, exact part: chip-free optima on the tiny and e2 sets

`scripts/stage_ab.py exp=RE4 sets=tiny,e2 search=0` at `f847250` (SPEC 0.65), cloud copy (2
workers, 60 s per exact search), records `/mnt/project-files/stage-a-b/records/re4_exact.jsonl`
(230); summary as corrected at `3fd007e` (a timed-out run's incumbent is not an optimum). Per
problem: exact search under the limits (fresh), then chip-free seeded with that plan (discards
dropped) and the plain pass's plan. `e2` = the 220 small problems of Track 2 E2 whose optimum
under their limits is on record (`notes/headroom/records.jsonl`). Our method's gaps need the
search part (workstation).

| Set | Problems | Certified under the limits (60 s) | Certified chip-free | Free optimum vs proved optimum under the limits | Chip-free timeouts: (U - L) / L |
|---|---:|---:|---:|---|---|
| tiny_exact_v1 | 10 | 10 | 10 | equal on 10 | none |
| e2 | 220 | 191, all equal to the record | 179 | equal on 179, below on 0 | 41: mean 3.3%, median 0.44%, max 39.7% |

- **Reading.** On these small problems the storage limit never raised the optimum: wherever
  the chip-free optimum is certified (179 of 220), it equals the proved optimum under the
  limits. What the limit changes is the heuristics' plans (E-129). Where a chip-free optimum
  could still be lower are the 41 timeouts, mostly tight-storage, many-target cells
  (dilgrad-many-dN-tight 9, dil-many-d1-tight 7, dil-many-dN-tight 5, mix-many-dN-tight 5).
  10 problems were certified chip-free but not under the limits in 60 s (the seed helps).
- The plain sharing pass is optimal on 128 of the 179 certified (72%), mean gap 4.0% there;
  over all 220 its mean gap to the lower bound is 4.3% (max 301%, an upper estimate where the
  bound is not tight).
- Caveat: e2 was chosen as problems with a proved optimum under their limits, so it leans
  small; the claim is for that set. Q-167 (closed for the small sets).

### E-129 (2026-12-20) RE1 and RE7: the storage limit changes the planner's graph on 26 of 282 problems

`scripts/stage_ab.py exp=RE1` at `f847250` (SPEC 0.65), cloud copy, records
`/mnt/project-files/stage-a-b/records/re1.jsonl` (564); the graph report on them,
`scripts/graph_report.py records=...`, `re7_re1.jsonl`. The plain sharing pass (geometric
costs) on each problem as stored (limits) and chip-free; graphs compared by their signature
(compositions, volumes and inputs, not ids or order), not only cost.

| Set | Storage limit | Problems | Graphs changed | Cheaper | Dearer | Summed cost free / limits | Mean |
|---|---|---:|---:|---:|---:|---:|---:|
| val_s5_v2 | 2-16 | 42 | 12 | 10 | 2 | 0.9084 | 0.9719 |
| heldout_combo_v2 | 2-16 | 40 | 11 | 10 | 1 | 0.9647 | 0.9728 |
| val_s4_v2 | 32 | 40 | 3 | 3 | 0 | 0.9979 | 0.9987 |
| val_s3_v2 | 32 | 40 | 0 | 0 | 0 | 1 | 1 |
| val_emrcm_v1 | 32 | 120 | 0 | 0 | 0 | 1 | 1 |

- **By storage limit** (val_s5, heldout_combo, val_s4): graphs changed on 15 of 21 problems with
  S <= 5, 5 of 30 with S 6-10, 3 of 31 with S 11-16, 3 of 40 with S = 32 (all val_s4, 2-10
  targets). The same as the 2026-12-10 pilot (D-110: 23 of 82 costs on val_s5 and
  heldout_combo, 20 lower, 3 higher), now with graphs compared and on the committed code.
- **What changes (RE7 on the 26 changed pairs, free minus limits):** more sharing (+3.27
  intermediates reaching two or more targets on average; up on 18, down on 2), fewer mixes
  (-2.35; down on 18), smaller peak mixer area at full speed (-11.6 cells), and more storage:
  the minimum one-at-a-time peak +1.27 droplets (up on 15, down on 1), the live peak in the
  plan's order +2.42. The largest mix and the depth barely move. So the limit made the planner
  give up sharing to save storage; without it, plans are cheaper and need a little more room,
  which the graph report now states instead of the problem imposing it.
- The minimum one-at-a-time peak was exact on 546 of 564 graphs (97%); the rest are marked
  upper bounds (val_s4: 88% exact).
- The greedy planner is not monotone: 3 of 282 graphs got dearer without the limit. The search
  (RE2, workstation) is the comparison that matters for the paper. Q-166 (planner part), Q-31.

### E-128 (2026-12-19) Chip-free optima can be certified on the small cases (plan 9.3)

Exact search without the chip (SPEC 0.63): the step out of the key with no step limit, and
seeds as extra incumbents (the optimum under the limits with its discards dropped, and the
sharing pass's plan). Cloud copy (Python 3.13, 4 CPUs), branch `stage-a/exact-free` (on
`stage-a/library-search`), CPU seconds; scratch scripts not in the repo, so the calls are
written here: per instance `ExactSearch(w).search(inst, 60 s)` under the limits, then
`ExactSearch(w).search(inst.without_execution_limits(), 60 s, seeds)`.

| Case | Under the limits | Chip-free |
|---|---|---|
| `tiny_exact_v1`, 10 problems, default costs | 10 optimal, all equal to the stored optima | 10 optimal, same optima; at most 0.04 s, 120 nodes |
| `tiny_exact_v1`, geometric costs | 10 optimal (max 1.03 s) | 10 optimal, same optima; at most 0.16 s, 474 nodes |
| 7/100 at M = 5, S = 2, geometric | 81 optimal, 5.7 s, 6,750 nodes | seeded: 81 optimal, 29.1 s, 11,647 nodes |
| 7/100 chip-free, no seed, 60 s | | stopped at 60.4 s with 81 and lower bound 81 (19,921 nodes) |

- **Reading.** On `tiny_exact_v1` the chip-free optimum equals the stored one everywhere, but
  that set has storage 10, which never binds there, so it is weak evidence for harder cases.
  7/100 is the case that binds: with storage 3 or more the unseeded search had timed out at
  216 after 25 s (D-110). Seeded with the storage-2 optimum, the chip-free search proves 81
  in 29 s; unseeded it needs about 60 s to close the interval and then stops by the clock with
  L = U = 81 (RE4 counts L = U as certified). So the seed matters; it is what 9.3 adds.
- In the repo: `tests/solvers/test_exact_search.py` (the chip-free optimum equals the stored
  one on all 10 tiny problems; a seed sets the incumbent: 7/100 with no node budget returns 81
  with lower bound 67; a seed that does not meet demand is refused; `without_discards` keeps
  the mixes and the cost 81). RE4 (plan 9.5) repeats the tiny run and the e2 set.

### E-127 (2026-12-20) The library search plays the same game as the old script (plan 9.2)

`scripts/search_equivalence.py sims=8 per_set=5 workers=3` at the frozen commit `25ab233`
(SPEC 0.62), cloud copy (Python 3.13, 4 CPUs), records
`/mnt/project-files/stage-a-b/records/equivalence.jsonl` (20) and `equivalence.log`. The first 5
problems of val_s3, val_s4, val_s5 v2 and val_emrcm v1, under their old limits; both sides at 8
simulations per move, no CPU cap and the finisher's switch pinned to greedy MRCM at every leaf,
so both are deterministic. Old = `scripts/search_check.py` through the RL environment; library
= `meda.solvers.search.SearchSolver` on the engine directly.

| Compared per problem | Identical |
|---|---:|
| Final plan, action by action | 20 of 20 |
| Cost | 20 of 20 |
| Finisher tail, leaves scored, cost after every move, the root's finish | 20 of 20 |

- **Reading.** The pass bar of 9.2 is met: the move into the library changed nothing the
  search does. Costs ranged from 136 to 1,695. CPU seconds in total: old 5,157, library 4,992
  (3% less; per problem from 0.1 s to 3,388 s, val_s4-001 the longest at 1,185 leaves).
- The fix after the check (`0257b65`, D-111 amendment) only touches the plan-length cap
  without a step limit, which these runs under the limits never reach. The limits can now be
  switched off in the experiments (RE2, plan 9.5).

### E-126 (2026-12-08) Published methods on the opening example val_emrcm-0007

For the report's opening example (user asked to compare it with published methods, not our
planner). All 16 published methods + MTDA run on `val_emrcm-0007` (3 fluids, target
29:414:69 / 512, 4 units, M = 8, S = 32) through `bench.published` on current code (`b915265`
+ working tree), Mac; script `scripts/example_published.py`.
Geometric (fluid) cost; plans validated by replay.

| Method | Fluid cost | S / R / B | Mixes | Waste |
|---|---:|---|---:|---:|
| Search (E-78) | 147 | 1 / 8 / 3 | 8 | 8 |
| MTWM | 178 | 1 / 12 / 2 | 5 | 11 |
| DFMM, Fukui | 670 | 8 / 15 / 6 | 7 | 25 |
| MTMD | 945 | 12 / 16 / 8 | 9 | 32 |
| Our planner (4 variants) | 734 | 8 / 22 / 6 | 8 | 32 |

MRCM and e-MRCM: no plan (search budget of 2,000,000 children exceeded). The other 10 of the
16, and MTDA: not applicable (two-fluid dilution methods).
- **Reading.** The search is cheapest; the best published method that accepts the instance
  (MTWM) costs 21% more (4 more reagent units, 3 more waste, 3 fewer mixes).
- **Caution for the report:** the 1:2:1 intermediate is *not* unique to the search on this
  instance: MTMD's plan also makes (1, 2, 1)/4 (as a step of its 1:1 chain) but does not
  reuse it, at cost 945. The planner runs and MTWM, DFMM and Fukui do not make it. "No other
  method finds it" must stay scoped to E-100 (904 of 1,012 wins reuse a composition absent
  from every published plan for that problem), not to this example.

### E-125 (2026-12-06) Action-driven routing matches held-out A* trajectories

SPEC 0.60. Ran `uv run python scripts/replay_routes.py outputs/route_bench/val_split057.jsonl.gz
--fold 0 --actions` on the same four problem IDs as E-123, across 26 recorded runs and
4,038 calls (2,422 with two requests). `RoutingEnv` receives requests, pre-call reservations,
the split choices and per-tick landing actions. It calculates every footprint, release,
merge and arrival. Each frame was compared with A* by tick, physical body ID and rectangle,
active regions and terminal status. Each whole request's arrival was also compared.

All 3,296 successful calls matched across 118,935 tick advances, 125,995 translations,
1,262 pivots and 2,026 split trips. Including initial and failed frames, 122,973 frames
matched. On val_s4-001, construction, 30x30_u5, call 0, body 2 arrived at tick 20 and
body 1 at tick 31. The reference reconstructs half paths by rerunning A* (E-123).

The other 742 calls have no recorded actions. All reproduced the pre-call state after
abort. With unsplit reset, 603 rejected a source at release; 132 rolled back after one
legal wait and 7 directly after reset. This checks rollback; feasibility with another
policy is unmeasured. Output: `outputs/route_bench/val_split057_actions_fold0.json`.

### E-124 (2026-12-06) TCAD revision from archived B1 and J4 runs

The last 15 fluid-objective cases in `benchmarks/test_s5_v1.json` jointly require multiple multireagent targets, repeated demand and limited storage. In the archived `outputs/bench/b1_v3_all.jsonl` (E-91), search versus the best of four standalone planners gives 4/1/9 wins/ties/losses and one unsolved at 60 CPU seconds. The mean paired ratio is 1.158 [1.018, 1.333]. At 900 seconds all 15 have plans, with 7/2/6 and 0.993 [0.939, 1.060]. Per-instance costs are in `paper/data/joint-mixtures.csv`.

J4 in `outputs/ablation/night1.jsonl` contains the same 110 development IDs at repeat 0 for the default tree search (`db0d921`) and beam widths 1, 4 and 16 (`4e8738c`). At 60 seconds the tree search solved all 110 and each beam solved 109. At 900 seconds every variant solved all 110. The mean beam/tree ratios at 900 seconds were 1.03945, 1.01628 and 1.01480. The paired 95% bootstrap interval for width 16 spans one [0.99949, 1.03161]. All six cutoff summaries and paired counts are in `paper/data/j4-cutoffs.csv`. This analysis used existing runs.

### E-123 (2026-12-06) Healthy-chip reference replay for routing

SPEC 0.59, `src/meda/envs/route_replay.py`, `scripts/replay_routes.py`. The replay
rebuilds the chip from each saved call and checks the full A* result. It steps through
physical footprints, including each half of a split until the merge. The saved result
contains only the path after merging, so the individual half paths have no historical
per-tick reference in this corpus.

The first construction call for val_s4-001 on 30x30_u5 has two requests. Replay matched
both paths from tick 15 to 31; both goals were (5, 8). The input is coe9's
`outputs/route_bench/val_split057.jsonl`. The held-out group is assigned by hashing the
problem ID so all producers and platform sizes for a problem stay together.
Fold 0 (val_s4-001, val_s4-029, val_s5-031, val_s5-038) matched on all 4,038 calls
from 26 runs, including 2,422 two-request calls and 742 recorded failures.
Replay advanced through 118,935 ticks. This measures reference agreement only.

### E-122 (2026-12-05) Split pilot and 30 x 30 placement deadlock

coe9, SPEC 0.57: paired `outputs/routing_gap/coe9_pilot_turn052.jsonl` and
`coe9_pilot_split057.jsonl` by instance, producer and grid, 25 instances, 77 plans per grid,
u5. On 60 x 60 all 77 finished in both modes, 71 faster, 6 slower, median makespan saving
9.20%. On 30 x 30, 69 finished both ways (60 faster, 9 slower, median saving 9.21%),
2 finished only with splits, 1 only without, 5 neither. Enable splits by default on the
60 x 60 platform, leave other sweep sizes opt-in (SPEC 0.58).

Local replay of val_s4-038, share_mrcm_look3, same plan: turning only 1455 ticks. With
splits, the third routing call first used a split (body 32, volume 2, op 68, released at
45). At tick 694 the executor deadlocked with 78 operations left, 24 stored droplets,
no removals pending, and all 16 ready operations waiting for placement space. This
identifies the terminal bottleneck; it does not attribute the deadlock to that first split
alone. Router benchmark `outputs/route_bench/val_split057.jsonl`: 154 run records.

### E-1 (2026-10-13) Exact search on the hand-checked cases (M5)
- All 10 `tiny_exact_v1` optima proved in 4.7 s total, after matching each instance's accuracy
  to its targets (at `max_denominator` 256, four instances timed out).
- Two SPEC hand cases were stated in mix counts, not cost. 3/10 at M = 8: SPEC's 2-mix plan
  costs 29; the cost optimum is 41/2 with 3 mixes, drawing 1 sample unit instead of 2 (verified
  by hand). 1/4 at M = 4: the 2-mix plan (15) beats the 1-mix plan (31/2).
- Sharing case (targets 3/4 and 1/4 at M = 2): optimum 3 mixes vs naive 4.

### E-2 (2026-10-13) Tabular Q on tiny instances (M6)
- **D-99 (2026-11-18) MTDA's set covers every kind of problem the paper runs it on (user: "ensure
  that you covered all possible variety of problems that this method can possibly work on").**
  Checked against the paper section by section. `test_mtda_v1` (D-97, never run, removed) had
  Section 8's grid and Table 4; missing were Fig. 15 (N = 2, z = 8, against MTSE+BCS), Fig.
  16(a) (tolerant targets: eta = 10 real CFs, epsilon 0.01 / 0.001 / 0.0001, the mixer chosen by
  MixerDesign among N = 2..10) and the paper's own examples (Fig. 3, 5, 7, Table 5(a)).
  `test_mtda_v2` (SPEC 0.54) adds them: 60 cells, 564 problems; tolerant cells at M = 10 with
  1-unit droplets (MTDA's root mix of N units then wastes N - 1, which costs it fluid, not mixes:
  the steps goal ranks mixes first) and the chip's denominator limit 10^4 / 10^5 / 10^6. MTDA
  takes the N with the fewest mixes, then least waste, not MixerDesign's weighted f (Eq. 5): the
  best MTDA under the steps goal. A tolerant target that rounds to a pure fluid now moves to the
  next accuracy level (CFapprox, Algorithm 5); before, 3 of 30 tolerant problems were declined;
  now MTDA takes all 564. Out of scope, as before: storage scheduling (MTSA), the storage
  architecture and valve control (Sections 6-7). Light check (Mac, 20 s search, not a result):
  cheaper than MTDA on all 6 tried (paper-fig3 0.89, fig5 0.50, fig7 0.67, table5a 0.41,
  tol1000 0.42, N2-z8-T20 0.76 of MTDA's steps-goal cost); on Fig. 3 MTDA's own N-segment count
  is lower (6 against our 8 two-droplet mixes). Same reading as D-97.
- **D-100 (2026-11-18) NFSP's, MTWM's and SIMOP's own experiments are not built (Q-161; user:
  build them only on "strong intuition that we could get some positive result").** The three
  methods only level with us on B1 are exact solvers on their own models, and the data we have
  says their own experiments are their ground, not ours: on B3 (1:1, the home ground of NFSP and
  SIMOP) method-v3 never beats NFSP and is dearer on 58 of 441 (1.027); against SIMOP 7 / 411 /
  73 and MTWM 27 / 396 / 68 (E-86: not optimal on deep 1:1 dilutions); NFSP's many-target 1:1 table would add more
  of the same, and SIMOP's single dyadic targets are B3's problems under its waste goal. MTWM's
  experiments are many-reagent mixtures at M = 5, where our search is weakest (E-96: N = 4-5
  still far above e-MRCM's paper; B1 waste median 1.000). Expected outcome of each: level or
  losses, so no positive result; the cost is runs and SMT/ILP time. Not hidden: written as a
  threat to validity (section 8) so the paper states where these methods hold their own.
- **D-97 (2026-11-18) MTDA joins the benchmark, how it is measured (user: "we now would be
  required to benchmark against this MTDA method also").** MTDA (Kamal et al., TODAES 2020,
  L-22, built L-23) is a dilution method, many targets, its goal mixes then waste: `OWN_GOAL`
  steps (`costs/steps_first`). Two parts, nothing of the frozen method changes:
  (1) **The finished runs (B1, B2(a), B2(b), B3):** MTDA is added to the final records with
  `bench.py add=<records> methods=mtda` (new mode: runs only the named published method on the
  fluid records, keeps the answer key, planners and our search as they are; seconds). It is read
  by the same rule as the other 16 (D-69, own goal, 900 s); B2(b) and B3 ran fluid only, so there
  MTDA appears in the tables, not the reading.
  (2) **B2(c), MTDA's own experiments, new set `test_mtda_v1`** (`make_benchmark.py
  build_mtda`, seed 20261118, 470 problems): Section 8's protocol, mixer-N for N = 2..8 at
  z = 4, eta = 2, 5, 10, 20, 50, 100 random CFs c / N^z (with replacement; a repeat is demand 2),
  plus Table 4's N = 2, z = 10, eta = 2..100; 10 per cell (the paper uses 5000; our search is
  900 s a problem). Mixer-N = one MEDA mix of N units (M = N); a target is the mixer's whole
  output (an N-unit droplet); storage 64 (MTDA ignores storage; Table 4's 100-target plans
  need more than 32). Run: `sets=test_mtda_v1 goals=steps methods=mtda planners=share
  published_goal=steps`: steps goal only (MTDA's own), the plain planner only (the lookahead
  runs take more than 9 min a problem at 100 targets, N = 8; they are our baselines, not the
  comparison). Estimate about 130 CPU-h (4-5 h on 30 workers). `mtda_table` puts per cell: our
  cost over MTDA's, w / t / l, mixes counted both ways (2-input engine mixes for both, and MTDA's
  N-segment mixes as the paper counts), waste, sample, and Table 4's printed numbers beside
  MTDA's (N = 2, z = 10).
  **Reading, fixed in advance:** D-69's verdict for `mtda (steps)` at 900 s on each set where it
  has at least 10 problems (beats / level / loses), with the coverage per set. A loss on any cell
  of B2(c) is listed with its cell. MTDA's plans are replayed with `early_outputs` (targets leave
  when made, used-up intermediates discarded, as its chip does); the other methods' replays are
  unchanged. Q-157.
- **9 of 10** tiny instances reach the proved optimum, including the sharing case (it learns to
  reuse the 1/2 droplet).
- Three settings decided everything (F-2, F-3, F-4): the value prior, step-count aliasing, and
  the step size.
- **The table breaks at M = 8 (3/10):** ~80 candidates per step vs ~4 under 1:1; a random walk
  meets the 4-action optimum with probability ~10⁻⁶. Optimistic prior finds 20.5 but settles at
  34.5; pessimistic prior settles but its best is 29.0 after 60k episodes (180,674 table
  entries). This is the expected rung failure that motivates function approximation.

### E-3 (2026-10-14/16) Grading stage-1 validation problems
- Exact search (60 s) proved 1/16 = 20, 9/32 = 39/2 (naive 32), 7/32 = 39/2 (naive 83/2, more
  than 2×). 25/32, 17/32, 19/32, 15/16 timed out even at matched accuracy.
- Neither a tighter admissible heuristic (root bound 1.2 → 15.5) nor branch-and-bound helped:
  60–80k expansions at ~800 nodes/s. The search space, not the bound, is the limit.
- `val_stage1_v2` (2026-10-16): 3 proved optima; intervals 11/16 [23, 53/2] (1.15×), 17/32 and
  19/32 [23, 29] (1.26×), 25/32 [23, 83/2] (1.80×), 15/16 [47/2, 97/2] (2.06×). Searching at the
  targets' precision found plans at 29, below naive's 32 and 41.5.
- **Figure idea:** 7/32 on a 1:1 chip. Naive: S+B → 1/2 → 3/4 → 7/8 → 7/16 → 7/32 (3 sample
  units, cost 41.5). Optimum: S+B → 1/2 → 1/4 → 3/8 → 3/16 → 7/32, reusing the leftover 1/4
  (1 sample unit, cost 19.5).

### E-4 (2026-10-21) E1: coverage map
`notes/track2/e1_coverage.md`. 16 cells (dilution/mixture × 1/many targets × demand 1/>1 ×
storage loose/limited).
- **Covered:** no demand and no storage limit (WSPM, FacDA, MRCM, e-MRCM, MTWM).
- **Frontier:** demand > 1 together with many targets or a mixture, plus every cell with a
  storage limit.
- **Adapted references for the frontier:** DMFB demand/storage planners (MTMD, DDMT, NFSP; 1:1
  plans are legal on MEDA) as a floor, and MEDA methods run once per droplet and merged.
- Corrections from L-3 applied 2026-10-22.

### E-5 (2026-10-21) E2: headroom on small provable problems
`scripts/headroom.py`, `notes/track2/results.md`, `e2_headroom.jsonl`. 400 problems, 20 cells ×
20, costs 64/8/1, exact search 60 s each. Headroom = best construction ÷ proved optimum − 1.
- Exact search proved **65 of 399 (16%)**; by deliveries 1/2/3/4/5/6+: 30/80, 18/113, 11/86,
  1/15, 4/29, 1/76. Median 112 nodes/s; ~90 candidates per state at M = 7; ~0.4 ms per child.
  **0 of 334 timeouts** improved on the construction.
- **Single target, loose storage:** median headroom 0% (≤ 1.4% on dilution). Near-solved by the
  tree; sanity check only.
- **Single target, tight storage:** headroom in 12 of 28 proved; median 1–82% per cell, up to
  149%. The optimum builds a smaller intermediate and takes part of it.
- **Multi-target:** headroom in **14 of 18** proved; mostly 50–135% (i.e. the optimum is
  roughly 33–57% cheaper). Saves 1–4 sample units, by sharing (+1 to +3 shared nodes) and less
  waste. Gradients with demand show the most (135%).
- **Worked examples (figure candidates):** (1) M = 3, 3 units of 1/6 + 2 units of 3/4: tree 202
  (3 sample, 2 waste) vs optimum 134 (2 sample, 0 waste) by sharing one 1/2 droplet. (2) M = 3,
  storage 2, 3 × 2 units of 1/8 + 2 × 3 units of 3/8: tree 496 (7 sample, 19 mixes, 12 waste) vs
  optimum 211 (3 sample, 10 mixes, 0 waste); every leftover starts another delivery.

### E-6 (2026-10-21) E3: grading medium problems
45 medium problems (9–22 deliveries), exact search at 10, 60, 300 s.
- 0 solved. Never beat the construction. Interval [LB, best known] 28–60% wide; the bound rose
  ≤ 0.44% of plan cost from 10 s to 300 s (7k–240k nodes in 300 s).
- **Bound tightness on the 65 proved problems:** within 5% of the optimum whenever the optimum
  wastes almost nothing (14 of 18 multi-target); loose only when waste is forced (a single small
  delivery, since a mix needs ≥ 2 units). **Inference (unproved):** the medium-problem gap is
  mostly construction excess, i.e. headroom, not a loose bound.

### E-7 (2026-10-20/22) Capability and distribution measurements
- Naive builds only **21 of 1,953** three-fluid targets at denominator 64 (M = 8); the split tree
  builds all of them. Reachable iff every prime factor of D ≤ M (and D within the cap).
- Droplets up to M: nearly every dilution ratio can be made at any volume ≤ M (93% at M = 3,
  v = 3); constructions managed v = M for only 59/84/74/43/39% at M = 3/4/6/8/10 before the
  dilute-up step.
- After the 0.15 tree work: all 71,250 grid targets built (9,522 new, 0 changed); storage-2
  search from 36,000 s worst case to ~2 s with a budget; FacDA's 70/119 at M = 6 → 7/12.
- Step-limit multiple 4 had to be raised to the witness on 5–8% of draws; storage 2 left ~7% of
  many-fluid draws unwitnessed; episodes up to ~500 steps (T ≤ 10), ~1,000 (T = 20).
- **Limited storage rarely binds for constructions:** 1 of 180 problems (open decision; measure
  on trained agents).
- Lower bound before the 0.21 fix was 2–5× below best known on the stage sets.

### E-8 (2026-10-23/24) Lower bound v2 checks
- Consistency: 0 violations over 14,910 random moves across 16 cells; never above a construction
  on 242 validation problems; hand case 1/7 → 67.
- Median LB / best known: s1 0.38 → **0.66**, s2 0.19 → 0.33, s3 0.35 → 0.43, s4 0.32 → 0.33,
  s5 0.33 → 0.39. Three s1 problems became proved optimal.
- Workstation `scripts/check_bound.py` (2026-10-24): 300 problems, optimum proved on 49, **0
  failures**, bound/optimum median 1.000, min 0.508. **PASS.**

### E-9 (2026-10-22/23) Regime pilot 1
6 runs (3 regimes × seeds 0, 1), stages 1–3, 10M steps, lockstep collector, failure factor 1,
`max_stage_fraction` 0.3. Runs in `outputs/pilot_old_penalty/` on the workstation.
- 1.2M steps: s1 validation success 20–28% (expanding/sequential), 2–8% (mixed); gaps −0.08 to
  −0.20 on solved problems.
- 7.37M steps: s1 plateaued at ~20–35% after ~3M; **s2 mixtures 0% in every run**, including
  `mixed`; s3 8–22%; **every promotion forced** (3.07M, 6.14M); solved plans 10–34% cheaper than
  the best construction. Decision: none chosen.
- Cause found: F-11. The negative gaps were a symptom (selection: it only finished problems it
  could beat the construction on), not a win.

### E-10 (2026-10-24/25) Regime pilot 2 (after the fixes)
Same 6 runs with D-26–D-28 and `_v2` sets; launched 2026-10-24 ~22:47 IST.
- Early: returns more negative (−800 vs −600, the doubled penalty); positive s3 gaps appeared
  (0.57, 0.05), so the agent now finishes plans worse than the construction instead of giving up.
- 5.9M: expanding s1 **42%** (both seeds), s2 0%, s3 22%.
- 8.19M: expanding s1 38–42% (flat), **s2 0%**, s3 18–25%; all promotions forced (2.048M,
  4.096M, 6.144M); gaps still −0.08 to −0.17; max forgetting 5–9%. Decision: none chosen.
- Reading: s3 ≈ 40–50% on its dilution half + 0% on its mixture half. Regime order does not
  matter yet; both walls are about learnability.
- **To do:** final 10M numbers and per-instance `results.parquet` not yet inspected.
- **Final (added 2026-10-25), last common validation round 9,830,400 steps** (`regime_report.py
  outputs/pilot`; all runs ended, tmux gone). Success s1 / s2 / s3 per seed (s0, s1):
  expanding 38/0/18 and 42/0/25; mixed 0/0/0 and 18/0/8; sequential 15/0/2 and 32/0/18.
  Mean gap on solved problems −0.07 to −0.24 (cheaper than the construction where it
  finishes). Max forgetting: expanding 8.75%, mixed 3.75%, sequential 5%. Decision rule: no
  regime reaches 95% on every stage, none chosen. Expanding is the best of the three on both
  seeds, but no stage-2 problem was ever solved by any run; mixed seed 0 learnt nothing in 10M
  steps. The regime question stays open until stages 1–2 are learnable (E-11, E-14, E-15).
  Per-instance `results.parquet` still not inspected.

### E-11 (2026-10-25) Random-play diagnosis
30 random episodes × 40 validation problems per stage, one core.
- **Reward is now sound:** failing costs a median **6.0×** (s1) / **5.1×** (s2) the best known
  plan; a sloppy random plan that finishes costs **3.4×** (s1). Finishing always pays.
- **Exploration is the wall:** random success **2 / 1,200** (s1, 0.2%) and **0 / 1,200** (s2).
  ~200 legal actions per step (s1), ~800 and up to 3,400 (s2); correct plans are ~6 (s1) and ~12
  (s2) moves. Every failure was a step-limit truncation; no dead ends.
- Ranked reasons the current setup fails: (1) successes too rare; (2) wide branching × long
  horizon; (3) all-or-nothing reward, no partial credit; (4) hitting an exact ratio is an
  arithmetic algorithm the network must discover from pass/fail; (5) a fresh problem every
  episode; (6) promotions forced before the foundation was solid; (7) entropy fell from ~4 to
  ~1.5–2 while success was low; (8) untested whether the observation makes "distance to target"
  easy to read.

### E-12 (2026-10-22) Throughput engineering (methods / appendix material)
Workstation: 40 cores, 252 GB, RTX A5000. The env is CPU-bound (GPU 2–13%).
| Change | Effect |
|---|---|
| Copy only each env's real rows (obs padded to 16,384 candidates was ~150 MB per step) | 280 → ~540 shown sps; RAM 21 GB → a few GB (`7fb0f50`) |
| Chunked minibatch updates sorted by width (131,072-row budget), GPU memory cap | GPU 21 GB → 2.7 GB; identical weights within 1e-5 (`1ed5157`) |
| Phase timing showed `sps` excluded the update (true ~270 sps); slice-copy minibatches | update 7.6 s → 2.7 s; ~390 sps end to end (`fcbddb2`) |
| gcd skip + one-pass encode (output hash identical over 16,000 steps) | ~20% cheaper env step (`2d925de`) |
| `workers` collector | ~2× collection on the Mac; lockstep was ~21% worker-efficient (mean step 5 ms, tail 25–80 ms) (`8f20015`) |
Six concurrent runs gave ~800 sps total (GPU time-slicing). Env profile under a random policy:
legal-action enumeration ~65%, encoding ~30%, resets ~5%.

### E-13 (2026-10-20) Network facts
- 882,787 parameters (measured 2026-10-25). d = 128, 3 layers, 4 heads; untuned starting points.
- One network reads F 2–4, T 1–3, M 2/4/8, storage 3/10 and is invariant to reordering fluids,
  droplets and targets (acceptance (d)). Env ~15% slower from the pair matrices.

### E-14 (2026-10-25) Diagnosis, part 2: random-play detail and a greedy "get closer" policy
Adds detail to E-11; same sets (`val_s1_v2`, `val_s2_v2`, 40 problems each), one core, scripts
in a scratch folder (method below is enough to redo it).
- **Random play (E-11), full numbers.** Uniform choice over the legal candidates, 30 episodes
  per problem: s1 2 / 1,200 successes (on `val_s1-011`, D = 59 with tolerance 1/200, and
  `val_s1-019`, D = 2), s2 0 / 1,200. All 2,398 failures are step-limit truncations, no dead
  ends. Step limit / construction length: median 2.58, min 2.00 (s1); median and min 2.00
  (s2). Construction length median 5.5 moves (s1), 12 (s2). Legal candidates per step: median
  197, max 510 (s1); median 801, max 3,389 (s2). Failing costs median 6.02× (min 3.69×) the
  best known plan in s1 and 5.09× (min 3.68×) in s2. The "random finished plan costs 3.4×"
  figure rests on only the **2** random successes, so it is weak evidence; the penalty
  argument itself (failing ≥ 2× the construction, D-26) does not depend on it.
- **s2 composition.** F = 3 (13 problems), 4 (11), 5 (5), 6 (11); 20 exact, 20 tolerant; D from
  5 to 243. Random play solved none, **including the 13 three-fluid problems**.
- **Greedy "get closer" policy.** Each step: deliver if an Output is legal, else take the
  candidate whose result is nearest an open target (the observation's own candidate feature
  "distance to nearest open target", SPEC 9.3), ties broken by step cost. s1: **8 / 40** solved,
  all at gap 0 (they equal the construction); on the rest it gets very close (median nearest
  distance 0.0044) but never exact. s2: **0 / 40**, median nearest distance 0.071.
- **Reading.** The observation already tells the agent how close it is, and following that cue
  alone solves 20% of dilutions, about half of what PPO reached (~40%, E-10). Closer is not
  enough: an exact (or 1/200) ratio needs a planned sequence of mix ratios (number theory), and
  a near miss earns nothing. This supports reasons (3) and (4) of E-11 over (8): the agent can
  see the distance; what it lacks is the algorithm. It strengthens the case for D-30: the
  construction *is* that algorithm, and imitation hands it over.
- **Still open** (need the workstation runs): entropy and value explained-variance traces
  against success (reason 7, critic quality); per-instance s1 results (which D, M, tolerance it
  solves); a single-problem overfit test on an s1/s2 problem (reason 5: can it learn one
  mixture when it doesn't have to generalise?).

### E-15 (2026-10-25) Imitation copy test, first runs (stages 1–2, Mac, one core)
Commit `903802c`, SPEC 0.23 §11.4, `scripts/imitation_check.py`. Behaviour cloning of
`cheapest_construction` on fresh stage 1–2 problems (half s1, half s2; validation and held-out
problems excluded); default network (d 128, 3 layers, 4 heads), Adam 3e-4, batch 64, grad
clip 0.5, seed 0. "Agreement" = the network's top candidate is the teacher's, on the teacher
steps of `val_s1_v2` / `val_s2_v2` (states never trained on). Greedy success and gap on the
same sets; best known there = the teacher's cost, so gap < 0 means cheaper than the teacher.
- **Setup check.** All 80 validation plans replay through the env to success at exactly the
  teacher's cost, once a mix is matched up to operand order (without that, 27 of 40 s1 and
  37 of 40 s2 plans hit a "missing" move: the env lists `Mix(droplet, reservoir)`, the
  constructions write `Mix(reservoir, droplet)`).
- **Overfit check** (`tests/agents/test_imitation.py`, 3 s1 problems, 18 steps, small net):
  100% agreement and the teacher's plan, at lr 1e-3 with clipping. At lr 3e-3 without
  clipping the loss oscillated (agreement 78–94%).
- **Run 1: 300 problems (2,969 steps), 12 epochs, 190 s.** Train agreement 0.32 → 0.55; val
  agreement s1 0.49 → 0.66, s2 0.38 → 0.50; still rising. Greedy success s1 0.15 (epoch 3) →
  0.30 (epoch 12), with 3 plans cheaper than the teacher (mean gap −1.1% on successes); s2 0.
  Reading: the network is learning the teacher and does not yet copy it (underfit: train
  agreement 55%). A 12-step plan needs per-step agreement near 0.99 to finish, which is why s2
  stays at 0 while agreement is 50%.
- **Run 2: 1,000 problems (9,916 steps), 30 epochs, 23 min.** Agreement plateaus: train 0.40 →
  0.64 (+0.02 over the last 10 epochs), val s1 0.61 → 0.70, s2 0.42 → 0.62. Greedy success s1
  0.275 / 0.35 / 0.325 / 0.30 / 0.25 / 0.225 at epochs 5–30 (no better than PPO's ~40%, E-10;
  mean gap on successes +10% to +31%, 0–2 plans cheaper than the teacher); s2 0 except one
  success at epoch 20 (gap −43%). 3.3× the data of run 1 moved train agreement only from 0.55 to
  0.64, so more data alone is not the fix.
- **Where it disagrees** (run 2 network, teacher steps of the val sets): 65 of 65 s1 and 214 of
  215 s2 disagreements are Mix vs Mix, almost always the **ratio** k:l, most often on the first
  mix, with the probability spread thin (0.02–0.05 on both the teacher's and the network's
  choice is common). Example `val_s1-001`: target 33/40 at M = 9; the teacher starts 1:7 (1/8),
  because 40 = 8 × 5 (a mixed-radix digit); the network prefers 3:1. Order ambiguity is not the
  main cause: the misses are about which ratio, not which part first.
- **Reading.** The network cannot infer the construction's number theory (denominator
  factorisation, digit expansion) from compositions given as embedded floats; this is the
  "lacks the algorithm" wall of E-14, now seen under supervision. Imitation of moves alone
  does not hand the algorithm over. Candidate remedies (not decided): exact per-candidate
  features the env computes (rule 1), such as whether the result's denominator divides each
  target's, or the construction's remaining mix count from the result to each target; a
  larger network or longer training (unlikely to suffice given the plateau).

### E-16 (2026-10-25) Why the copy test fails: checks A and B (stage 1–2, Mac, one core)
Scratch probes (not product code): `check_a.py`, `mixes_left.py`, `check_b_measure.py`,
`check_b_train.py` in the session scratchpad; network of E-15 run 2 for check A.
- **Check A, agreement by move kind** (top-1; unseen val / trained-on problems): s1 first mix
  **0.23 / 0.24**, later mixes 0.57 / 0.53; s2 first mix **0.10 / 0.06**, later mixes 0.37 /
  0.43; Output and Discard 0.99–1.00. The 64% of E-15 is flattered by trivial moves, and
  trained-on problems score no better than unseen ones: the network cannot learn the first
  intermediate even from examples it has seen. Top-3 first mix: s1 0.40, s2 0.23.
- **Check A, greedy episodes vs the teacher:** s1: copied exactly 6, diverged and failed 31,
  diverged and finished dearer 3, ties 0, cheaper 0; s2: diverged and failed 40. The first
  divergence is at step 0 in 31/40 (s1) and 36/40 (s2). Disagreements are mistakes, not ties.
- **Check B, the feature.** "Mixes left" = the fewest further mixes, each adding one pure
  fluid (k + l ≤ M), from a candidate's result to the teacher's aim for an open target
  (`tree.aim`), exact rationals, depth ≤ 5, volumes ignored. On the val teacher steps: s1, the
  teacher's mix has the smallest mixes-left in 96/119 states (unique in 40; median 2 tied);
  the network's wrong picks are mostly 2–4 mixes left. s2: the teacher's mix is not a chain
  (> 5 or a blend of pieces) in 176/325 states, so this feature cannot describe mixtures.
- **Check B, stage 1 copy test with vs without the feature** (same 1,000 problems, 5,900
  steps, seed, net and schedule; 20 epochs; feature as a 7-column one-hot appended to the
  candidate row):

  | | train agree | first mix | later mix | greedy s1 success | cheaper / same cost as teacher |
  |---|---|---|---|---|---|
  | without | 0.68 | 0.20 | 0.51 | **25%** | 0 / 5 |
  | with | 0.74 | 0.45 | 0.63 | **67.5%** | 7 / 13 |

  Success with the feature is 65% already at epoch 5. 7–10 of its plans are cheaper than the
  teacher's (it is not just copying).
- **Reading.** Missing exact information is the main cause: one crude, chain-only,
  volume-blind number takes s1 greedy success from 25% to 67.5%, more than PPO ever reached
  (42%, E-10). It is not the whole fix: first-mix agreement is still 45% and success is below
  the 90% bar; the feature ignores volumes and blends, and many candidates tie. Next: a
  feature that is volume-aware and covers blends (mixtures), e.g. the construction's own
  remaining mixes or cost from each candidate's result.

### E-17 (2026-10-25) Teacher study: the construction vs a sharing pass, stages 1–5
Branch `claude/teacher-study-aa8c19`, SPEC 0.24, `scripts/teacher_study.py`,
`src/meda/solvers/baselines/share.py`, records `notes/teacher_study/records_share.jsonl`. Mac,
one core, `nice -n 19`, 4 min 50 s for all 352 problems. Costs 64/8/1 (geometric). Every plan
replayed through the engine and its DAG validated. Ratio = plan cost ÷ reference.
- **Evidence and references.** `e2`: the 65 E-5 problems with a proved optimum, regenerated
  from their seeds (all 65 match the record; the construction's costs equal the recorded ones).
  `e3`: the 45 E-6 medium problems, against max(bound exact search proved there, today's 0.21
  root bound). `val`: `val_s1_v2` … `val_s5_v2`, `heldout_combo_v2`, against their stored
  root bound. E2 cells map to stages as in SPEC 8.3 (tight storage → s5; dilution many-target
  multi-demand tight, and dilution gradients with tight storage → held-out cell).
- **Teacher = `cheapest_construction`; share = the sharing pass (no lookahead).** Median / p90
  / max of the ratio:

  | Set | Stage | n | Reference | teacher | share |
  |---|---|---|---|---|---|
  | e2 | s1 | 10 | optimum | 1.00 / 1.00 / 1.01 | 1.00 / 1.00 / 1.00 |
  | e2 | s2 | 2 | optimum | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
  | e2 | s3 | 7 | optimum | 1.00 / 1.20 / 1.38 | 1.00 / 1.00 / 1.01 |
  | e2 | s4 | 6 | optimum | 1.34 / 1.52 / 1.52 | 1.00 / 1.00 / 1.00 |
  | e2 | s5 | 33 | optimum | 1.00 / 1.88 / 2.49 | 1.00 / 1.01 / 1.89 |
  | e2 | held-out | 7 | optimum | 1.34 / 2.11 / 2.35 | 1.01 / 1.33 / 1.34 |
  | e3 | s4 | 24 | bound | 1.80 / 2.47 / 3.12 | 1.02 / 1.18 / 1.25 |
  | e3 | s5 | 5 | bound | 2.27 / 3.33 / 3.62 | 1.82 / 2.01 / 2.03 |
  | e3 | held-out | 16 | bound | 1.44 / 2.04 / 2.26 | 1.05 / 1.17 / 1.21 |
  | val_s1_v2 | s1 | 40 | bound | 1.52 / 3.45 / 7.96 | 1.17 / 3.12 / 7.09 |
  | val_s2_v2 | s2 | 40 | bound | 3.06 / 6.00 / 8.61 | 2.94 / 6.00 / 8.61 |
  | val_s3_v2 | s3 | 40 | bound | 2.32 / 6.24 / 9.17 | 1.25 / 2.99 / 8.90 |
  | val_s4_v2 | s4 | 40 | bound | 3.05 / 6.41 / 9.25 | 1.46 / 3.46 / 5.96 |
  | val_s5_v2 | s5 | 42 | bound | 2.60 / 4.60 / 7.48 | 1.78 / 3.58 / 7.48 |
  | heldout_combo_v2 | held-out | 40 | bound | 1.97 / 3.01 / 3.99 | 1.09 / 1.35 / 2.19 |

  Per cell (median / p90 / max; teacher → share): e3 dil-many-dN-loose 2.03/2.53/2.61 →
  1.04/1.12/1.20; dil-many-dN-tight 1.54/1.99/2.26 → 1.10/1.19/1.21; dilgrad-many-dN-loose
  1.42/1.93/2.29 → 1.01/1.02/1.02; dilgrad-many-dN-tight 1.33/2.04/2.04 → 1.01/1.08/1.09;
  mix-many-dN-loose 1.89/2.62/3.12 → 1.12/1.21/1.25; mix-many-dN-tight (5) 2.27/3.33/3.62 →
  1.82/2.01/2.03. val_s3 dilution-one-multi 1.83/4.96/8.88 → 1.02/1.74/3.12; mixture-one-multi
  2.62/6.47/9.17 → 1.64/3.41/8.90. val_s4 dilution-many-multi 1.85/2.43/2.50 → 1.04/1.12/1.18;
  dilution-many-single 2.60/4.74/9.25 → 1.31/2.04/2.69; mixture-many-multi 3.91/6.72/7.12 →
  1.65/2.93/3.51; mixture-many-single 4.57/5.81/7.51 → 3.26/5.66/5.96. val_s5 (6 each)
  dilution-many-single 2.53 → 1.45; dilution-one-multi 1.37 → 1.05; dilution-one-single
  1.87 → 1.56; mixture-many-multi 2.94 → 1.94; mixture-many-single 3.81 → 3.58;
  mixture-one-multi 2.40 → 1.73; mixture-one-single 2.40 → 2.40 (medians).
- **At the proved optimum (e2):** teacher 34 of 65, share 51 of 65 (s1 9→10, s3 4→6, s4 2→6,
  s5 16→24, held-out 1→3). Share is cheaper than the teacher on 237 of 352 problems and
  dearer on none (it falls back to the construction). Sample units drawn, teacher → share:
  `val_s3` 423 → 256, `val_s4` 1,826 → 1,008, `val_s5` 839 → 565, held-out 2,533 → 1,455,
  e3 1,692 → 1,114.
- **How to read the bound ratios.** On stage 1, where the teacher is at the optimum on 9 of
  10 small problems, its ratio to the `val_s1_v2` bound is still 1.52 (median), and on stage 2
  3.06. So a val-set ratio is mostly the bound's looseness on single targets and mixtures, not
  plan excess; it certifies the plan only where it is near 1 (the e3 dilution cells, `val_s4`
  dilution-many-multi, held-out). Mixture many-target cells stay uncertified: share at 1.65–3.6
  × the bound there could be near-optimal or not.
- **Share also beats the teacher on stage 1:** cheaper on 21 of 40 `val_s1_v2` problems
  (median ratio 1.52 → 1.17), mostly by the dilute-up chain (a cheaper single-target recipe the
  tree misses). Stage 2: 5 of 40.
- **Remaining misses (e2, worked by hand):** the optimum builds two intermediates ahead and
  blends them (1/4 at volume 3 on M = 3 via 3/8 = blend of 1/2 and 1/4: 72 vs 136); the
  greedy prices one delivery group at a time and does not find these. Rollout lookahead (k = 3)
  improved 4 of the 14 misses on e2 by 1–2 cost units (2 of them to the optimum), and costs ~15× the time (up to 48 s
  per medium problem), so it was not run on the full sets here (workstation command below).
- **Speed.** Share: median 0.04 s, p90 2.6 s, max 34 s per problem (one core); teacher: ms.
- **Task 3 (published sharing methods) not done.** The repo holds only one-line summaries
  (`notes/track2/e1_coverage.md`): MTWM needs an SMT solver (a new dependency) and its local
  PDF; e-MRCM's PDF is not on disk; WSPM incremental (sequence, leftovers reused) is close to
  what the sharing pass does. Writing them from memory would be the unchecked approximation
  SPEC 10.4 forbids, so none is claimed.
- **Recommendation (for the user to decide, D-31 (5)–(6)).** The sharing pass is
  expert-quality where it can be checked: at the proved optimum on every s3/s4 small problem
  but one, s5 median 1.00 (p90 1.01), held-out 1.01, and within 1–10% (median) of the bound on the
  medium dilution and held-out problems. Use it as the teacher on stages 3–5 for **dilution**
  cells and the held-out cell's skills; on **mixture many-target** cells it halves the
  teacher's excess but its quality is not certified (bound too loose), so either imitate it
  there with the imitation term fading as planned, or leave those cells to RL. It is also a
  better stage-1 teacher than the construction (cheaper on 21/40); the copy test on stages
  1–2 could switch to it at no cost in coverage. The construction should not be imitated on
  stages 3–5 (median 1.8–3.1× the bound on the medium/val many-target sets).
- **Workstation follow-up (not run):**
  `OMP_NUM_THREADS=1 uv run python scripts/teacher_study.py which=e2,e3,val
  producers=teacher,share,share_look3 workers=16 out=notes/teacher_study/records_look3.jsonl`

### E-18 (2026-10-25) "Finish from here": the sharing pass started mid-episode (probe)
Scratch probe `finish_probe.py` (session scratchpad), commit `b650384` code. The sharing pass
(`share._run`, no lookahead, all 4 target orders) started from a mid-episode state with every
droplet on chip in its pool, on a relaxed step limit. States: every state with droplets on chip
along the teacher's plan, first 15 problems of each val set. Mac, one core, `nice -n 19`.

| Set | states | ms per call median / p90 / max | no plan | finish-from-here ÷ current penalty, median |
|---|---|---|---|---|
| val_s1_v2 | 68 | 3.5 / 61 / 550 | 0 | 0.04 |
| val_s2_v2 | 185 | 5.0 / 119 / 443 | 0 | 0.13 |
| val_s3_v2 | 229 | 3.8 / 227 / 1,828 | 0 | 0.29 |
| val_s4_v2 | 743 | 1,833 / 5,211 / 12,019 | 0 | 0.54 |
| val_s5_v2 | 237 | 8.8 / 424 / 6,704 | 0 | 0.42 |

- **The current penalty ignores progress.** Along the teacher's own plan, the cost the pass
  needs to finish is a median 4% (s1) to 54% (s4) of `ConstructiveCostToFinish` (before the
  ×2 factor of D-26), which wastes every droplet on chip and rebuilds. So an episode truncated
  one mix short of the target is charged as if nothing had been built: building an
  intermediate earns no credit at truncation. This is a likely contributor to E-10/E-11 and
  is fixable: the pass always found a plan (0 failures in 1,462 states).
- **Speed.** Once per failed episode is affordable on s1–s3 and s5 (median 4–9 ms) and
  tolerable on s4 (1.8 s median, many targets). Once per candidate (200–800 per step) is not:
  even 4 ms × 200 is 0.8 s per step against ~200 steps/s in training. A per-candidate feature
  must use the pass's cheap parts (direct, one mix, chain), not the whole pass.

### E-19 (2026-10-26) Cheap moves plus a finish beat the teacher on some stage 1 problems
Scratch probes `penalty_factor.py`, `penalty_debug.py` (session scratchpad), SPEC 0.25 code. The
"cheapest failure" of `tests/envs/test_failure_penalty.py` (every step the cheapest legal move
that does not finish, until truncation), then the planner's finish from the final state
(`finish_from`), is a real plan. Its cost against the sharing pass's plan: **val_s1_v2 cheaper on
7/40** (ratio min 0.35, median 1.07); val_s2_v2 0/40 (min 1.04); val_s3_v2 3/40 (min 0.59).
Example `val_s1-008` (101/240 S, M = 6, step limit 22): 89 for the cheap moves (ending with 1/4
S ×2, 23/96 ×1, 25/96 ×1 on chip) + 79 for a 4-move finish = **168**, against 475 for the
sharing pass, the construction and the best known.
- **Reading.** (1) The teacher is not an expert on every stage 1 problem: on large
  denominators it spends sample units a cheap, buffer-heavy start avoids (sample costs 64 vs
  buffer 1). E-5's "~0% headroom on stage 1" holds on small provable problems, not on all of
  `val_s1_v2` (bound ratio median 1.52, E-17). Imitation must stay a warm start that RL can
  leave (D-31 (2)). (2) Under the `share` penalty a failed episode can cost less than the best
  known plan (247 = 89 + 2 × 79 here), so the D-26 test bar no longer applies; replaced per
  D-32. (3) A better best-known for `val_s1_v2` is cheap to get (greedy start + finish); the
  answer keys are unchanged for now.

### E-20 (2026-10-26) Copy test with hints and the sharing teacher: passes the bar
Commits `333de6b`, `b2bb9ea` (SPEC 0.25), `scripts/imitation_check.py problems=1000 epochs=20
eval_every=5`, seed 0, Mac one core, 17 min. Same setup as E-15 run 2 except: hint columns
(D_cand 27), teacher = sharing pass (mean gap to best known −13.3% on val_s1, −2.9% on val_s2),
`share` penalty in the eval env. "Mix agreement" = agreement on the teacher's Mix steps only.

| | E-15 run 2 (no hints, construction teacher) | E-20 |
|---|---|---|
| train agreement | 0.64 (30 epochs) | **0.93** |
| s1 mix agreement (unseen) | ~0.20–0.23 first mix (E-16) | 0.63–0.74 (all mixes) |
| s2 mix agreement (unseen) | ~0.06–0.10 first mix | **0.87–0.92** |
| s1 greedy success | 22–35% | 70% / 70% / 67.5% / **95%** (epochs 5/10/15/20) |
| s2 greedy success | 0–2.5% | 37.5% / 67.5% / 67.5% / **72.5%** |
| plans cheaper than best known (s1 / s2, epoch 20) | 0 / 0–1 | **12 / 6** |

Mean gap on successes at epoch 20: s1 +4.6%, s2 −3.4% (to the old best known).
- **Reading.** The hints were the missing information: on mixtures, agreement went from
  about 1 in 10 to 9 in 10 and greedy success from 0 to 72.5%. The D-31 pass bar (s1 ≥ 90%, s2
  well above 0) is met at epoch 20. **Caveat:** s1 success sat at 67.5–70% for epochs 5–15 and
  jumped to 95% only at the last grading, with s1 mix agreement flat at ~0.70; on 40 problems
  one grading is noisy, so s1 is borderline, not settled. The s1 misses are likely where the
  teacher itself is not unique or not best (E-19). Next: warm start + PPO (step 2), which can
  also fix what imitation leaves.
- *s1 result corrected by E-21: the 95% was noise; s1 copies at about 70–77%.*

### E-21 (2026-10-26) Copy test repeated on the workstation, and the teacher ablation
Same script and seed as E-20 (`scripts/imitation_check.py problems=1000 epochs=20 eval_every=5`),
commit `bc93a7b`. (a) **Workstation rerun** (CPU, 8 threads, `outputs/imitation/s12`, the network
step 2 starts from): identical demonstrations (teacher gaps −0.133 / −0.029, 9,297 steps). (b)
**Ablation** on the Mac (background priority): hints on, **old teacher** (`teacher=construction`).

| Greedy success, epochs 5 / 10 / 15 / 20 | s1 | s2 | cheaper than best known at 20 (s1 / s2) |
|---|---|---|---|
| E-20, Mac, sharing teacher | 70 / 70 / 67.5 / 95% | 37.5 / 67.5 / 67.5 / 72.5% | 12 / 6 |
| (a) workstation, sharing teacher | 72.5 / 67.5 / 70 / 77.5% | 55 / 60 / 67.5 / 65% | 12 / 6 |
| (b) Mac, construction teacher | 70 / 65 / 70 / 72.5% | 47.5 / 70 / 72.5 / 62.5% | 8 / 3 |
| E-15, no hints, construction teacher | 22–35% | 0–2.5% | 0 / ≤1 |

Mix agreement at epoch 20: (a) s1 0.71, s2 0.90; (b) s1 0.66, s2 0.90. Mean gap on successes at
epoch 20 (to the old best known): (b) s1 −3.3%, s2 +1.9%.
- **Reading.** (1) **The hint columns are the cause** of the jump from E-15: with the old
  teacher they give the same success as with the sharing teacher, on both stages. The sharing
  teacher's contribution is cost: more plans cheaper than best known (12 / 6 vs 8 / 3). (2)
  **E-20's 95% on s1 was noise** in one 40-problem grading: imitation alone copies s1 at about
  70–77% and s2 at about 60–70%. So the D-31 copy bar is met on s2 and missed on s1 (≥ 90%);
  s1 still rose from 25–35%. Step 2 (PPO from the network of (a)) is where s1 must clear 90%;
  the remaining s1 misses are likely where the teacher's move is not unique or not best (E-19).

### E-22 (2026-10-26) Warm start + PPO on stages 1–2 (step 2)
Commit `bc93a7b` (SPEC 0.26), workstation, `outputs/warm/mixed_s0`, seed 0. PPO started from the
E-21 (a) imitation network (`train.init_from=outputs/imitation/s12/imitation.pt`). Imitation term
on sharing-pass demonstrations, weight 1.0 falling linearly to 0 at 1M steps (update ~245), then
pure PPO to 3M (732 updates). `regime=mixed regime.num_stages=2` (s1 and s2 half and half, no
promotions; not a regime test), `costs=geometric`, `reward_scale=0.01`, share penalty and hint
columns (SPEC 0.25), `workers` collector, ~700 env steps/s, about 75 min. Greedy grading every 25
updates on `val_s1_v2` and `val_s2_v2` (40 unseen problems each); final grading adds
`heldout_combo_v2`.

| Update (imitation weight) | 25 (0.9) | 100 (0.59) | 200 (0.18) | 250 (0) | 325 | 375 | 425 | 550 | 725 |
|---|---|---|---|---|---|---|---|---|---|
| s1 success | 97.5 | 97.5 | 97.5 | 100 | 100 | 100 | 100 | 100 | 100 |
| s1 gap to old best known | −1.8 | +1.4 | −5.2 | −7.3 | −10.1 | −10.3 | −9.3 | −16.8 | −16.0 |
| s2 success | 82.5 | 85 | 92.5 | **97.5** | 92.5 | 77.5 | 72.5 | 75 | 85 |
| s2 gap to old best known | +0.9 | +1.2 | +1.2 | +10.7 | +8.5 | +3.6 | +0.2 | +2.5 | +0.1 |

(%; gap is the mean over solved problems. The teacher's gap is −13.3% on s1 and −2.9% on s2.)
Training at the end: success 91–94%, approx_kl 0.001–0.005 (learning rate annealed to 0),
explained variance 0.88–0.89.

**Final grading, agent vs the sharing-pass teacher per problem** (`outputs/vs_teacher.py`, not
committed; checked on the Mac by grading the teacher against itself):

| Set | Solved | Agent / teacher on solved: cheaper / equal / dearer | median, mean, min, max |
|---|---|---|---|
| s1 | 40/40 | 7 / 19 / 14 | 1.000, 0.978, 0.36, 1.53 |
| s2 | 34/40 | 8 / 12 / 14 | 1.000, 1.035, 0.81, 1.58 |
| held-out cell | 20/40 (50%) | not compared | |

- Largest wins: s1 `val_s1-024` 77 vs 213, `-003` 209 vs 402, `-007` 77 vs 144; s2 `val_s2-007`
  373 vs 458, `-039` 293 vs 358. Largest losses: s1 `-018` 205 vs 134, `-016` 455 vs 325; s2
  `-023` 459 vs 291, `-028` 845 vs 635.
- s2 failures (status `failed`): `val_s2-000, -004, -016, -019, -021, -037`, teacher costs
  481–564, all among the set's dearest problems.
- **Reading.** (1) **The warm start unblocks learning.** Pilot 2 reached s1 38–42% and s2 0% in
  10M steps; this run is at s1 97.5% and s2 82.5% from the first grading (100k steps). (2) **The
  D-31 pass bar is met:** s1 ≥ 90%, s2 well above 0, and plans cheaper than the teacher on
  some problems (7 s1, 8 s2). (3) **On s1, RL improved on the teacher after imitation ended:**
  the mean gap moved from about −5% to −15/−17%, past the teacher's −13.3%. It is a mean, not
  a uniform win: the agent is dearer on 14 of 40 problems and much cheaper on a few. (4) **s2
  decays after imitation ends.** It peaks at 97.5% at update 250, just after the weight reaches
  0, and stays at 92.5% to update 325; from update 375 it falls to 72.5–85% and does not
  recover. Its cost does not improve on the teacher (mean ratio 1.035 on solved problems). One
  40-problem grading has a noise of about ±6 points, but the drop is sustained over 15
  gradings. (5) **Zero-shot held-out cell: 50%** (dilution + many targets + demand + storage,
  none of stages 3–5 seen in training). Its cost is not yet compared.
- **Open (not tested):** why s2 decays. Candidate causes: s1 dominating the shared update once
  imitation stops; cost-cutting moves learned on s1 that break long mixture plans near the step
  limit; ordinary PPO drift without a teacher anchor. Status of the 6 failures (truncated vs
  dead end) and their plans not yet inspected. One seed only.

### E-23 (2026-10-26) Teacher against optima and bounds on s1/s2; what the s2 failures share
Scratch probes `teacher_vs_bound.py`, `train_lengths.py` (session scratchpad), SPEC 0.26, Mac
background priority. Teacher = the sharing pass.
- **Stage 1 references.** `val_s1_v2` has 3 proved optima and 37 intervals [lower bound, best
  known]. The teacher equals the optimum on all 3. Against the bound: teacher median 1.17, p90
  3.12, max 7.09, within 1.10× on 16/40 (old best known: 1.52 / 3.45 / 7.96, 13/40). Since the
  teacher is optimal on all 10 small proved s1 problems (E-17), most of the excess over the
  bound is bound looseness; but E-19 and E-22 found plans 2–3× cheaper than the teacher on a
  few large-denominator problems (`val_s1-024` 77 vs 213), so the teacher is far from optimal
  there. Best known is our own construction; no published heuristic is implemented yet (tier
  3).
- **Stage 2 references.** No proved optima; teacher / bound median 2.94, within 1.10× on 3/40.
- **The 6 s2 failures of E-22 are the 6 longest teacher plans:** 41, 38, 24, 24, 24, 23 steps
  (step limits 82, 76, 48, 48, 48, 46); every other s2 problem's teacher plan is ≤ 21 steps
  (median 10). They span F = 4–6 and M = 3–8, so length, not fluid count, is what they share.
- **Training exposure:** of 300 freshly drawn s2 training problems, teacher plans have median
  12 steps, p90 24, max 49; 10.7% are ≥ 23 steps (about 5% of all training episodes, since s2
  is half the mix).
- **Reading (not yet tested):** the decay after imitation ends hits long-horizon mixtures.
  Whether they are truncated or reach dead ends, and where the agent leaves the teacher's
  route, needs the final agent (`agent.pt`) replayed on them.

### E-24 (2026-10-26) Replaying the stage 2 failures: hoarding and dithering
Scratch probe `s2_replay.py` (session scratchpad; run on the workstation as
`outputs/s2_replay.py`, traces in `outputs/s2_replay.json`), SPEC 0.26. Greedy replay on
`val_s2_v2`; at every step the agent's move and probability, the probability it gave the
teacher's move while still on the teacher's route, and the projected total = cost so far + the
sharing pass's finish from the state reached. Teacher move counts from `share_plan`.
- **Warm-start agent (E-22, final weights): 34/40, the same 6 failures as E-22.** All 6 are
  truncated at the step limit (48–82 steps, twice the teacher's plan), with one droplet of
  demand left; none is a dead end.

  | Problem | Teacher steps | Agent moves: res-res mix / mixes with a droplet / discards | Teacher: res-res / with a droplet / discards | Droplets on chip at the end | Mean p of chosen move | Projected start → end |
  |---|---|---|---|---|---|---|
  | val_s2-000 | 24 | 7 / 41 / 0 | 3 / 12 / 8 | 25 | 0.31 | 481 → 1010 |
  | val_s2-004 | 24 | 7 / 39 / 2 | 3 / 10 / 10 | 14 | 0.46 | 505 → 842 |
  | val_s2-016 | 38 | 8 / 67 / 1 | 3 / 16 / 18 | 11 | 0.61 | 524 → 682 |
  | val_s2-019 | 23 | 8 / 38 / 0 | 5 / 10 / 7 | 19 | 0.32 | 520 → 1069 |
  | val_s2-021 | 41 | 6 / 76 / 0 | 4 / 19 / 17 | 11 | 0.64 | 564 → 696 |
  | val_s2-037 | 24 | 4 / 41 / 3 | 5 / 9 / 9 | 10 | 0.34 | 544 → 585 |

  Solved problems, for comparison: steps / limit median 0.37 (max 0.75), repeated states 0,
  mean p of the chosen move median 0.84. Both solved and failed episodes leave the teacher's
  route early (solved: median step 2, max 9; failed: step 0–2), so leaving the route is not
  the failure.
- **Step by step:** after leaving the route the agent makes mix after mix with droplets on
  chip, almost never discards, and the projected total rises by about 1 per step (one mix's
  cost; the planner's finish from the state barely moves). Its moves neither build toward the
  target nor destroy what is there; it never commits to finishing.
- **Copy-test network (E-20 weights) on the same set, for comparison:** 29/40; all 11 failures
  truncated with one droplet left, but by **looping** (mix, discard, the same state again; 7–35
  repeated states, about half the moves discards). RL replaced looping with hoarding.
- **A reward inconsistency found while reading this:** on success the engine charges every
  droplet left on chip as waste (`rules.apply`), but the `share` failure penalty uses
  `finish_from`, which does not charge the leftovers of its completion (SPEC 10.3). So in a
  failed episode the droplets the agent hoarded are never charged, while discarding them costs
  waste at once. Waste weighs only 1 per unit, so the size of the effect is unknown; it points
  the same way as the behaviour seen.
- **Reading (hypotheses, not tested):** (1) RL learned to avoid discards (they cost now);
  on long mixtures droplets pile up, the candidate set grows with every droplet pair, and the
  policy spreads its probability thin (mean p 0.31–0.64) and drifts; (2) the uncharged
  leftovers in the failure penalty make hoarding free in episodes that fail; (3) without the
  imitation anchor nothing pulls the policy back toward the teacher's discard-heavy plans, which
  fits s2 holding up to update 325 and decaying after.

### E-25 (2026-10-26) Did RL learn to avoid discarding? (experiments D1–D4 of D-33)
Scratch probe `waste_diag.py` (session scratchpad; run on the workstation as
`outputs/waste_diag.py`), SPEC 0.26. RL agent = E-22 final weights
(`outputs/warm/mixed_s0/checkpoints/agent.pt`); copy network = E-21 (a)
(`outputs/imitation/s12/imitation.pt`), the weights the RL run started from. Greedy play.

| D1: discards per move / mean peak droplets on chip / success | val_s1_v2 | val_s2_v2 |
|---|---|---|
| Teacher (sharing pass) | 0.175 / 2.3 / 100% | 0.341 / 2.7 / 100% |
| Copy network | 0.295 / 2.2 / 78% | 0.393 / 2.8 / 65% |
| RL agent | **0.000** / 2.8 / 100% | **0.026** / 6.8 / 85% |

| D2: mean probability of the teacher's move, on the teacher's own states | where the teacher discards | mixes | delivers |
|---|---|---|---|
| s1, copy network (n = 34 / 120) | 0.851 | 0.676 | 0.966 |
| s1, RL agent | **0.000** | 0.736 | 1.000 |
| s2, copy network (n = 182 / 312) | 0.958 | 0.853 | 0.975 |
| s2, RL agent | **0.041** | 0.606 | 1.000 |

- **Reading.** RL training removed discarding almost entirely. On identical states, the
  probability of the teacher's discard fell from 0.85–0.96 (the network RL started from) to
  0.00–0.04, while mixes and deliveries kept or gained probability on s1. This is a learned
  aversion, not an inherited habit. On s1 it costs nothing (100% solved, and leftovers are
  charged at the end anyway); on s2 it coincides with the pile-up (peak 6.8 droplets vs the
  teacher's 2.7) and the failures. Mix agreement on s2 also fell (0.853 → 0.606).
- D3 (janitor) crashed on its first use: the env merges identical droplets into one Discard
  candidate, so a discard must be matched by droplet type, not uid. Fixed in the probe; D3 and
  D4 pending.
- **D3 and D4 (added later the same day).** D3, janitor capped at the teacher's peak droplets
  on chip, step limit unchanged: rescued 1 of the 6 s2 failures (`val_s2-004`, cost 583 vs the
  teacher's 505); the other 5 stayed truncated with peaks of 4–6, at costs of 669–3,360. The
  janitor's forced discards (10–33 per episode) used the same step budget as the agent's own
  moves (`val_s2-000`: 21 forced + 27 agent = the 48-step limit), and it removes droplets the
  agent may have meant to use, so **D3 is inconclusive**. A fair version (step limit ×1 or ×2,
  janitor off or on) is written (`d3_fair.py`), not yet run. D4, leftover waste the `share`
  penalty does not charge at truncation: 17–62 units, **2.0–12.1% of the penalty charged**
  (median about 4%): a real inconsistency but too small to explain the behaviour on its own.

### E-26 (2026-10-26) Zero-shot: the stage 1–2 agent on stage 3 (partial)
Scratch probe `zero_shot.py` (workstation `outputs/zero_shot.py`), E-22 final weights, greedy.
The run stopped after `val_s3_v2` (F-16); `val_s4_v2`, `val_s5_v2` and `heldout_combo_v2` are
pending (the earlier E-22 final grading gave the held-out cell 50%).

| `val_s3_v2` (demand > 1, never trained) | solved | agent / teacher on solved (median) |
|---|---|---|
| dilution, one target, several droplets | 19/20 | 1.03 |
| mixture, one target, several droplets | 13/20 | 1.32 |
| all | **32/40** (80%) | 1.10 (mean 1.32; cheaper 4, equal 6, dearer 22) |

- Agent / bound median 1.45 (teacher 1.25). All 8 failures were truncated, with a mean of **15–17
  droplets left on chip**: the same pile-up as on s2 (E-24, E-25).
- **Reading.** Demand transfers well for dilutions without training; mixtures with demand break
  in the same way as long s2 mixtures. The pile-up is not specific to s2.
- **The other sets (added later the same day, after the probe costed the teacher with
  `rules.replay`; the s3 numbers repeated exactly).** Every failure was truncated, none a dead
  end.

  | Set (never trained) | Solved | Agent / teacher on solved (median) | Droplets left in failures |
  |---|---|---|---|
  | `val_s4_v2` dilution, many targets, several / one droplet | 4/10, 7/10 | 1.88, 1.39 | 19.0, 23.0 |
  | `val_s4_v2` mixture, many targets, several / one droplet | **0/10, 0/10** | — | 30.3, 20.5 |
  | `val_s5_v2` dilution, one target (storage limited), several / one droplet | 5/6, 5/6 | 1.02, 1.01 | 0, 0 |
  | `val_s5_v2` dilution, many targets, one droplet | 2/6 | 1.74 | 7.0 |
  | `val_s5_v2` mixture, one target, several / one droplet | 1/6, 3/6 | 1.67, 1.00 | 8.2, 8.7 |
  | `val_s5_v2` mixture, many targets, several / one droplet | **0/6, 0/6** | — | 9.3, 8.0 |
  | `heldout_combo_v2` dilution, many targets, several droplets, storage limited | 20/40 | 1.40 | 7.0 |

  Totals: s4 11/40, s5 16/42, held-out 20/40. Agent / bound medians: s4 2.07 (teacher 1.46), s5
  1.49 (teacher 1.78), held-out 1.59 (teacher 1.09).
- **Reading (whole set).** What transfers without training: single-target dilutions, with
  demand or a storage limit, at the teacher's cost (1.01–1.03). What breaks: every mixture cell
  with many targets (0/32) and most single-target mixtures under storage; many-target
  dilutions half work but cost 1.4–1.9× the teacher (no sharing, which was never trained).
  Failures always run out of steps with droplets piled up (7–30; fewer where storage caps
  them).

### E-27 (2026-10-26) D3, fair version: a clean chip or more steps do not rescue the s2 failures
Scratch probe `d3_fair.py` (workstation `outputs/d3_fair.py`), E-22 final weights, the 6
`val_s2_v2` failures. 2 × 2: step limit ×1 or ×2, janitor (discard droplets the planner's finish
would not use whenever the chip holds more than the teacher's peak) off or on. Cost = plan cost
when the episode ended.

| Problem (teacher cost, peak) | ×1, no janitor | ×2, no janitor | ×1, janitor | ×2, janitor |
|---|---|---|---|---|
| val_s2-000 (481, 3) | trunc 754, peak 24 | trunc 541, peak 14 | trunc 1,642, forced 21 | trunc 4,471, forced 43 |
| val_s2-004 (505, 3) | trunc 642, peak 13 | trunc 376, peak 15 | **success 583**, forced 10 | trunc 1,552, forced 44 |
| val_s2-016 (524, 4) | trunc 385, peak 14 | trunc 405, peak 15 | trunc 817, forced 33 | trunc 1,608, forced 70 |
| val_s2-019 (520, 3) | trunc 597, peak 19 | trunc 615, peak 19 | trunc 3,360, forced 21 | trunc 6,225, forced 44 |
| val_s2-021 (564, 4) | trunc 240, peak 11 | trunc 377, peak 15 | trunc 669, forced 28 | trunc 1,788, forced 52 |
| val_s2-037 (544, 3) | trunc 320, peak 13 | trunc 320, peak 10 | trunc 2,127, forced 21 | trunc 2,519, forced 40 |
| Solved | 0/6 | 0/6 | 1/6 | 0/6 |

- **Reading.** (1) **Clutter is not the cause:** with the chip kept at the teacher's size and twice
  the steps, 0 of 6 finish. The janitor's discards grow with the budget (40–70) and costs
  explode (up to 6,225): the agent re-makes the droplets the janitor removes. (2) **More time
  is not the cause:** with twice the steps and no janitor, 0 of 6 finish. (3) **The agent does
  not commit:** after a full budget, without the janitor, it has spent only 240–754, often less
  than the teacher's whole plan (481–564), so it is not wasting money; it avoids the moves that
  make progress. Hoarding is a symptom. With E-25 (RL removed discarding) and D4 (uncharged
  leftovers only 2–12% of the penalty), the evidence does **not** support the up-front waste
  charge as the fix for these failures. The open cause is long-horizon: on long mixtures the
  agent does not take the costly steps that lead to the target. The same failure shows on
  every untrained mixture cell of stages 3–5 (E-26).

### E-28 (2026-10-27) Headroom above the sharing pass (plan 2.0, D-34)
`scripts/headroom_share.py` at commit `1b56707` (SPEC 0.26), workstation, 30 workers,
`which=e2,e3,val exact=e2,e3 seconds=600 orders=32`, agent = E-22 final weights. Records in
`notes/headroom/records.jsonl` (workstation; to be copied), log `outputs/headroom.log`. Producers
per problem: `share` (the teacher), `share_look3`, `share_orders` (4 + 32 random target orders),
the greedy agent; then exact search seeded with the cheapest plan (small and medium sets only).
Gap = share ÷ optimum − 1 on proved problems; gain = (share − best found) ÷ share.

- **H1 proofs.** Exact search ran on the 379 E2/E3 problems with no optimum on record: 155
  proved, 224 timed out, 58 found a plan cheaper than every producer. E2 now has **220 of 399**
  proved (65 before); E3 still 0 of 45.
- **Small problems (E2), 220 proved:** the sharing pass is at the optimum on 141 (64%); gap mean
  4.9%, median 0.0%, max 301%; above 2% on 27 (12%). Cheaper plans than share on 122 of 399, by
  exact search 57, lookahead 51, more orders 10, agent 4.
- **Cells with headroom by the rule fixed in advance** (plan 2.0):

  | Set, cell | proved | share at opt | gap mean / max | gain median (improved) | by |
  |---|---|---|---|---|---|
  | e2 dil-many-d1-loose | 6 | 4 | 5.5 / 31.0 | 0.6 | look 6, search 2, orders 1 |
  | e2 dil-many-d1-tight | 13 | 5 | 13.6 / 48.6 | 15.4 | search 5, orders 4 |
  | e2 dil-one-d1-tight | 17 | 12 | 7.3 / 88.9 | 12.3 | search 2 |
  | e2 mix-many-d1-tight | 10 | 7 | 8.2 / 50.0 | 2.8 | look 3, search 2, orders 1 |
  | e2 mix-many-dN-tight | 8 | 4 | 8.6 / 37.6 | 0.4 | look 5, search 3, agent 1 |
  | e2 mix-one-d1-loose | 7 | 6 | 43.0 / 301.0 (one problem) | 75.1 | search 1 |
  | e3 mix-many-dN-tight | 0 | – | – | 5.3 (4 of 5; median over all 5.2) | look 2, orders 2 |
  | val_s5 dilution-many-single-limited | 0 | – | – | 10.4 (4 of 6; all 9.1) | orders 4 |

  No other cell meets the rule; in every cell the median gap is about 0.
- **Medium and val sets (no proofs):** cheaper plans on e3 35/45 (median gain over all 0.3%,
  max 15.2%), held-out 35/40 (3.2%, max 23.7%), val_s4 26/40 (1.6%, max 19.1%), val_s5 11/42
  (0.0%, max 24.3%), almost all by `share_look3` or `share_orders`. **The agent's wins are
  where no planner variant finds anything:** val_s1 7/40 (median gain 26.9%, max 63.8%), val_s2
  8/40 (12.6%, max 18.6%), val_s3 mixture 3/20 (15.4%, max 40.7%); exact search was not run on
  the val sets.
- **Still uncertified:** many-target mixtures on val_s4/s5 stay at 1.65–3.58× the bound, with
  22–72 units of waste in the sharing pass's plan (median, problems nothing improved).
- **Reading.** (1) **Headroom is sparse but large:** the sharing pass is optimal on most small
  problems, and a minority (12% of proved) is 2–90% off; the cells that qualify are mostly
  **tight storage** (5 of 8) and **many-target** ones (6 of 8). (2) **Much of what is found is
  taken by cheap planner variants** (more target orders, lookahead 3): any learned method
  must be compared with the best of those, not with the plain sharing pass. (3) **Search and
  the agent find what the variants do not:** exact search on small problems (57), the agent on
  single-target s1–s3 problems (gains 13–64%). (4) The paper's class at medium and large size
  stays uncertified; only its small tight-storage cells have proved headroom.
  **Unchecked:** the 301% gap (`mix-one-d1-loose`, one problem) is a single outlier that drives
  that cell's verdict; to be inspected from the records before it is used.
  **Checked the same day:** real. `mix-one-d1-loose-14`: the sharing pass draws 5 sample units
  (cost 385); the proved optimum, replayed and validated, draws 1 in 3 mixes (cost 96). The
  other gaps above 50% are `dil-one-d1-tight-1` (136 vs 72, the blend case of E-17) and
  `mix-one-d1-tight-7` (234 vs 151). The sharing pass returned a plan on all 686 problems.
- **Planner coverage of the benchmarks (checked the same day):** the generator keeps only
  problems a construction can solve (`generators/sampler.py`, feasibility witness), and the
  env refuses problems its failure penalty cannot price. At our ranges this almost never
  binds: 1 draw discarded across the six val sets (in `val_s5_v2`), 3 of 48 in E3 (mixtures at
  storage 2). So no benchmark problem is out of the planner's reach.

### E-29 (2026-10-27) Mini literature benchmark, stages 1–2 (plan 2.4, D-36)
Branch `claude/lit-bench-b3e8e4` (commits `4da0722`, `ec73f15`, `b7bafe4`, `7329590`; SPEC 0.28 on the
branch; merged into `main` the same day as SPEC 0.29), `notes/lit_bench/results.md` and
`selection.md`. Five methods
implemented from their PDFs, no new dependency (solver calls replaced by exhaustive search):
DFM and FacDA (Kundu et al., TCAD 2022), Generic (Poddar et al., TCAD 2022), DFMM (Kundu & Roy,
DSD 2022), MRCM (Liang et al., ASP-DAC 2019). Paper checks: FacDA matches all 8 FacDA rows of
Poddar's Table III; Generic 7 of 8 (31/64 differs); MRCM Fig. 3(a) exactly (under Fig. 3(b)'s
weights we find a tree costing 19 vs the paper's 20). Mac run, 436 problems; agent = E-22,
stored results, so only on the val and E2 sets so far (the new sets need the workstation).
Ratio = cost ÷ best planner (the three share variants coincide on one-target problems).

| Set | Method | Accepted | Mean ratio | Cheaper / equal / dearer |
|---|---|---|---|---|
| val_s1 | FacDA | 30/40 | 1.095 | 9 / 5 / 16 |
| val_s1 | MRCM | 27/40 | 1.006 | 10 / 13 / 4 |
| val_s1 | agent | 40/40 | 0.978 | 7 / 19 / 14 |
| val_s2 | MRCM | 17/40 | **0.658** | 13 / 4 / 0 |
| val_s2 | DFMM | 15/40 | 0.974 | 8 / 2 / 5 |
| val_s2 | agent | 34/40 | 1.035 | 8 / 12 / 14 |
| fresh s2 | MRCM | 41/100 | 0.783 | 29 / 9 / 3 |

- **Proved optima (E2):** s1, every method within 0.1% of the optimum except Generic (1.239);
  our planner 1.027, agent 1.045. **s2 (7 problems): MRCM 1.018, our planner 1.430, agent
  1.425.**
- **Reading.** (1) Stage 1: the best published dilution methods (FacDA, MRCM) are level with
  our planner on average; DFM, Generic, DFMM are dearer (1.17–1.73). The agent is level too.
  (2) **Stage 2: our planner, the teacher, is weak on single-target mixtures.** MRCM, a
  cost-weighted search over mixing trees, draws about half the sample units and half the waste
  (val: 1.9 vs 3.8 sample, 5.6 vs 11.0 waste), and the agent inherits the planner's level
  (1.024 on MRCM's problems). This revises E-17 and E-28: on proved s2 problems the sharing pass
  looked fine only because just 2–7 were proved. (3) MRCM covers under half of s2 (exact
  targets only, its intermediates' denominators must shrink, a search budget), so the claim is
  "cheaper on what it takes".
- **Workstation run with the agent on every set (added the same day, commit `7329590` on the
  branch, `runs/e22/`; costs equal the Mac run and the stored E-22 results).** Agent vs best
  planner: fresh s1 100/100 solved, mean 0.971 (cheaper 21 / equal 47 / dearer 32); paper s1
  129/129, 0.982 (11 / 72 / 46), against MRCM 0.961 and FacDA 0.973 there; fresh s2 88/100
  solved (12 fail), 1.003 (17 / 31 / 40), against MRCM 0.783 on the 41 it takes (agent 0.970
  on those). On the papers' 10 proved s1 problems the agent is at 1.005 of the optimum. The
  fresh draws may overlap the agent's training problems; the val and paper sets are clean.

### E-31 (2026-10-27) Can the hint come from the problem alone? (Q-105)
Scratch probe `exact_hint_probe.py` (session scratchpad), SPEC 0.27 code, Mac background
priority. Distance = fewest mixes from a droplet (composition, volume) to the target's aim,
worked back from the aim with no planner: each mix adds one pure fluid ("chain", depth D) or
also a premix of two pure fluids ("premix", counted as 2 mixes). Measured per target: table
build time and size (caps 300k entries, 20 s); share of the teacher's mixes the table covers;
how often the teacher's mix has the smallest distance among the mix candidates; share of mix
candidates with a value.

| Set, variant | targets | time median / max | size median / max | teacher mixes covered | teacher at smallest | candidates with a value |
|---|---|---|---|---|---|---|
| val_s1, chain D2 (today's chain hint) | 40 | 2 ms / 0.02 s | 69 / 534 | 86% | 79% | 41% |
| val_s1, chain D3 | 40 | 12 ms / 0.24 s | 276 / 3,869 | 93% | 85% | 73% |
| val_s1, chain D4 | 40 | 87 ms / 2.0 s | 898 / 12,759 | **100%** | 85% | 86% |
| val_s1, chain D5 | 40 | 0.25 s / 9.3 s | 2,853 / 17,085 | 100% | 85% | 87% |
| val_s2, chain D4 | 12 | 46 ms / 4.2 s | 816 / 39,162 | **29%** | 28% | 8% |
| val_s2, premix D3 | 12 | 0.17 s / 20 s (1 cap) | 1,110 / 17,479 | 30% | 30% | 6% |
| val_s2, premix D5 (4 problems) | 4 | 17 s / 20 s (3 caps) | 221k / 300k | 44% | 36% | 19% |

MRCM's intermediates on val_s2: 4 of 28 covered (chain D4), 5 of 28 (premix D3).
- **Reading.** (1) **Dilutions: yes.** A depth-4 chain covers every teacher mix on val_s1 in
  under 0.1 s per target (cached), with no planner. (2) **Mixtures: no, not this way.** Even
  premixes at depth 5 cover under half of the teacher's mixes and almost none of MRCM's, and
  the search hits its caps: a mixture of F fluids needs blends of intermediates, and the
  backward search over blends explodes. A planner-free hint for mixtures needs another idea
  (an exact lower bound on mixes left, or a constructive method's recipes, which is a planner
  again). (3) Built as SPEC 0.28 `hint_source: problem` (depth-4 chain in the recipe columns)
  for a copy-test comparison on stages 1–2 against the planner's hints.

### E-119 (2026-11-23) MRCM budget and blend partners inside the search: level at equal time; 2,000,000 and 4 kept as a time trade and a flat optimum; Q-165 closed
coe9, commit `4e8738c`, dev subset of 110, 900 s CPU, 36 workers: `ablation.py
runs=leaf_mrcm_budget4x,leaf_mrcm_budget16x,leaf_blend2,leaf_blend8` → `outputs/ablation/night1.jsonl`
(log `budget.log`); read against the file's v3 run, final cost and cost at the same CPU second.
- **MRCM budget, final cost.** 4x 0.996 [0.978, 1.011], level; 16x 0.955 [0.923, 0.986], level
  overall, better on mixtures (0.895, 16 better / 9 worse). But 16x overshoots the cap: mixtures
  median search 1,322 s, max 8,382 s (v3 901 / 1,161 s); 4x max 3,225 s.
- **MRCM budget at equal time (900 s).** 4x **1.003**, 16x **0.991** (mixtures 0.987, reaching
  v3's 900 s cost on 53% vs v3's 97%). By group both: s1-s2 0.988, s3 0.966 (the one gain, the
  same at 4x and 16x, from 120 s on; CI [0.90, 1.01]), s4-s5 1.013 / 1.009, mixtures 1.022 / 0.987.
  So the planner's 5.6-8.3% (E-118) does not survive inside the search: the search already
  reaches most of what a bigger MRCM tree finds, and the bigger tree costs leaves (mixtures
  median 147 / 2 leaves vs 313). 2,000,000 justified as a time trade (case (b)), with s3's 3.4%
  stated.
- **Blend partners.** 2: 1.009 overall, s4-s5 **1.019 worse**; 8: 1.013 level (mixtures 1.046),
  1.012 at 900 s. Fewer is dearer, more gains nothing: 4 is a flat optimum (case (a)).
- Q-165 closed: neither change makes method-v3 cheaper at 900 s.

### E-121 (2026-12-04) Split bug: a half that arrives early was not checked while it waits; fixed (SPEC 0.57), E-120 unchanged

coe9, `grid_time.py free=1 min_targets=8 sets=val_s4_v2,val_s5_v2 sizes=30,60 units=5 turns=1
splits=1` on commit `5bf776f` (SPEC 0.56): the run crashed in `validate_run` and wrote no line
(`outputs/routing_gap/coe9_pilot_split056.log`): val_s4-001, construction plan, 30 x 30: "bodies
-134 and 33 too close at tick 146". Reproduced on the Mac: 4 of 8 runs of val_s4-001 (4 producers
x 2 chips) broke the same rule, each a half beside another droplet.
- **Cause.** A* checks a droplet only up to the tick it reaches its goal. A half reached its goal
  corner at 143 and waited for its twin until the merge at 154; body 33 (3 x 3, routed in an
  earlier call) came within spacing at 146-147. The plain trip of the same droplet arrives at 158,
  after body 33 has gone, so the same gap in plain routing did not bite here: halves are smaller
  and faster and arrive early.
- **Fix.** `_halves` keeps a split only if each half keeps `spacing` from every other body (at
  t - 1, t, t + 1, exemptions as the checker) and stays out of active regions from its arrival to
  the merge (`router._waits`); otherwise that order fails. Plain trips unchanged. Regression test
  `test_a_half_that_arrives_early_waits_clear_of_traffic` fails without the check.
- **After.** val_s4-001: all 8 runs validate. E-120's 18 executor runs redone: every makespan and
  split count the same as before (the fix only removes splits that broke spacing, and none of
  those 18 had one). Full suite 1120 passed.
- Next: rerun the coe9 split pilot on the fixed code.

### E-120 (2026-12-04) Splitting on the way (2 -> 1 + 1, D-102): about 60% of the paper's gain on its chips; up to 22% shorter runs on our plans

Mac, uncommitted working tree after `fa5778b`, SPEC 0.56 (`splits: true`, turns on; tests in
`tests/pipeline/test_grid.py`; scratch scripts for the run sample). Halves leave from the corners
of the footprint and merge at the goal, routed one after the other, both orders tried.
- **The Dijkstra paper's five chips** (Nakamura et al. 2026, Figs. 8-12, 1 x 2 droplet): split
  route 9, 9, 10, 11, 17 units; the paper's joint optimum with splitting 8, 7, 9, 10, 15;
  without splitting 10, 11, 14, 16, 24. We get 19 of its 31 units of gain (61%). The rest
  needs the two halves planned together (the paper searches pairs of cells) or splitting and
  merging mid-way; a learned joint router could take it. With only the first order tried,
  exp2 found no split at all (the first half moved where the second could not get clear of it
  in the split tick).
- **Executor runs** (sharing-pass plans of val_s3-s5_v2, first 3 each, 30 x 30 and 60 x 60,
  u5): all 18 validate with splitting on. Makespan with / without: 30 x 30: 369/384, 260/294,
  402/460, 223/223, 503/554, 278/283, 241/241, 356/356, 200/220; 60 x 60: 534/550, 340/434,
  635/766, 286/286, 777/839, 396/416, 392/392, 486/486, 330/379. Shorter on 11 of 18, up to
  22% (val_s3-001, 60 x 60), never longer here; 1-32 splits per run. Routing time up to ~4x
  (val_s3-002, 60 x 60: 3.5 s -> 13.3 s), from routing both halves in both orders.
- Not yet measured: the pilot sets (s4-s5 with >= 8 targets, `grid_time.py splits=1`) against
  E-98, and splitting under the A* replanning baseline of the gym.

### E-118 (2026-11-22) Planner curves (J6): split-tree extra steps flat; blend partners 4 near saturation; the MRCM budget does not saturate (16x 8.3% cheaper, mixtures 20%)
coe9, commit `d338c99`, val sets (322 problems), plain and MRCM bases: `justify_planner.py`
curves → `outputs/ablation/j6.jsonl` (logs `curves_plain.log`, `curves_mrcm.log`); read with
`summary=outputs/ablation/j6.jsonl`. Planner alone, no search; ratios to the base (ours).
- **Split-tree extra steps (ours 4).** 1, 2, 3, 5, 6, 8: identical cost on every problem, both
  bases (1.0000, worse/better 0/0); saturates at 1. The tree never needs more than one extra
  step on these sets; 4 costs nothing (time ratio 0.8-1.0). Flat, case (a).
- **Blend partners (ours 4).** Plain base, all: 0 1.025 (worse), 1 1.016, 2 1.010, 3 1.003, **4**,
  6 0.995, 8 0.994, 12 0.993, every droplet 0.992 (better, 6-20 better of 322). MRCM base, all:
  6 0.997, every droplet 0.9965; curve saturates at **4** (MRCM base) and 6 (plain base). The
  gain past 4 is all on s4-s5 and mixtures (plain s4-s5 still 1.4% from the end at 4; s1-s3
  flat from 3). Time: plain 1.03-1.13x, MRCM base no extra time. Within 0.8% of exhaustive in
  the planner alone, inside D-98's band for s4-s5 (1.6%) and mixtures (6.3%): case (a) on the
  MRCM base; `leaf_blend8` in the search checks it (queued).
- **MRCM budget (ours 2,000,000).** MRCM base, all: 0.25x 1.100, 0.5x 1.053 (worse), 4x **0.944**
  [0.924, 0.961], 16x **0.917** [0.893, 0.940] (better 48, worse 0). By group at 16x: mixtures
  0.800, s1-s2 0.966, s3 0.964, s4-s5 0.980. Curve per group: saturates at 4x on s3 and s4-s5,
  not by 16x on s1-s2 and mixtures. Time on mixtures: 4x 2.5x (61.7 s/problem, 17 of 120 hit
  the planner cap), 16x 8.5x (171.7 s/problem, 29 capped); elsewhere about 1x. The budget binds
  on 114 of 120 mixtures (E-113). **Not justified yet**: the largest planner gain left. Like
  chain depth (E-115), the question is whether it pays inside the search at 900 s:
  `leaf_mrcm_budget4x`, `leaf_mrcm_budget16x` added to `ablation.py` (read at equal time).
- **Also in this file (repeats of E-109, E-113):** lookahead 2-10 within 0.01%; chain 1-6 and
  recipes as before.

### E-117 (2026-11-22) C_PUCT curve (J2's second curve): 1.5 is the lowest mean; every other value is level, 8 is dearer on s4-s5
coe9, commit `d338c99`, dev subset of 110, 256 sims, 900 s CPU, 12 workers: `ablation.py
runs=sims256_c0.5,sims256_c1,sims256_c3,sims256_c8` → `outputs/ablation/night1.jsonl` (439 runs
plus the one kept from the crashed start, E-116); read with `summary=… noise=outputs/ablation/j1.jsonl`
against the file's v3 run (C_PUCT 1.5).
- **Mean ratio to v3 (all 110), D-98 verdict.** 0.5: 1.014 [1.000, 1.031]; 1: 1.015 [1.001,
  1.033]; 3: 1.010 [0.994, 1.029]; 8: 1.024 [1.005, 1.045]. All level overall; 8 is worse on
  s4-s5 (1.019 [1.001, 1.042]). No value is cheaper than 1.5 in any group by more than 0.2%
  (s3 at 3: 0.998).
- **Curve (cost / best of the curve, all):** 0.5 1.033, 1 1.035, **1.5 1.020**, 3 1.028, 8
  1.043; plateau (within 0.5% of the best) = 1.5 only. s3: 0.5-3 all within 0.5%; s4-s5:
  0.5-1.5 within 0.5%, 3 and 8 dearer. Depth and leaves barely move (median depth 4-6).
- **Reading.** A flat optimum with 1.5 at its low point: smaller values are 1-1.5% dearer,
  larger values 1-2.4% dearer, all inside D-98's band. C_PUCT 1.5 is justified as case (a).
  0.25, 2 and 4 not run: the curve already has both sides of the minimum.

### E-116 (2026-11-22) Finisher switch (J5): method-v3's settings sit in a flat region; C_PUCT run crashed on a config-list bug
coe9, commit `27de74a`, 12 workers: `ablation.py runs=J5` → `outputs/ablation/night1.jsonl`,
read against the file's v3 run. Only the 42 dev-subset problems where the switch fires (20
s4-s5, 22 emrcm). Mean ratio to v3 (all 42), D-98 verdict:
- **Switch mean time (ours 20 s):** 5 s 1.001, 10 s 0.998 [0.994, 1.000], 40 s 1.028 [1.001,
  1.061] (emrcm 1.053). **Leaves before switching (ours 3):** 1 0.994 [0.982, 1.002], 10 0.999.
  **MRCM time share (ours 0.5):** 0.25 0.995 [0.988, 1.000], 0.75 1.017 [1.000, 1.039] (emrcm
  1.033). All level; s4-s5 within 0.02% for every setting (the switch barely matters there).
- **Reading.** No setting is more than 0.6% cheaper than ours; the far ends (40 s, 0.75) are
  2-3% dearer on mixtures. The three numbers are justified as a flat optimum (case (a)).
- **Bug (C_PUCT run).** The chained `sims256_c{0.5,1,3,8}` run stopped after one problem:
  `configs()` left out "the v3 point" by reading `sc.C_PUCT`, which `run_one` sets per run, so
  a worker that had just run C_PUCT 0.5 no longer knew `sims256_c0.5`. Each run's own C_PUCT
  was always set correctly, so no earlier result is affected. Fixed: method-v3's C_PUCT is a
  constant in `ablation.py`; regression test added. The one finished record is kept (resume).

### E-115 (2026-11-21) Chain depth at equal time: depth 5 often has no plan by 900 s; depth 4 is 1.7% cheaper, level; depth 3 justified as a time trade
Commit `27de74a` (`ablation.py summary=…` gained the time table), read from the same records as
E-110 and E-114 (`outputs/ablation/night1.jsonl`, 110 problems): each run's trace gives its
cheapest plan by CPU second t, compared with v3's at the same t.
- **Correction to E-110 / E-114.** Their ratios used each run's final cost, after any
  overshoot past 900 s. Depth 5 overshoots badly: median search 913 s, max **25,727 s** (s4-s5);
  depth 4 max 3,127 s; v3 max 1,364 s. At t = 900 s the fair numbers are below.
- **Depth 5 at 900 s:** a plan on only 98 of 110 (s4-s5 29 of 40, emrcm 29 of 30); median
  first plan 23.7 s on s4-s5 and 68.9 s on mixtures (v3 0.2 s). Where both have a plan, 0.979;
  s4-s5 1.028 (dearer), s3 1.009, s1-s2 0.969, emrcm 0.915. v3's own 900 s cost reached by 900
  s on 60% (v3 97%). Not usable as a setting: it cannot promise a plan within the budget.
- **Depth 4 at 900 s:** a plan on 109 of 110; 0.983 overall (s1-s2 0.976, s3 0.966, s4-s5
  0.991, emrcm 0.987); first plan 3.0 s (s4-s5), 7.2 s (emrcm). Inside D-98's band in every group
  but s3; reaches v3's 900 s cost on 75% (v3 97%). Ahead only from about 300 s on.
- **Depth 1-2 at 900 s:** 1.062 and 1.039, as before (they do not overshoot).
- **Reading.** At equal time the curve is 1.062, 1.039, 1, 0.983, 0.979 (on 98 that finish):
  past 3 each level gains under 2% at equal time while the first plan arrives 15-300x later
  and large problems start to go without a plan. Depth 3 is the deepest chain that always
  plans within the first second: justified as a time trade (case (b), D-101). Q-163's chain part
  answered. **User, 2026-11-21: depth 3 kept**; the paper reports the curve 1-5 in the search
  (and 1-6 in the planner) as the reason.

### E-114 (2026-11-21) Recipes and chain depth inside the search (J7r): chain, MRCM and the split tree are each needed; the chain-depth curve still falls at 5; Q-164 closed
coe9, commit `670971e` (resumed after the no-plan log crash; the first 112 runs at `acab4f3`,
same code paths), dev subset of 110, 900 s CPU, 12 workers: `ablation.py runs=leaf_chain1,
leaf_chain2,leaf_chain5,leaf_drop_tree,leaf_drop_mrcm` → `outputs/ablation/night1.jsonl`; read
with `summary=… noise=outputs/ablation/j1.jsonl` against the file's v3 run. Verdicts use
D-98's band (s1-s2 6.3%, s3 0.25%, s4-s5 1.6%, emrcm 6.3%).
- **Chain depth inside the search (mean ratio to v3, all 110).** 1 (no chain) 1.061 [1.037,
  1.088], worse 47 / better 6; 2 1.039 [1.021, 1.060]; 3 = 1; 4 0.979 [0.964, 0.994] (E-110);
  5 **0.961 [0.928, 0.994]** (final cost after overshoot; at 900 s see E-115), better 39 / worse 35. By group at 5: emrcm 0.885 [0.793, 0.975]
  (better), s1-s2 0.969, s3 1.009, s4-s5 0.991 (level). Leaves (median) 2,594 / 2,700 / 1,533 /
  273 / 49: at depth 5 the search barely branches (s4-s5 15 leaves, 38 of 40 at the time cap),
  so its gain is the deeper finisher's, mostly on mixtures. The curve has not flattened by 5
  (about 2% per level, emrcm 11.5% at 5); "level" overall under D-98's band, "better" under the
  repeats-only band (Q-162). Depth 3 is not justified by convergence (Q-163: user's call).
- **Each recipe taken out of the whole method.** No chain (`leaf_chain1`): 6.1% dearer (s1-s2
  10%, s4-s5 7.6%). No MRCM (`leaf_drop_mrcm`): 13.4% dearer [1.068, 1.211] (s1-s2 40%, s4-s5
  8%, emrcm 12%; s3 level). No split tree (`leaf_drop_tree`): **no plan at all on 77 of 110**
  (all 30 mixtures, 28 of 40 s4-s5, 10 s3, 9 s1-s2), because the first plan is the plain pass
  and without the tree it cannot make every target; on the 33 it finishes, identical cost.
  So the split tree is what makes the method always finish; MRCM and the chain each give
  6-13%. With E-113: direct and one mix change nothing (argued as the 0- and 1-mix cases).
  Q-164 closed.

### E-113 (2026-11-21) Why each recipe exists, in the planner (#8, #9) and chain depth 5-6: every recipe but direct and one mix carries weight; the chain-depth curve does not flatten
coe9, commit `acab4f3`, val sets (322 problems), plain and MRCM bases, 6 workers:
`justify_planner.py recipes=1` → `outputs/ablation/recipes.jsonl`; `drop_{direct,one_mix,
chain,tree,mrcm}` and `chain5`, `chain6` → `outputs/ablation/j6.jsonl`; read with
`summary=…`. Planner alone (the pass from the empty chip, greedy, 4 orders). Q-164's planner half.
- **#8, which recipe wins each delivery group (all 322; plain base / MRCM base).**
  - direct: never legal (0 of 978 groups). Kept as the zero-mix case; costs nothing.
  - one mix: legal in 5%, wins 87% / 78% of those, median saving over the next best **0.0%**:
    when it wins, a chain ties it (one mix is a chain of depth 1; `chain1` = `drop_chain`,
    1.1292 both).
  - chain: legal 47% / 46%, wins 89% / 78% when legal, median saving 37% (plain); 44% / 37% of
    deliveries.
  - split tree: always legal; the only legal recipe in 511 / 241 groups; 77% / 57% of the cost.
    On mixtures (emrcm) it wins 95% / 84% even with MRCM present.
  - MRCM tree: legal 73%, wins 43%, median saving 43%; a third of deliveries.
  - The construction search beat every order on 4 of 322 (plain), 0 (MRCM).
- **#9, each recipe taken out of the planner (mean cost ratio, all 322; plain / MRCM base).**
  direct 1.0000 / 1.0000; one mix 1.0005 / 1.0005 (level); chain **1.129 / 1.030** (s4-s5
  1.185 / 1.082); split tree **1.191 / 1.087** (s3 1.37, s4-s5 1.46 plain; with MRCM: s1-s3
  level, s4-s5 1.135, emrcm 1.136); MRCM **1.209** (s1-s2 1.34). So the chain, the split tree
  and MRCM each cost 3-21% when removed, and neither tree covers the other on s4-s5 and
  mixtures. Direct and one mix change nothing on these sets: they are argued (the 0- and 1-mix
  cases), not measured.
- **MRCM budget (P16) binds on mixtures.** MRCM base: 114 of 120 emrcm problems hit the
  2,000,000 budget at least once (s1-s2 7/80, s3 4/40, s4-s5 13/82); the split tree's budget
  never binds. Feeds the MRCM-budget curve (one-page row 5).
- **Chain depth 5-6 (plain base): the curve does not flatten.** Mean ratio to depth 3, all:
  4 0.953, 5 0.891 [0.859, 0.925], 6 0.834 [0.797, 0.874] (emrcm 0.73, s1-s2 0.83, s4-s5 0.91;
  s3 level). Cost of time: 0.1 s/problem at 3, 1.2 at 4, 9.2 at 5, 55 at 6 (8-10x per level);
  20 and 56 of 322 capped at 5 and 6 (left out). Against the curve's best each step still gains
  8-17%, so there is no saturation point by 6. In the planner alone depth is a pure time trade;
  whether the method gains is the search run (`leaf_chain1/2/5`, J7r), still running.

### E-112 (2026-11-21) Time budget (J0) and verdict thresholds (J9): 900 s is not a plateau on s3-s5; no threshold turns a win into a loss
coe9, commit `670971e`, offline from the final runs' records: `justify_offline.py
j0=outputs/bench/b1_v3_all.jsonl` and `j9=…` → `outputs/ablation/j0.log`, `j9.log`. Test
sets are only read here, nothing is tuned on them.
- **J0, cost against CPU time (mean cost(t) / cost(900 s), fluid goal).** s1 is at 1.000 by
  120 s; s2 1.000 by 300 s. At 600 s: heldout 1.001, s3 1.008, s4 1.009 [1.004, 1.014], s5 1.012
  [1.001, 1.029]; at 300 s: 1.005, 1.012, 1.026, 1.030. Steps goal the same shape (s4 1.010,
  s5 1.008 at 600 s); waste goal falls longest (heldout 1.089, s4 1.043, s5 1.031 at 600 s). The
  final plan is found after 600 s in 22% of heldout, 30% of s4 and 11% of s5 runs (fluid).
  So 900 s is **not** converged under D-101's 0.5% rule on heldout-waste and s3-s5: the gain
  halves with each doubling (300→600 s about 2%, 600→900 s about 1% on s4-s5) but has not
  stopped. 900 s is a chosen budget, argued (case (c)), with this curve and the 60 s column
  (Q-139) reported. Against the best planner run the method is already cheaper by 60-120 s on
  every set except heldout/s4 waste (1.1-1.2 at 120 s).
- **J0, the cap's overshoot.** Search CPU median 900 s; 32 of 1,815 runs pass 990 s (s3 1,
  s4 12, s5 19), max 2,442 s (s5) and 1,524 s (s4): one leaf finish can run long past the cap.
  The finisher switch fired in 0-17% of runs (s4 50/300, s5 51/315), at the 2nd-4th leaf.
  Threat to validity: state it, or report the costs at the cap from the trace.
- **J9, verdicts at 5% / 10% (D-69) / 20% losses.** 46 (method, set) cells with n ≥ 10. At
  10%: 38 beats, 8 level, 0 loses. 13 cells change across the three thresholds, every one
  between level and beats; no threshold gives a loss. At n = 20 the verdict matches the full
  set in 100% of cells except dfmm s2 86%, mtwm s2 92%, nfsp s1 94%, fukui s2 87%, simop s1
  75%, mtmd s2 44% and s3 48% (mtmd's s2-s3 cells are the fragile ones). 10% is justified
  as argued (case (c)): the claim "never loses" holds at every threshold.

### E-111 (2026-11-20) More target orders inside the search: no gain, dearer on mixtures; 4 orders justified as a time trade
coe9, commit `1775e95`, dev subset of 110, 900 s CPU, 18 workers: `ablation.py
runs=more_orders4,more_orders12` appended to `outputs/ablation/night1.jsonl` (read against its
v3 run). The rules' orders plus 4 or 12 more distinct orders (seeded per problem, as J6's
order curve draws them) at the first plan and every leaf finish.
- Mean ratio to v3 (all 110): +4 orders 1.0075 [0.9992, 1.0171] (worse 16 / better 7); +12
  orders 1.0103 [1.0004, 1.0218] (18 / 11). s1-s3: identical (one target order there).
  s4-s5: 1.0013 and 1.0010, level (8/5, 9/9). emrcm: 1.026 and 1.036 dearer (leaves median 50
  and 49 vs v3's 313: each finish runs once per order, so the tree gets fewer leaves).
- **Reading.** In the planner alone the best of 36 orders is 4.2% cheaper than the 4 rules on
  > 4 targets (E-109), but inside method-v3 the extra orders cost leaves and gain nothing; the
  search makes up the order gap itself. So 4 orders is justified as a time trade (case (b) of
  D-101): more orders help the planner alone, not the method. Q-163's orders part closed.

### E-110 (2026-11-20) Simulations curve (J2): 256 is the best point; chain depth 4 inside the search is 2.1% cheaper; Q-159 closed
coe9, commit `86a47f2` code (night run started before `1775e95`), dev subset of 110, 900 s CPU,
18 workers: `ablation.py runs=v3,leaf_chain4,sims{32,64,128,512,1024,2048}_c1.5` →
`outputs/ablation/night1.jsonl`; read with `summary=… noise=outputs/ablation/j1.jsonl`
(D-98's band: s1-s2 6.3%, s3 0.25%, s4-s5 1.6%, emrcm 6.3%). Ratios are to the file's own v3.
- **Simulations per move: 256 justified, as the best point of a non-monotone curve.** Mean
  ratio to v3 over all 110: 32 1.026 [1.005, 1.051], 64 1.023 [1.004, 1.044], 128 1.009
  [0.993, 1.027], 256 1, 512 1.017 [1.001, 1.036], 1024 1.005 [0.994, 1.019], 2048 1.003
  [0.990, 1.017]. Against the curve's best per problem: 256 has the lowest mean (1.0264;
  next 2048 1.0276, 1024 1.0305), and the plateau rule (within 0.5% of the best) gives 256,
  1024, 2048. Fewer sims are dearer where it matters: s4-s5 32/64/128 are 1.7/2.3/1.9% dearer
  (CIs above 1); s1-s2 32/64 are 10%/7% dearer. More than 256 gains nothing (all within
  ±0.5% bar 512's 1.7%, mostly emrcm, the noisiest group). All verdicts are "level" under
  D-98's band.
- **Q-159 closed: the depth limit follows from sims per move, but depth is not what limits
  cost.** Median committed moves (all): 32 → 18, 64 → 13, 128 → 10, 256 → 6, 512 → 3, 1024
  → 1, 2048 → 1 (s4-s5: 12, 11, 6, 5, 3, 1, 0). Going deeper with fewer sims is dearer, so
  the shallow tree on s4-s5 is the right trade at 900 s, not a flaw. Leaves (median, all):
  595 at 32 to 1,893 at 2048, 1,533 at 256.
- **Chain depth 4 at the leaves: 2.1% cheaper than depth 3, despite 5.6x fewer leaves.** Mean
  0.9792 [0.9635, 0.9942], better 32 / worse 23; s3 0.966 (better), s1-s2 0.976, emrcm 0.978,
  s4-s5 0.988 [0.965, 1.010]; median leaves 273 vs 1,533. "Level" under D-98's band (s1-s2,
  emrcm bands 6.3%), "better" under the repeats-only band (0.2%), so Q-162 decides the
  verdict. In the planner alone depth 4 was 4.8% cheaper (E-109): the search makes up about
  half of it, not all. Depth 3 is therefore not justified by convergence: a deeper chain helps
  the method too. Method-v3 is frozen (D-83); whether to report this as sensitivity or change
  the method is the user's call (Q-163).

### E-109 (2026-11-20) Planner curves (J6, D-101): lookahead and budgets justified; chain depth 3 and the 4 target orders are not at saturation
coe9, commit `db0d921` (D-101 code of `86a47f2`), plain base only, cap 600 CPU-s, every val
problem (322): `justify_planner.py bases=plain configs=look2..look10,chain1,chain2,chain4,
recipes1..4 cap=600 workers=12` → `outputs/ablation/j6.jsonl`; order curve `orders=1
bases=plain cap=600 workers=6` → `outputs/ablation/j6_orders.jsonl`. The MRCM base, chain
depth 5-6, blend partners, split-tree steps and budget multiples were not run (cut to fit
~10 h on 18 free cores). Ratios are mean cost / the base (or / the best on the curve).
- **Lookahead k: justified.** Saturates at **k = 2** (D-101 rule). k = 1 is 0.59% dearer
  overall, 1.9% on s4-s5, 0.8% on s3; k = 2 to 10 are within 0.04% of each other (k = 10:
  0.9950 of k = 1, 32 better / 0 worse; k = 3: 0.9951). Ceiling: candidates per delivery group
  median 2, max 4, so k >= 4 tries every candidate and cannot differ. Time: k = 3 is 3.0x k = 1
  on s4-s5, 1.14x overall. The baselines' k = 3 is past saturation; method-v3's finisher uses
  k = 1 (greedy), 1.9% dearer on s4-s5 for a third of the time per leaf.
- **Chain depth 3: not saturated.** Depth 1: 1.129 (worse 112 / better 6); 2: 1.067; **4: 0.9525
  [0.930, 0.979], better 92 / worse 26, at 10.4x the time** (s1-s2 0.921, s4-s5 0.960, emrcm
  0.949, s3 level 1.010). Saturation needs depth 5-6 (not run; 8-290x the time in Mac trials).
  The Mac trial that showed 4 = 3 (D-101) was 2-4 problems and does not hold at scale.
- **Recipes (plain base): every recipe up to the chain is needed; MRCM's cannot be read here.**
  Cumulative tree, +direct, +one mix, +chain: 1.153, 1.153, 1.131, 1.003 (of the curve's best);
  the chain recipe gives almost all of it (s4-s5 1.27 → 1.00). The plain base has no MRCM
  recipe, so recipes 5 = 4 by construction: the MRCM recipe needs the MRCM base (not run).
  Adding "direct" after the tree alone changes nothing; the drop-one runs (not run) would show
  whether it matters with the others present.
- **Split-tree search budget: justified (non-binding).** 0 of 322 base runs hit
  `tree.SEARCH_BUDGET`, so a larger budget cannot change a plan. (MRCM budget: no MRCM recipe
  in the plain base, so not tested.)
- **Target orders (4 rules): not saturated.** Best of the first n orders (rules first, then
  others) / best of every order tried. <= 4 targets (54 problems, every permutation tried):
  4 orders 1.0174, 6 orders 1.0008 → **saturates at 6**. > 4 targets (44, rules + 32 random):
  4 orders 1.0421 (s4-s5 1.0545), 12: 1.019, 24: 1.0065, 28: 1.0043, **still falling at 36**
  (the reference is the best of 36, so the true gap is larger). Fewer is worse: best single
  rule (`cheap`) 1.057 / 1.081, best pair 1.024 / 1.053. emrcm with > 4 targets: the rules
  already give the best of 36. Caveats: the rules give a median 2-4 distinct orders, so "4
  orders" on the curve includes non-rule orders where rules coincide; capped problems are left
  out uncounted; time per order not printed (summary fix staged, not yet pushed).
- **Reading.** Lookahead and the split-tree budget have their convergence evidence. Chain
  depth and target orders are speed choices on the planner alone: each leaves ~4-5% on the
  table. Whether that survives inside method-v3 (the search may make it up) is the next check
  (J7: `leaf_chain4`; more orders at the leaves).

### E-108 (2026-11-19) MTDA on its own protocol (B2(c), D-97 part 2): beats it on all 564 problems, 0 losses; Q-157 closed
coe9, `bench.py sets=test_mtda_v2 goals=steps methods=mtda planners=share published_goal=steps
workers=19` (taskset 20-32,34-39) at `aa672d5` (SPEC 0.54), records `outputs/mtda/b2c.jsonl`,
summary `outputs/mtda/summary.md`. 564 problems (D-99: N = 2..8 at z = 4, N = 2 at z = 8 and
z = 10, eta = 2..100, 3 tolerance levels with real CFs, 4 paper examples; 10 per cell).
- **Reading (D-97, fixed in advance): `mtda (steps)` beats, at 60 s and at 900 s.** 900 s:
  **553 / 11 / 0, ours / MTDA 0.692 [0.679, 0.705], median 0.691.** No loss on any cell.
  Every problem planned at 900 s (20 unplanned at 60 s). Ours vs our plain planner: 512 / 52 / 0,
  0.903.
- **Per cell (ours / MTDA, mean of 10):** N = 2, z = 4: 0.90-1.00 (T2 ties 8 of 10: little to
  share); N = 2, z = 8: 0.65-0.95; N = 2, z = 10: 0.63-0.83; N = 3-8, z = 4: 0.48-0.88, the gain
  largest at small eta (N = 7-8, T2-T5: 0.48-0.51) and shrinking as eta grows (T100: 0.76-0.88,
  MTDA's sharing table fills up). Tolerance cells (T10): **0.42-0.43** at 1/100, 1/1000, 1/10000
  (MTDA must round to c / N^z and raise z; we are not tied to a radix). Paper examples: Fig. 3
  0.89, Fig. 5 0.50, Fig. 7 0.67, Table 5(a) 0.41.
- **Waste and sample (where the gain is):** waste ours / MTDA, e.g. N = 2, z = 10, T100 41 / 130;
  N = 5, T20 7 / 71; N = 8, T100 88 / 401; tol 1/100 17 / 96. Sample at or below MTDA in every
  cell (e.g. tol 1/100 12.8 / 52.7).
- **Mixes counted the paper's way (one N-segment mix = 1): MTDA needs fewer mixes than we do on
  18 of 60 rows: 17 cells, all N >= 3 and eta >= 20 (N3 at T50/T100, N4-N8 at T20/T50/T100; N3-T20
  equal), and Fig. 3 (6 against our 8)**,
  e.g. N = 8, T100: ours 289 two-input mixes against MTDA's 186 N-segment mixes (379 two-input).
  On the MEDA engine's count (an N-input mix is N - 1 two-input merges, the cost both plans pay
  here) we use fewer mixes on every cell. So the win is a MEDA win: on MTDA's own flow-based
  rotary mixer, where filling N segments costs one mix, it keeps fewer mixes at many targets and
  we keep 2-10x less waste and less sample. Stated in the threats (section 8).
- Table 4 check (N = 2, z = 10): our MTDA reading is within 10% of the printed per-target
  numbers at eta = 2 and below them as eta grows (T100: 3.84 mixes against the printed 5.35),
  as L-23 found: our reading shares more than the paper's, so it favours MTDA.
- **Time (same records, read by a one-off script on `ours_at` and the trace; CPU s):** MTDA
  runs in median 0.006 s (90%: 0.043, max 0.39). Our plain planner alone: median 0.45 s (90%:
  13 s, max 148 s) and already beats MTDA 535 / 16 / 13. Our method's first plan cheaper than
  MTDA's: median 0.47 s, 90% 15 s, max 150 s (553 problems; the other 11 tie). Its final plan:
  median 181 s, 90% 731 s (max 1077 s: the cap is checked between simulations). Stopped early,
  ours vs MTDA (w / t / l, no plan yet): 1 s 326 / 12 / 3, 223; 10 s 487 / 11 / 2, 64; 60 s
  533 / 11 / 0, 20; 900 s 553 / 11 / 0, 0. MTDA is 2-4 orders of magnitude faster; we beat it in
  under a second on the median problem and lose no problem once a plan exists from 60 s on.
- Q-157 closed: we beat MTDA on the final sets (E-107, 1,494 problems) and on its own protocol
  (564), never dearer on any problem. Plan 6.8 done.

### E-107 (2026-11-19) MTDA on the final runs (D-97 part 1): beats it on every set, never dearer on any of 1,494 problems
coe9, `bench.py add=... methods=mtda` at `aa672d5` (SPEC 0.54) on the final records (E-91,
E-85, E-96, E-86); outputs `outputs/bench/{b1_v3_all,b2a_v3,b2b_v3_all,b3_v3}_mtda.jsonl`. Our
plans are the frozen method-v3 runs, unchanged; only MTDA was run. Ours / MTDA at 900 s, w / t / l
for us, mean [95% CI], median:
- **B1** (164 problems MTDA accepts: s1 70, s3 39, s4 10, s5 24, held-out 21): **steps (its own
  goal) 131 / 33 / 0, 0.745 [0.715, 0.776], median 0.677**; fluid 144 / 20 / 0, 0.644; waste
  144 / 20 / 0, 0.354. Reading per set (D-69): beats on s1 (70), s3 (39), s4 (10), s5 (24),
  held-out (21).
- **B2(a)** (`litbench_paper_v1`, 128): **steps 110 / 18 / 0, 0.831 [0.801, 0.862]**, median
  0.899; fluid 0.656; waste 0.295. Beats.
- **B2(b)** (`test_emrcm_v1` dilutions, 711; fluid goal only): 707 / 4 / 0, 0.336 [0.324,
  0.349]. Beats.
- **B3** (`dmfb_sweep_v1`, 491, 1:1; fluid only, engine check, never a win): 415 / 76 / 0,
  0.858.
- **Losses: none** on any set under any goal (1,494 problems). Held-out coverage is 21, not
  L-23's 6, because D-99's near-pure rule now lets MTDA take more tolerant targets.
- Reading (D-97): MTDA beats nowhere; part 2 (B2(c), `test_mtda_v2`, its own experiments) still
  to run. Q-157 stays open until then.

### E-106 (2026-11-19) J1, the noise floor: identical runs agree; random tie-breaking is 3% dearer
coe9, `scripts/ablation.py runs=J1 workers=16`, records `outputs/ablation/j1.jsonl`, summary
`outputs/ablation/j1_summary.md` (run started on `e3927e8` / `05f8bde`, warm memo caches, E-105).
Dev subset (110), method-v3, 900 s CPU. Ratio = run / v3 repeat 0, per problem, mean [95% CI],
worse / better:

| group (n) | v3 rep 1 | v3 rep 2 | seed 1 | seed 2 |
|---|---|---|---|---|
| s1-s2 (20) | 1.0000, 0 / 0 | 1.0000, 0 / 0 | 1.0469 [0.993, 1.123], 5 / 1 | 1.0626 [0.977, 1.176], 4 / 2 |
| s3 (20) | 1.0000, 0 / 0 | 1.0000, 0 / 0 | 0.9975 [0.969, 1.017], 8 / 3 | 0.9982 [0.980, 1.015], 5 / 4 |
| s4-s5 (40) | 1.0008 [1.000, 1.002], 1 / 0 | 1.0016 [1.000, 1.004], 2 / 0 | 1.0163 [1.003, 1.036], 12 / 9 | 1.0143 [1.002, 1.030], 11 / 7 |
| emrcm (30) | 0.9992 [0.998, 1.000], 0 / 1 | 0.9980 [0.994, 1.000], 0 / 1 | 1.0553 [1.010, 1.102], 13 / 3 | 1.0634 [1.017, 1.120], 9 / 4 |
| all (110) | 1.0001 [0.999, 1.001], 1 / 1 | 1.0000 [0.999, 1.001], 2 / 1 | 1.0291 [1.011, 1.049], 38 / 16 | 1.0335 [1.011, 1.059], 29 / 17 |

Median moves committed (depth): s1-s2 13, s3 9, s4-s5 5, emrcm 1; median leaves 3,283 / 2,388 /
1,081 / 361; capped at 900 s on 69 of 110 (s4-s5 29 of 40, emrcm 26 of 30).
- **Reading 1: run-to-run noise is negligible.** Identical runs differ by at most 0.2% in any
  group (s1-s3 identical): the CPU-time deadline barely changes plans (S17, V7: one run per
  problem is enough).
- **Reading 2: the tie order is part of the method, not noise.** With a flat prior every
  unvisited move ties, so the env's candidate order (outputs first, then mixes by canonical key,
  discards last; SPEC 5.6) decides what the search tries first. Random tie-breaking is 2.9-3.4%
  dearer overall (both CIs above 1), 5.5-6.3% on emrcm, 1.4-1.6% on s4-s5; level on s3. S15
  moves from noise to a design choice worth about 3%; the paper says the flat prior is ordered.
- **Reading 3: D-98's noise band does not fit these results.** Fixed in advance as the largest
  gap of all of J1's other runs, it takes the seed runs and comes out at s1-s2 0.063, s3 0.0025,
  s4-s5 0.016, emrcm 0.063; then any later setting within 6% reads "level". From the repeats
  alone it is 0.000 / 0.000 / 0.0016 / 0.0020. Which one reads J2-J7 is the user's call (Q-162);
  the summary prints the rule as fixed until then.
- Depth: on s4-s5 the tree commits a median 5 moves (E-81's 0-2 were the 9 hardest losers);
  on emrcm 1, at ~2.5 s a leaf.

### E-105 (2026-11-18) J1 kept; each later run is read against its own method-v3 run
J1 was started on coe9 before E-104 (commit `e3927e8` / `05f8bde`), so its memo caches stay warm
from one run to the next in a worker, while every later run starts cold. Restarting J1 would
lose hours for no gain: J1's job is the noise band (how much identical runs differ), which warm
caches do not spoil (if anything, cache warmth varying with task order adds noise, so the band
is on the safe side). So the reading of D-98 is made exact (user, 2026-11-18: J1 keeps
running): every later group (J2, J3, J4, J5, J7) holds its own method-v3 run (`v3` repeat 0) in
its own file and is compared with it, like with like; J1 supplies only the noise band
(`ablation.py summary=<run> noise=<j1>`). J8 is read against `j8_base`, as before. The
summary refuses two files holding the same run, so a J1 reference can never be mixed in.

### E-104 (2026-11-18) Justification sweeps complete in code: J4, J7, J8; memo caches cleared per run
Commit after `aa672d5`, Mac trials only (not results). Built: J4 in `scripts/ablation.py`, a
beam search over the same moves, finisher and time (width 1 = the rollout algorithm, 4, 16);
NRPA left out (it needs thousands of cheap playouts, ours are planner finishes of seconds). J7:
J6's planner patches inside the search's finisher (chain depth 2 and 4, blend partners 2 and 8)
and target-order subsets (given; dear; dear + cheap). J8: six weight profiles
(`configs/costs/sensitivity/`: fluid 16/4/1 and 256/16/1, mix 0 and 4, waste 0 and 4) and the
step limit x0.75 and x2 (never below the witness), each with the 4 planner runs under the same
weights and limit (1,800 CPU s cap each); `scripts/justify_problem.py` caches the published
methods' plan totals once per problem and reads J8 against the base profile (D-69's verdicts).
Run order and dependencies: `notes/justification_audit.md` Part 2.
- **Bug found and fixed before any run:** the sharing pass's memo caches (`_dilute_steps`,
  `_unmix`, `_reachable_denominators`; pure functions) survived from one run to the next in a
  worker, so later runs looked about 2x faster (J6 trial: settings that cannot change speed,
  blend 0 and eviction by age, at 0.47 of the base's time). Every run now starts cold
  (`justify_planner.cold`); after the fix the same two read 0.60 (blend 0 drops branches) and
  0.92. Plans were never affected. The final bench runs had warm caches too (times only).
- **Trial signs (2-8 problems, not results):** aiming tolerant targets at the finest
  composition instead of the coarsest is dearer (1.29x, 3 of 8); chain depth 2 is dearer on the
  plain pass (1.09-1.15x) and depth 4 is not always cheaper than 3 (one problem 1.08x dearer:
  the greedy is not monotone in depth); with MRCM's budget x4 one of two N = 3 mixtures gets
  cheaper (0.76x), so the budget binds where it runs out (P16).

### E-103 (2026-11-18) Justification sweeps built (D-98); the finisher's cost is the engine's (F8)
Commit after `29ba75c`, Mac. Built: `scripts/justify_offline.py` (J0 time budget, J9
statistics, from the final bench records), `scripts/justify_planner.py` (J6: 27 settings of the
sharing pass on the planner alone, bases plain and greedy MRCM, CPU cap per run; counts the
split tree's and MRCM's search budgets running out), and in `scripts/ablation.py` J3 (9 search
mechanics) and J5 (7 finisher-switch settings, only on val s5 and `val_emrcm_v1` N 4-5), plus
counters on every search run (finishes over the step limit, repeated leaf states, budget
runs). Tests: `tests/analysis/test_justify.py`, `test_ablation.py`.
- **F8 checked: consistent.** On the dev subset's s1-s3 and `val_emrcm_v1` problems, the
  plain finish from the start and after 2 or 4 random legal moves (210 finishes): its reported
  cost equals the engine's cost of the same moves on every one (0 of 210 differ). The "final
  leftovers not charged" in `finish_from`'s docstring matches the engine. Regression test
  `test_finish_cost_is_the_engines`.
- **Trials (not results):** every J3, J5 and J6 setting runs end to end (4 s searches, 1
  problem per set; J6 on 2 problems per set). Early sign for P16: on `val_emrcm` N = 3 (2
  problems) MRCM's search budget runs out in every greedy-MRCM planner run (about 25 s each)
  and in method-v3's root finish, and the plan equals the plain pass's; J6's budget x4 setting
  and its budget counts measure how often this happens.

### E-102 (2026-11-18) Where the final benchmark runs spent their time: the search's cap (74%), most of it after the final plan
coe9, commit `8cfad70` (`scripts/time_budget.py`), records `outputs/bench/b1_v3_all.jsonl`,
`b2a_v3.jsonl`, `b2b_v3_all.jsonl`, `b3_v3.jsonl` (E-91, E-96, method-v3), output
`outputs/bench/time_budget.md`. CPU seconds as the records hold them (D-78). Not timed: root
bound, replay and validation, novelty check.
- **Total 1,320.6 CPU-h** (B1 508.3, B2a 19.5, B2b 772.7, B3 20.1).
- **By part, all files:** our search 983.9 CPU-h (74.5%); `share_mrcm_look3` 171.1 (13.0%);
  exact search for the answer key 81.8 (6.2%); e-MRCM + MRCM in B2b 28.2 (2.1%); NFSP 23.3
  (1.8%; 62.8% of B3); `share_look3` 16.5, `share_orders` 13.0, `share` 1.4; the other published
  methods under 0.5 together.
- **Our search after its final plan:** 758.6 CPU-h, **57.4% of all time** (B1 231.0, B2b 509.9).
  The cap was hit on 1,079 of 1,815 B1 runs and 1,632 of 2,847 B2b runs; the final plan came by
  60 s on 1,062 B1 and 1,212 B2b runs. Per B1 set, share of the set's time after the final
  plan: s1 73.6%, s2 79.9%, s3 75.1%, s4 25.8%, s5 35.6%, held-out 44.1%.
- **`share_mrcm_look3` is a tail:** median 1.6 s on B1 but max 27,933 s (7.8 h, s5) and 17,296 s
  (s4); 62.0 and 48.5 CPU-h on s4 and s5, about 41% of each set. One such run holds a worker for
  hours, so it also sets wall time.
- **Our search overshoots the cap:** max 2,442 s (s5), 1,679 s (B2b), 1,524 s (s4) against
  900 s. The deadline is checked between leaf finishes, not inside one (**unverified** reading).
- **Reading.** A rerun is cut by (1) a smaller search budget: up to 57% of all time is spent after
  the final plan, but how much a smaller cap costs in plan quality is not read here, and E-101
  shows s4 and held-out need the long budget (final plan median 367 and 313 s); (2) capping or
  dropping `share_mrcm_look3` (13%, and the wall-time tail). The sharing pass's repeated orders
  (D-96) are inside our search's fixed cap, so removing them buys more leaves, not time.

### E-101 (2026-11-17) Time a win needs: median 9 s to beat our planner, 71 s to its final plan; 900 s is a cap
coe9, records `outputs/bench/b1_v3_all.jsonl` (E-91, method-v3), read from each record's
`ours.trace` (CPU seconds, cost each time the cheapest plan improves); one-off script (not in
the repo) run on the user's request for the doc to Tom. All 3 goals pooled; a win = cheaper than
the best of the 4 planner runs. Median / mean / 90th percentile, seconds:
- **All B1 (1,082 wins):** first beats the planner 9 / 77 / 226; final plan 71 / 209 / 677;
  time used 900 / 665 / 904 (the search runs to the cap, or stops early only when done).
- Per stage, first beats / final plan: s1 1/6/18 and 1/16/55 (160); s2 6/28/113 and 12/82/230
  (157); s3 3/53/127 and 29/124/422 (205); s4 32/131/432 and 367/403/804 (205); s5 9/81/249 and
  65/206/722 (169); held-out 46/141/505 and 313/364/757 (186).
- Wins with a novel intermediate (1,012): first beat 9 / 76 / 221, the same as all wins.
- Reading: the 900 s budget matters for the final plan on many-target problems (s4, held-out),
  not for beating the planner. Matches E-91's 60 s vs 900 s gap on s4 and held-out.
- **Against the baselines' own time (same day, second one-off script):** wins = our plan cheaper
  than every baseline that planned the problem (published methods and our planner), 1,042 of
  1,815. Mean (median) seconds, ours to the final plan / published methods per run / our 4
  planner runs together: s1 17.6 (1.6) / 1.5 (0.0) / 0.7 (0.1); s2 84.8 (13.3) / 0.9 (0.0) / 7.7
  (1.2); s3 127.8 (30.2) / 9.5 (0.0) / 12.8 (1.0); s4 403.3 (366.9) / 4.7 (0.0) / 176.7 (32.1); s5
  209.5 (70.4) / 6.9 (0.0) / 96.6 (3.0); held-out 364.0 (312.6) / 12.0 (0.0) / 157.2 (33.6); all
  216.2 (79.7) / 3.6 (0.0) / 81.6 (4.6). Published means are raised by NFSP's ILP. The search is
  slower than every baseline; it trades CPU minutes for cost.

### E-100 (2026-11-17) Novel intermediates against the published methods (D-94): 80% stay novel, 89% of wins keep one; misses the 90% bar
Run on coe9, commit `d5bfc8e`, records `outputs/bench/b1_v3_all.jsonl` (E-91, method-v3, B1
test sets), `workers=30 nfsp_seconds=60`, output `outputs/novel/published.jsonl` and `.log`.
- **All goals:** 1012 wins over the best planner run with a novel intermediate; 4352 novel
  intermediates; **3493 (80%) stay novel** against every published method, whole and per
  target; **904 of 1012 wins (89%) keep at least one.** Fluid 80% / 89% (342 wins), steps 79% /
  87% (301), waste 81% / 91% (369). Both numbers fall short of the 90% bar.
- **Who makes them** (count of novel intermediates a method makes; one intermediate can count
  for several): almost all per target, i.e. inside one target's own recipe: MTWM/t 277, FacDA/t
  238, Generic/t 236, DFMM/t 227, Fukui/t 227, DFM/t 178, e-MRCM/t 168, MRCM/t 168, TVODA/t 157,
  WSPM/t 141, MTMD/t 140, NFSP/t 129, SIMOP/t 104, Robust/t 88, DDMT/t 81, Dong/t 5. On the whole
  problem: MTWM 91, Fukui 82, FacDA 68, MTMD 68, WSPM 57, NFSP 50, Robust 47, TVODA 46, DFMM 42,
  SIMOP 38, Generic 37, DDMT 29, DFM 27, e-MRCM 23, MRCM 17.
- **Reading:** the claim "no published method makes them" does not hold as stated. What holds:
  4 in 5 novel intermediates appear in no published plan, and 9 in 10 wins keep one. The
  matches come mostly from running a method on one target alone; the check counts composition
  only, not whether the published plan reuses that droplet across targets as the search does
  (E-78: 123 of 192 shared by 2+ mixes). Mac trial before the run (val_s4_v2, 3 problems, 20 s
  searches): 3 of 6 stay novel, 2 of 2 wins keep one.
- **Not yet known:** the share that stays novel counting whole-problem runs only (the
  multi-target methods' own plans), and whether the wins keeping a novel intermediate carry
  the gain (E-80's one-move test on that subset).

### E-99 (2026-11-17) The Dijkstra check: our A* is optimal; after D-93 it matches the paper's model exactly; splitting cuts 20-50%
Nakamura, Yamashita, Tomiyama, Gupta, VLSID 2026 (`~/Downloads/routing/2026_A_Polynomial_Time_
Routing_Algorithm_for_Meda_Biochips_Based_on_Dijkstras_Algorithm.pdf`). The paper reports CPU
times only, no route lengths, so the check is against an independent implementation of its
graph (`tests/pipeline/nakamura_reference.py`, written from the paper's text and Fig. 2/6; the
five chips read off Figs. 8-12). One 1 x 2 droplet from the bottom-left to the top-right corner;
route time in units (1 = a 1 x 1 move):

| Chip | A* moves only | A* + turns, 0.50 | reference, 0.50 rules | **A* + turns, 0.51** | **paper's model** | paper's model + split |
|---|---|---|---|---|---|---|
| Exp. 1 (5 x 5) | 10 | 10 | 10 | **10** | **10** | 8 |
| Exp. 2 (5 x 5) | none | 14 | 14 | **11** | **11** | 7 |
| Exp. 3 (5 x 5) | none | none | none | **14** | **14** | 9 |
| Exp. 4 (7 x 7) | 16 | 16 | 16 | **16** | **16** | 10 |
| Exp. 5 (10 x 10) | none | 29 | 29 | **24** | **24** | 15 |

- **Our A* is correct:** with the reference set to our 0.50 rules (top-left pivot, turn box,
  our diagonal rule) it gives exactly A*'s numbers, so A* finds the single-droplet optimum.
- **Rule differences (0.50 vs the paper), one at a time:** pivot about any corner: Exp. 2 13 ->
  10, Exp. 3 16 -> 14, Exp. 5 29 -> 24; the turn box blocked Exp. 3 and cost Exp. 2 one unit;
  the paper's diagonal rule is stricter (Exp. 2 10 -> 11).
- **After D-93 (SPEC 0.51):** A* equals the paper's model on all five chips and on 200 random
  chips (5 x 5 to 10 x 10, 5-30% dead, seed 0; 183 routable, 17 not, all agree); 40 of them are
  a test (seed 99).
- **Splitting (paper's 2 -> 1 + 1 only):** 20-50% faster on these chips (8, 7, 9, 10, 15 vs 10,
  11, 14, 16, 24), mostly by passing one-cell gaps. Evidence for Q-153; not in our router.
- **Not checked:** the paper's two-droplet case beyond one split droplet, and its chips above
  10 x 10 (its generator is not given).

### E-98 (2026-11-16) Turning A* (D-92): ~5% shorter runs on 60 x 60, nothing on a crowded 30 x 30
Mac, `scripts/grid_time.py free=1 min_targets=8 sets=val_s4_v2,val_s5_v2 sizes=30,60 units=5
turns=1` on uncommitted work over `8876543` (SPEC 0.50, committed as `89bcfc5`); `outputs/routing_gap/mac_pilot_big_turn.jsonl`
(25 problems picked up; paired with E-94's `mac_pilot_big_extent.jsonl`, A* without turns, on
the 12 problems both have). Per plan, gain = 1 - makespan with turns / without:

| Variant | Plans | Gain mean (min, max) | Shorter / same / longer | E-97 free-router turn share |
|---|---|---|---|---|
| **60 x 60 u5** | 38 | **5.3%** (-9.5%, +17.7%) | 30 / 0 / 8 | 4.4% |
| 30 x 30 u5 | 37 | 0.7% (-13.4%, +12.9%) | 23 / 1 / 13 | 2.3% |

One new deadlock on 30 x 30 (val_s5-040, sharing pass: ran in 1,301 ticks without turns; with
them stuck at tick 735, ready ops waiting for storage and a route); none on 60 x 60.
- **Reading:** turning is worth about E-97's bound on the roomy chip and nothing net on the
  crowded one: in line with E-97, turning alone is not the router's claim (splitting is).
- **Why some runs get longer:** prioritised A* routes each droplet fastest for itself; a turn
  that saves its own ticks can hold the turn box in someone's way or shift later placements
  and orders (8 of 38 longer on 60 x 60, 13 of 37 on 30 x 30). A router that sees the other
  droplets (look-ahead, MARL) has room here.
- Free-router routing gap is not comparable in this run (`FreeRouter()` does not turn, so A*
  with turns beats it on many plans).

### E-97 (2026-11-16) Headroom of shape actions (D-91): splitting could cut run time by about a third; turning ~4%, conflicts ~2%
Mac, `scripts/grid_time.py free=2 min_targets=8` on uncommitted work over `dfa6fed` (SPEC 0.49),
E-94's 12 big problems (val_s4_v2 / val_s5_v2, 8+ targets, 9 fast producers), 30 x 30 and
60 x 60 at u1 / u5 / u20; `outputs/routing_gap/mac_pilot_big_shape.jsonl` (37-38 plans per
variant). Makespan / no-travel schedule with A*, the free router, free + turn, free + turn +
split; then the share of the A* makespan each step saves (mean), and the headroom
(A* - free_split) / A* (mean, min-max):

| Variant | A* | free | +turn | +split | conflicts | turn | split | **headroom** |
|---|---|---|---|---|---|---|---|---|
| **60 x 60 u5** | 3.39 | 3.33 | 3.17 | 2.18 | 1.8% | 4.4% | 28.4% | **34.6%** (17-55%) |
| 60 x 60 u1 | 14.33 | 13.20 | 12.50 | 7.43 | 8.2% | 4.6% | 34.4% | 47.2% (31-63%) |
| 60 x 60 u20 | 1.56 | 1.55 | 1.52 | 1.30 | 0.2% | 2.1% | 13.7% | 16.0% (5-29%) |
| 30 x 30 u5 | 2.25 | 2.09 | 2.04 | 1.70 | 6.5% | 2.3% | 15.0% | 23.9% (4-41%) |
| 30 x 30 u1 | 8.18 | 6.79 | 6.54 | 4.60 | 15.3% | 3.7% | 23.4% | 42.4% (25-56%) |
| 30 x 30 u20 | 1.33 | 1.29 | 1.30 | 1.22 | 2.5% | -0.4% | 6.2% | 8.3% (-5-19%) |

- **Reading (D-91): >= 20% on 60 x 60 u5 (34.6%) → part 2 is worth building and is the router's
  makespan claim.** Almost all of it is splitting (big droplets crawl at 3-4 ticks a cell, 1 x 1
  pieces at 1); turning adds ~4%, avoiding conflicts ~2%. It shrinks when mixes are slow (u20:
  8-16%) and on the small chip (shorter trips).
- **Caveats:** an optimistic bound: pieces need no space, splits and merges cost only
  `ceil(log2 volume)` rounds, a split happens at the source (MEDA can do it; whether a reagent
  dispensed whole may be split at once is a physical assumption, Q-153). The real gain sits
  between the free router and this bound.

### E-94 (2026-11-16) Shape-dependent speed (D-90): runs ~1.4-1.6x longer, the routing gap barely moves
Mac, `scripts/grid_time.py free=1 min_targets=8` on uncommitted work over `dfa6fed` (SPEC 0.49,
`move_rule: extent`, `diagonal_rule: max`), the same 12 big problems as E-93's second pilot
(val_s4_v2 / val_s5_v2, 8+ targets, 9 fast producers), 30 x 30 and 60 x 60 at u1 / u5 / u20;
`outputs/routing_gap/mac_pilot_big_extent.jsonl`, paired with `mac_pilot_big.jsonl` (uniform).
Makespan / no-travel schedule, A* (perfect router), and the routing gap mean (worst plan):

| Variant | uniform (E-93) | extent (now) | gap uniform -> extent |
|---|---|---|---|
| 60 x 60 u5 | 2.06 (2.04) | **3.39 (3.33)** | 1.5% (15%) -> **1.8% (14%)** |
| 30 x 30 u5 | 1.59 (1.52) | 2.25 (2.09) | 4.1% (15%) -> 6.5% (26%) |
| 30 x 30 u1 | 4.34 (3.66) | 8.18 (6.79) | 14.9% (40%) -> 15.3% (42%) |
| 60 x 60 u1 | 6.97 (6.50) | 14.33 (13.20) | 6.8% -> 8.2% (32%) |
| u20 | 1.18-1.28 | 1.29-1.56 | <= 2.5% |

Deadlocks unchanged (1 of 38 plans on 30 x 30 at u1 and u20). Detours inside paths 5% (60) and
14-15% (30) of trip ticks.
- **Reading (D-89 bar):** slower big droplets make every run longer (60 x 60 u5: 2.06 -> 3.39x
  the schedule) but nearly all of it is distance a perfect router also pays; conflicts stay
  under 10% except the crowded fast case (30 x 30 u1, 15%). So a better *path-finder* is still
  not a makespan result. **What the new physics opens:** travel time now depends on shape, so
  the router's own actions can cut it: under this model a 3 x 3 droplet takes 3 ticks a cell and
  nine 1 x 1 pieces take 1 (splitting), and a 1 x 2 / 2 x 3 droplet can turn to its fast side
  (shape change). That is D-90 part 2, and its headroom can be measured the same way (a free
  router allowed to reshape and split).

### E-93 (2026-11-15) Routing gap, Mac pilots (D-89): small on 60 x 60 (0.4-1.5% at u5); only a crowded 30 x 30 chip with fast mixes reaches 15%; the 2.4-2.7x is mostly travel distance and placement
Mac, `scripts/grid_time.py free=1` on uncommitted work over `dfa6fed` (SPEC 0.48); val_s1_v2 ...
val_s5_v2, first 3 problems each, the 9 fast producers (no 60 s search), 60 x 60 at u1 / u5 /
u20; 79 plans, every one ran with both routers. Records `outputs/routing_gap/mac_pilot.jsonl`.
Routing gap = (A* makespan - `FreeRouter` makespan) / A* makespan, same placer and order.
- **u5 (default): 0.4% mean** (by stage 0.0 / 1.5 / -0.3 / 1.4 / 0.0%; worst plan 15%, s4).
  Makespan / no-travel schedule: A* 2.56, perfect router 2.55.
- u1 (a 3 x 3 mix = 3 cells travelled, so moves weigh most): 5.4% mean
  (4-10% by stage, worst 24%); A* 8.31 vs perfect 7.86 times the schedule. u20: 0.1%.
- Detours and waits inside paths: 1.2-1.7% of trip ticks; route waits ~1 tick per plan at u5.
- 9 of 237 plan-variants run *faster* with A* than with the perfect router (list-scheduling
  timing anomalies, small).
- **Reading (D-89): < 10% everywhere → routing conflicts are not where the run time goes.**
  The 2.4-2.7x stays with a perfect router: it is travel distance (ports and waste on the edges,
  modules 5+ cells in), placement and port queues. A better multi-droplet router is not a
  makespan result in this model (1 cell per tick for every shape, module-based). Pilot only
  (15 problems); Q-150 answered at pilot level.
- **Flaw found the same day (user's question):** the first 3 problems of val_s5 are all single
  target with 2 fluids (1-4 droplets stored at once); the pilot hardly tested crowded chips.
  **Second pilot** (`min_targets=8`, the first 6 problems with 8+ targets of val_s4_v2 and
  val_s5_v2, 12 problems, 30 x 30 and 60 x 60; `outputs/routing_gap/mac_pilot_big.jsonl`;
  37-38 plans per variant, 2 deadlocks on 30 x 30), mean gap (worst plan):
  60 x 60: u1 6.8% (24%), **u5 1.5% (15%)**, u20 0.2% (6%); 30 x 30: **u1 14.9% (40%)**, u5 4.1%
  (15%), u20 1.3% (9%). Detours and waits inside paths 5-6% of trip ticks on 60 x 60, 12-15% on
  30 x 30; route waits ~60 ticks per plan at u5. Makespan / schedule on these big plans is lower
  (60 x 60 u5: A* 2.06, perfect 2.04; 30 x 30 u5: 1.59 / 1.52): more parallel work hides travel,
  and the smaller chip has shorter trips.
- **Reading, corrected:** under D-89's bar routing conflicts are not the main cost on 60 x 60 or
  at u5-u20 (< 10%); on a crowded 30 x 30 chip with fast mixes (u1) the gap is 15% on average,
  up to 40%, in D-89's *unclear* band. Routing matters when the chip is crowded and travel is
  slow against the ops; that is where a better router (and shape physics, which slows travel)
  could count. Distance stays the largest part everywhere.

### E-96 (2026-11-16) Final B2 part (b), method-v3 on e-MRCM's protocol: beats FacDA, MRCM, e-MRCM; DFMM losses 660 -> 429; N4-N5 still far above the paper
coe9, `scripts/bench.py` at `6161ea9` (SPEC 0.44, method-v3 frozen, D-83), `test_emrcm_v1`
(2,847 problems, fluid goal). Records `outputs/bench/b2b_v3_all.jsonl` = `b2b_v3.jsonl` +
`b2b_v3_rest.jsonl`, 2,847 unique. **Run interrupted and resumed:** stopped 2026-11-13 and resumed
with 18 workers via `skip=` (`66c4c92`; pairs in flight rerun from scratch), paused by SIGSTOP
for part of 2026-11-14. CPU budgets per problem, so results are unaffected. Summary
`outputs/bench/b2b_v3_summary.md`.
- **Reading (D-69, own goal, 900 s; same at 60 s):** beats FacDA (510: 502 / 8 / 0, 0.637),
  MRCM (653: 504 / 149 / 0, 0.835), e-MRCM (863: 714 / 149 / 0, 0.802), all as E-66. Not graded
  (fluid not their goal): DFM 0.375 (508 / 2 / 0), Generic 0.520 (388 / 4 / 0), **DFMM 0.662,
  1,604 / 13 / 429 of 2,046 (level; E-66: 0.708, 660 losses)**. No other method accepts any.
- **Against our planner, 900 s:** 0.805 [0.796, 0.814], **2,097 / 743 / 7** (E-66 method-v1:
  0.848, 1,296 / 1,547 / 0). At 60 s: 0.929, 1,007 / 1,674 / 166. No plan: 0 (E-66: 4).
- Proved optima: 12.7% above (65), as E-66. Ours / bound 3.69 (E-66: 4.0).
- **Next to e-MRCM's printed Table III (not graded, L-7):** below the paper at N2 (e.g. N2-T5
  mixes 15.5 vs 24.8, waste 2.6 vs 12.3), above from N3-T2 (N3-T5 mixes 29.6 vs 23.8), and
  still **far above at N4-N5** (N4-T5 mixes 49.6 vs 23.5, waste 134 vs 29; N5-T5 64.2 vs 22.6,
  waste 174 vs 33), as E-66. Ours / bound N4 5.3-6.4, N5 5.6-8.7. Weights differ (per kind, not
  e-MRCM's), so not like for like; the N4-N5 gap is the reported limit (D-83, Q-142).
- Supersedes E-66 as the paper's B2(b) table. With E-85, E-86, E-91 the final runs (D-83) are
  complete.

### E-92 (2026-11-15) Sharing on the grid (D-88): no feasibility or chip-size cost anywhere; faster than no sharing on many targets; 5-14% slower than published methods
coe9, `scripts/grid_time.py` at `821841a` (SPEC 0.47), `method=1` (method-v3 search, 60 s CPU),
6 workers; records `outputs/grid_time/coe9_full.jsonl`, summary `coe9_summary.json`. 9 variants
(chip 30/60/100 x `unit_ticks` 1/5/20), every run validated. "Ours" = the search's plans; ratios
ours / comparator, paired; default variant 60 x 60, u5.
- **Feasibility (a): no cost against any comparator, on any variant.** At 60 and 100 every plan
  of every producer runs (no deadlock). Only 30 x 30 fails some: ours 98-99% run, the
  no-sharing construction 96%. Smallest chip, many targets: vs construction ours needs a smaller
  chip on 11, bigger on 0, same 394; vs the plain sharing pass bigger 2, smaller 1. s1-s2: same
  on all.
- **Many targets (405), time (b):** vs construction *saves time*, 0.918 [0.901, 0.934] (E-89
  without travel: 0.936); faster on every variant (0.858-0.960), not robust by D-88's letter
  (at u1 the CI likely reaches 1). Vs the plain pass *no cost*, 0.986, robust. Vs published
  (10-28 problems each): Generic *saves time* 0.821; DFM 1.062, FacDA 1.024 *unclear* (robust);
  **DFMM 1.103, MRCM 1.077, e-MRCM 1.053 *costs time*,** above 1 on all 9 variants (not robust
  by the letter: some variants' CIs reach 1). Without travel (E-89) these three were unclear
  (1.071, -, 1.027).
- **s1-s2 (200):** vs construction 1.015 and vs the plain pass 0.996, *no cost*; vs DFM 1.108,
  FacDA 1.101, DFMM 1.137, MRCM / e-MRCM 1.057 *costs time* (E-89: 6-12%); Generic 0.970 unclear.
  e-MRCM's numbers equal MRCM's on s1-s2 on every variant.
- **(c) beside it:** storage cell x ticks ours / construction 1.19 (many targets), 3.01 (s1-s2);
  vs the plain pass 1.40 / 3.61; vs published 0.89-1.74 (many), 2.1-2.6 (s1-s2). Travel overhead
  (makespan / no-travel schedule) 2.39-2.71 for ours, similar for all producers.
- **The pattern across speeds:** vs published the ratio grows with `unit_ticks` (DFM s1-s2 1.040
  at u1 → 1.133 at u20); vs construction the saving grows too (0.889 → 0.858 at 30 x 30).
- **Reading:** Q-145's routing half answered: sharing costs no feasibility and no chip size; it
  stays faster than not sharing. Against published methods our plans run 5-14% longer (both
  groups), for less fluid (E-89: 11-40% on s1-s2). Whether 8.5 (execution-aware search) is
  worth it is the user's call.

### E-95 (2026-11-15) Leftover-time pilot (D-87): fails its bar, dropped; method-v3 stays
coe9, `scripts/bench.py grow=4 max_sims=4096` at `66c4c92`, val s1-s3 (`val_s1_v2`, `val_s2_v2`,
`val_s3_v2`), fluid, 120 problems. Records `outputs/bench/grow_all.jsonl` = `grow.jsonl` +
`grow_rest.jsonl` (stopped 2026-11-13, resumed with `skip=` 2026-11-15; 120 unique). Read with
`scripts/grow_check.py`.
- **Cheaper than pass 1 (method-v3) on 8 of 120 (6.7%; bar 10%)**: s1 3, s2 4, s3 1. Mean last /
  pass 1: 0.9937 (s2 0.982, s1 0.999, s3 1.000).
- **Gap to proved optima 2.88% -> 2.80% (32 problems; bar: a third closed)**; s1 4.19% -> 4.07%
  (22), s2 and s3 already 0 where proved.
- vs NFSP (fluid) unchanged: 22 / 5 / 3 before and after.
- Extra passes ran on 67 of 120; median CPU of pass 1 is 119 s on s1 but 900 s on s2 and s3, so
  on s2-s3 there was little leftover time to spend.
- **Reading (D-87): dropped, method-v3 stays as frozen (D-83).** More simulations at the root do
  not find the plans that close the s1 gap: it is not a search-budget problem. Q-148 closed.

### E-91 (2026-11-15) Final B1, method-v3 on the stage test sets: beats 12 of 16 published methods on their own goal, beats our planner on every set at 900 s
coe9, `scripts/bench.py` at `6161ea9` (SPEC 0.44, method-v3 frozen, D-83). Records
`outputs/bench/b1_v3_all.jsonl` = `b1a_v3.jsonl` (s1-s3) + `b1b_v3.jsonl` + `b1b_v3_rest.jsonl`
(s4, s5, held-out): 605 problems x 3 goals = 1,815 pairs, 1,815 unique. **Run interrupted and
resumed:** b1b stopped 2026-11-13 and resumed with more workers via `skip=` (`66c4c92`; pairs in
flight at the stop rerun from scratch), and paused by SIGSTOP for part of 2026-11-14. Budgets are
CPU time per problem, so neither changes results. Summary `outputs/bench/b1_v3_summary.md`.

**Against our planner (best of the 4 runs), 900 s, w / t / l, mean ours/planner:**
- s1-s3 (300 problems): never dearer on fluid or steps; fluid 0.868 / 0.880 / 0.926 (s1/s2/s3);
  only losses anywhere are s3 waste 6.
- **s4** (100, MTMD scale): fluid 68 / 14 / 18 (0.954), steps 68 / 10 / 22, waste 68 / 10 / 22
  (0.851).
- **s5** (105, all mixtures): fluid 58 / 38 / 9 (0.921), steps 51 / 41 / 13, waste 60 / 34 / 11.
- **Held-out** (100 dilutions): fluid 59 / 15 / 26 (0.975), steps 61 / 12 / 27, waste 66 / 9 / 25.
- No plan: 0 at 900 s (2 on s4 and 2 on s5 at 60 s).
- **60 s is not enough on large problems:** held-out fluid 31 / 16 / 53 and s4 fluid 35 / 19 / 44
  at 60 s, against 59 / 15 / 26 and 68 / 14 / 18 at 900 s. On s1-s3, 60 s ≈ 900 s.
- Above proved optima (fluid): s1 6.0% (37), s2 2.5% (10), s3 0.4% (14), s5 6.6% (14).

**Against the 16 published methods (D-69, own goal, 900 s, all sets pooled):**
- **Beats (12):** DFM steps 88 (0.809), Generic steps 90 (0.722), FacDA fluid 88 (0.827), DFMM
  waste 113 (0.626), MRCM fluid 122 (0.890), e-MRCM fluid 133 (0.876), robust waste 72 (0.563),
  **MTMD waste 103 (0.475, 90 / 7 / 6)**, **DDMT steps 59 (0.419, 54 / 5 / 0)**, TVODA fluid 78
  (0.867), WSPM fluid 146 (0.904), Fukui fluid 213 (0.726).
- **Level (3):** NFSP fluid 80 (1.009 [0.980, 1.044], 50 / 19 / 11), MTWM waste 121 (0.893
  [0.810, 0.992], median 1.000), SIMOP waste 59 (0.663 [0.523, 0.809], median 0.500).
- **Too few (1):** Dong 9 (3 / 6 / 0).
- Per set: on s5, NFSP fluid reads **beats** (15 problems); on s2 and s3, MTMD waste reads level.
  Held-out: every method accepts under 10 problems (only ours and our planner plan them all).
- Off own goal: beats under every goal except NFSP waste and SIMOP fluid (level; MTWM fluid
  level at 60 s, beats at 900 s).
- **Correction:** the partial B1 reading (1,463 pairs, 2026-11-14 chat) was said as "beats 13 of
  16"; the right count, then and now, is 12 beats, 3 level, 1 too few.

Supersedes E-64 as the paper's B1 table.

### E-90 (2026-11-14) M11 built: the grid harness runs every val plan, no violation, no deadlock; real run time 2-3.5x the no-travel schedule
Mac, SPEC 0.47 (uncommitted at the time), `pipeline/geometry.py`, `router.py`, `placement.py`,
`executor.py`, `run_check.py`, `configs/platform/meda_grid.yaml` (60 x 60, SAR mixers, 15 cells
per 3 x 3 mix); tests `tests/pipeline/test_grid.py`. **Acceptance (SPEC 16, M11):** (a) router
hand cases pass (Chebyshev 5 on an empty grid; detour 6 around a parked droplet, worked by hand;
crossing droplets keep spacing; an impossible request fails and reserves nothing); (b) area is
the resource: with room for one module two mixes run one after the other (space waits), with
room for two they overlap; (c) all 202 sharing-pass plans of val_s1_v2 ... val_s5_v2 run and pass
`validate_run`, none deadlocks (s4-s5 allowed to); tampering with a path, a position or a module
fails with the right rule; (d) same input, same run; (e) makespan and schedule makespan >= the
critical path on every plan; (f) the largest val plans (357 and 406 ops) run in 7.0 s and
9.1 s. **Bugs the validator caught while building, all fixed before the numbers:** the last
input was one cell outside its module on the tick before the mix; two pieces of one droplet
taken a tick apart blocked each other (exemption now covers every piece of a droplet while they
separate, judged at the earlier tick of the two compared). **First numbers (not a reading;
D-88's run is plan 8.4 step 6):** makespan / no-travel schedule makespan, mean (max): s1 2.73
(3.19), s2 2.59 (3.16), s3 2.64 (3.49), s4 2.17 (2.77), s5 2.45 (3.17). Travel, not mixing,
is most of a run on 60 x 60 at 15 cells per mix; the largest s5 plan waits mostly on storage
(storage count wait 18,262 op-ticks). Speed: the router first re-checked every droplet ever
made at every tick (37 s on the largest plan); filtering to droplets still on the chip and a
whole-grid BFS brought it to 7 s with the same runs.

### E-89 (2026-11-14) Sharing and run time, D-86 final run: our search's plans cost no time on many targets; on s1-s2 they run 6-12% slower than published methods
coe9, `scripts/sharing_time.py` (as at `99c49ac`), `outputs/sharing_time/coe9_full.jsonl`:
the six test sets, `method=1` (method-v3 search, 60 s CPU), 4 workers. "Ours" = the search's
plans. Ratios are ours / comparator, paired on problems both solve; default platform unless said.
- **Many targets (s3-s5 + held-out, 405 problems) vs the no-sharing construction:** *saves time*,
  0.936 (CI [0.921, 0.952]), faster on 233, slower on 85, for 43% less fluid cost (0.568). The price:
  storage x time 3.9x. Slow mix 0.969 (unclear, CI below 1), slow detect 0.969 (no cost): not
  robust by D-86's letter, but never slower.
- **Vs the plain sharing pass:** *no cost* on all three platforms (0.996), 13% cheaper fluid.
- **Vs published methods on many targets** (only 10-28 problems they accept): Generic *saves time*
  (0.842, 12); DFM 1.050, FacDA 1.009, DFMM 1.071, e-MRCM 1.027 (28): *unclear*, CIs straddle 1;
  MRCM 1.050 (CI [1.008, 1.104], slower on 4 of 17, faster on 0) *unclear*, *costs time* under
  slow mix. Our fluid is 7-41% cheaper against each.
- **s1-s2 (200 problems):** vs construction 1.033 and the plain pass 1.036 (*unclear*, CIs just
  above 1). Vs published single-target methods ours *costs time*: DFM 1.118 (78), FacDA 1.101
  (78), DFMM 1.098 (99), MRCM = e-MRCM 1.061 (105); Generic level (0.995). Fluid 11-40% cheaper,
  storage x time 1.5-1.7x.
- **Reading (D-86):** on the MTMD problems the paper is about, sharing does not cost run time
  (faster than no sharing, level with the published methods where they apply). On single and
  two-target problems our cheaper plans run 6-12% longer than the published heuristics': the
  fluid saving comes with a longer schedule there. Everywhere the cost that grows is waiting
  droplets (storage x time 1.3-3.9x), which matters to routing (M11). Supersedes E-88's
  preliminary numbers. Q-145 answered for the schedule; its routing half stays open (plan 8.4).

### E-88 (2026-11-13) Sharing and run time, first look (D-86, planner as stand-in): no time cost, more waiting droplets
Mac, `scripts/sharing_time.py` at `99c49ac`, `outputs/sharing_time/mac_fast.jsonl`: 20
problems per test set (120), our method replaced by `share_mrcm_look3` (the search runs on
coe9); default platform unless said. **Preliminary**, not D-86's final run.
- **Many targets (s3-s5, held-out, 80 problems) vs the no-sharing construction:** our planner's
  plans run 4.5% *faster* (0.955, CI [0.927, 0.983], faster on 41, slower on 12) for 36% less
  fluid cost. D-86 verdict: *unclear* by the letter (mean not below 0.95), but the CI is below 1:
  sharing does not cost time. Same with slow mixes; *no cost* with slow detection.
- **But droplets wait more:** storage x time 54 vs 23 ticks on average (2.4x), peak waiting
  droplets 2.7 vs 1.4. Sharing keeps intermediates alive for later targets.
- **Vs published heuristics** (only where they accept the problem: 5-12 of 80 many-target
  problems): as fast or faster (DFM, FacDA, Generic, e-MRCM: *saves time*; DFMM, MRCM: unclear,
  0 slower), with less waiting.
- **s1-s2 (40):** no time cost against the construction or the plain pass.
- **Reading so far:** sharing buys fluid without costing run time in the schedule; its price
  is more droplets waiting on the chip. Waiting droplets block the router (doc section 6), so
  the cost, if any, shows up at routing (M11), not scheduling. To confirm with the search's own
  plans (coe9 run, D-86).

### E-87 (2026-11-13) Scheduling gap on the 28 largest plans: list scheduling is 5-24% off; plan order beats critical path
coe9, `scripts/schedule_gap.py` at `752a9ae` (SPEC 0.46), `outputs/schedule_gap/large28.jsonl`
(the 28 s4-s5 plans the ILP did not answer in 60 s in E-84; 600 s CPU per ILP, 4 workers).
- **Graded 17 of 28** (11 found no schedule in 600 s; 6 of the 17 not proved optimal, so their
  ratios understate the gap). On these: the better list schedule is 1.077 x the ILP's best
  (max 1.24), within 10% on 11 of 17, at it on 5. s4 1.055 (13), s5 1.148 (4).
- **Critical path is the wrong default on large plans:** plan order is better on 16 of 17, 0
  the other way (mean 1.077 vs 1.192 x the ILP's best). On E-84's smaller plans they were even.
- **D-85 reading:** with E-84, 201 of 212 plans graded: 1.017 x optimum on average, within 10%
  on 94.5% (derived from both summaries): **the bar is met overall**, but not on the largest
  many-target plans, which are the MTMD cases that matter. 11 plans (90-406 operations) stay
  ungraded.
- **So:** scheduling is done for small and medium plans; on large ones list scheduling leaves
  5-24% (a lower bound) and its priority rule matters. D-85's fallback applies there: a search
  over priorities (classical, no RL).

### E-86 (2026-11-13) Final B3, method-v3: the 1:1 engine check passes again, same numbers as E-67
coe9, `scripts/bench.py` at `6161ea9` (SPEC 0.44, method-v3), `outputs/bench/b3_v3.jsonl`
(`dmfb_sweep_v1`, 491 dyadic 1:1 dilutions d 4-8, fluid goal; reuses `b3.jsonl`). A test,
never a win (D-71). **Checks pass:** 3a 0, 3b 0. Every number equals E-67: ours / NFSP (441
solved) d 4-6 1.000, d 7 1.007, d 8 1.053; ours / proved optimum 1.073 (180); ours / planner
0.641 (436 / 55 / 0); 60 s = 900 s. The 7 methods new since E-67: MTMD, DDMT, Fukui beat
(0.641, the same plans as DFM); robust 0.984 (110, 55 / 55 / 0); Dong 5 ties; MTWM 1.012
(27 / 396 / 68) and TVODA 1.011 (27 / 397 / 67) level; WSPM 0.989 (394 / 76 / 21) level;
SIMOP 1.032 (7 / 411 / 73) and FacDA 1.036 (0 / 417 / 74), NFSP 1.027 (0 / 383 / 58) cheaper
on some deep dilutions: method-v3 is not optimal on deep 1:1 dilutions, as E-67 says. The
"0 problems (too few)" lines in the reading are methods whose own goal is steps or waste,
which B3 does not run (fluid only). Supersedes E-67 as the paper's B3 table.

### E-85 (2026-11-13) Final B2 part (a), method-v3 with all 16 published methods: beats 11, level with NFSP and Dong
coe9, `scripts/bench.py` at `6161ea9` (SPEC 0.44, method-v3 frozen, D-83),
`outputs/bench/b2a_v3.jsonl` (132 problems of `litbench_paper_v1` x 3 goals = 396 pairs; reuses
`b2_paper.jsonl`). **Our method is the same as E-65 to the last digit** (60 s = 900 s; these
small problems end early): against our planner fluid 0.932 (56 / 76 / 0), steps 0.998
(35 / 97 / 0), waste 0.765 (62 / 70 / 0), never dearer; above proved optima fluid 1.6% (86),
steps 0 (108), waste 2.6% (78); no plan 0.

**Reading (D-69, own goal, 900 s), 16 methods:**
- **Beats** (own goal, n): DFM steps 120, Generic steps 128, FacDA fluid 120, MRCM fluid 131,
  e-MRCM fluid 131, DFMM waste 119, MTWM waste 119, robust waste 105 (0.750), TVODA fluid 116
  (0.905), WSPM fluid 128 (0.960), Fukui fluid 119 (0.695).
- **Level:** NFSP fluid 128 (1.000 [0.989, 1.016], 111 / 13 / 4, as E-65); Dong fluid 10
  (all 10 tied, under every goal).
- **Too few problems (D-69):** MTMD 3, DDMT 2, SIMOP 2 (all won).
- Off own goal: every method beaten under every goal except NFSP waste reads "loses"
  (1.046 [1.015, 1.085], 110 / 12 / 6; small-waste ratios, as E-65) and robust fluid level
  (0.987 [0.972, 1.008], 95 / 7 / 3).
- Losses anywhere: 1 each to FacDA, MTWM, TVODA (fluid), 3 to robust (fluid), 1 to WSPM
  (steps), NFSP 4 fluid / 6 waste. Supersedes E-65 as the paper's B2(a) table.

### E-84 (2026-11-13) Scheduling gap (D-85): list scheduling is optimal on small and medium plans; the largest are ungraded
`scripts/schedule_gap.py`, records `outputs/schedule_gap/records_all.jsonl` (212 plans: the
sharing pass on `tiny_exact_v1`, `val_s1_v2` ... `val_s5_v2`; default platform, changeover 0;
ILP 60 s CPU, Mac). SPEC 0.46 + the ILP timeout fix below.
- **Bar met as written** on the 184 plans the ILP answered: the better list schedule is 1.011 x
  the optimum on average, within 10% on 97.3%, at the optimum on 169 (max 1.54).
- **By stage:** tiny, s1, s2, s3: at the optimum on all 130 (ILP under 2.2 s). s4: 1.024, 95%
  within 10%, on its 20 answered plans. s5: 1.048, 88% within 10% (below the 90% line alone).
- **Not graded:** the ILP found no schedule in 60 s on 28 of 212 (13%): 20 of 40 s4 and 8 of
  42 s5, the largest plans (90-406 operations). HiGHS's own bound there is useless (~0). A simple
  bound (max of critical path with dispense lead, mix work / mixers, detect work / detectors)
  puts the list schedule at 1.48 x it on average (1.06-3.26; within 10% on 1 of 28). That bound
  ignores ports and storage, so it is loose; the true gap on these plans is unknown, between
  "none" and "up to ~3x".
- **Priorities:** critical path better on 18, plan order on 13, tied on the rest; neither
  dominates (mean 1.017 vs 1.018 of the optimum). Taking the better of the two is cheap.
- **Bug fixed during the run:** `exact_makespan` crashed when HiGHS hit its time limit with no
  schedule; it now returns no makespan and the proved bound (`IlpResult.lower_bound`), test
  added. Records of s4-s5 re-run after the fix.
- **Reading:** scheduling is done for small and medium plans (s1-s3, most of s4-s5). Whether
  list scheduling is good on the largest plans is open (Q-147 stays open for them).

### E-83 (2026-11-12) M10 built: list scheduling of sample-prep plans (SPEC 0.46)
`meda.pipeline` (`platform.py`, `opgraph.py`, `schedule.py`, `schedule_ilp.py`),
`configs/platform/meda_default.yaml` (placeholder durations: dispense 1, mix 2, detect 4,
changeover 2 ticks; 4 mixers, 2 detectors), `tests/pipeline/test_schedule.py` (23 tests;
acceptance (b) under `-m slow`). Uncommitted at writing.
- **Acceptance met:** (a) the doc's 4-mix example: critical path gives makespan 4, nothing
  stored; plan order gives 6 with M1's output stored 2 ticks. (b) Every sharing-pass plan of
  `val_s1_v2` to `val_s5_v2` schedules under both priorities and passes `validate_schedule`;
  tampered schedules fail on the right rule. (c) Deterministic. (d) The ILP is never above the
  list schedule on `tiny_exact_v1` (equal on all 10 plans tried) and gives 4 on the hand case.
- **Design finding:** plain list scheduling deadlocked on `val_s5-006` (storage capacity 2):
  critical-path order filled storage with droplets nothing could use up. Fixed by a safety
  check: an op starts only if the remaining ops can still run one at a time in plan order
  within storage (the DAG validator guarantees the plan order). Regression test added.
- **First look (illustrative, 6 problems of `val_s3_v2`, no conclusion):** critical-path
  priority is sometimes *worse* than plan order (val_s3-000 18 vs 17, val_s3-002 20 vs 18 ticks;
  the ILP finds 17 and 18), so the priority rule matters; the ILP solves s3-size plans in under
  1 s. Measuring this properly is plan 8.2.

### E-82 (2026-11-12) Prior check (D-82): the network cannot pick the search's moves
`outputs/bench/prior.jsonl` on coe9 (`prior_check.py`, commit a25a1f3, round 2's network
`copy_v`, method-v3 search 300 s CPU, 24 workers), val s3-s5 (122), fluid, A3's best run as
the reference.
- **Search beats the best run at 300 s on 54 of 82 s4-s5** (s4 25/40, s5 29/42; s3 25/40).
- **Ranks of the tree's moves under the network (s4-s5, 147 moves):** median rank 6 of a
  median 34 legal moves; **in its top 10% on 48 of 147 (33%; a flat prior gives 10%)**; in its
  top 5 on **13 of 55** positions with 50+ legal moves (24%). By set, top 10%: s3 17/49,
  s4 13/57, s5 35/90.
- **Reading (D-82): fails** (bar: half and half). The network is about 3x better than flat
  but would have to keep a third or more of the moves to keep most of the search's winners:
  a 2-3x narrowing at best, against leaves that cost minutes each. It stays out of the method.
- Aside: even on s3 and s5 the tree contributes about 2-3 moves per winning plan (49 moves on
  25 s3 wins, 90 on 29 s5 wins).

### E-81 (2026-11-12) Finisher check (D-81): the tree picks only 0-2 moves of 22-174
`outputs/bench/finisher.jsonl` on coe9 (`finisher_check.py`, commit 45c08b8, method-v3 search,
900 s CPU, 10 workers), A3's 10 val s4-s5 losers; 9 done (val_s5-041 still running after 1 h,
its lookahead-3 finish).
- **The search chose only 0-2 moves of plans 22-174 steps long** on all 9; the rest is the
  finisher's. On big problems the method is the finisher plus one or two searched moves.
- **Lookahead-3 finish of the search's prefix reaches the best run on 4 of 9 (bar 8): fails.**
  It helps where the best run is `share_mrcm_look3`: s5-038 2,758 vs greedy 3,130 (best run
  2,780), s5-033 1,691 (= best run), s4-036 964 (best 975), s4-025 2,355 (=). It does not reach
  the runs that won with other variants: `share_orders` (s4-012 2,607 vs 2,600; s4-017 2,265
  vs 2,264), `share_look3` without MRCM (s4-010 3,463 vs 3,460), and s4-011 (3,182 vs 3,180),
  s4-035 (1,930 vs 1,900). Remaining gaps 0.03-1.6%.
- Lookahead-3 finishes take 8-2,342 s CPU (greedy MRCM 194-313 s on the long ones): one
  finish costs more than the search's whole budget allows per leaf.
- **Reading:** the root cause of the s4-s5 losses is depth, not time or one finisher: each
  leaf needs a full finish (minutes on long plans), so the tree never gets past the first
  moves, and the plan is only as good as one planner variant, while the best of 4 runs gets
  four. The greedy finisher is the cause on s5-038 and s5-033 only.

### E-80 (2026-11-12) Causal check (D-80): the novel intermediates cause the gains
`outputs/novel/causal.jsonl` on coe9 (`causal_check.py`, commit e1c6492, method-v3 search,
300 s CPU, 24 workers), 59 of E-78's winning problems with a novel intermediate (up to 10 per
set, the 4 runs under 120 s in total).
- **Outside the planner's recipes: 247 of 253 novel intermediates (98%)** are made by no
  target's own plan (each target alone, plain and with MRCM's trees); all 6 exceptions on s4.
- **Ablation: one novel move explains at least half the search's gain on 46 of 59 (78%).**
  By set: s1 8/10, s2 8/10, s3 9/9, s4 8/10, s5 9/10, `val_emrcm_v1` 4/10. Median share
  explained by the best single move 1.00 (emrcm 0.33, s2 0.75); by all novel moves from the
  first one on, 1.00 in every set (the cost before the first novel move is no better than the
  reference).
- **Reading (D-80): holds.** The droplets are made for several targets at once (not a step of
  any one target's recipe), and finishing just after a novel move instead of just before
  accounts for the gain. On the 3-fluid mixtures (`val_emrcm_v1`) the gain is spread over
  several novel moves rather than one. Caveats: shares are capped at 1 (a move can be worth
  more than the whole gain, as the finisher after it is greedy); the ablation uses the
  search's own finisher, so "worth" is measured by that finisher.

### E-79 (2026-11-12) Fair time (D-77): an hour fixes half the losses; fails the bar
`outputs/bench/fair_1h.jsonl` on coe9 (`/tmp/fair_few.py`, commit 6959ef5, A3 search
(`switch`), 3,600 s, 3 workers, the 10 val s4-s5 problems where A3's search lost (E-77);
A3's recorded best run is the reference). Clock: as `fair_few.py` sets it (D-78: CPU time
for code at or after 9f617a6); coe9 had ~37 of 40 cores held by another user's jobs when it
started.
- **At 3,600 s: cheaper than the best run on 3 (s4-012 2,597 vs 2,600; s4-035 1,865 vs 1,900;
  s4-036 952 vs 975), level on 2 (s4-011, s4-017), dearer on 5:** s4-010 3,463 vs 3,460
  (0.1%), s4-025 2,371 vs 2,355 (0.7%), s5-033 1,699 vs 1,691 (0.5%), s5-038 2,826 vs 2,780
  (1.7%), s5-041 4,155 vs 3,992 (4.1%; 12 leaves in the hour).
- **The pattern is the finisher mode.** All 5 that stayed in MRCM mode (`share_mrcm`) reached
  or beat the best run except s4-010 (by 3). Of the 5 that switched to `tiered`, 3 did not
  move at all from 900 s to 3,600 s (s4-025, s5-033, s5-038; 1,668, 175 and 137 leaves) and
  s5-041 is starved; only s4-036 improved.
- **Reading (D-77, at most 2 of 10 dearer): fails.** Time alone is not the root cause; after
  the switch the search stalls. Over all 82 val s4-s5 the search alone at 1 h is dearer than
  the best run on 5 (6%), by 0.1-4.1%. The next lever (D-77's fail branch) is the finisher
  after the switch.

### E-78 (2026-11-11) The unexpected-moves check (D-76): the story holds
`outputs/novel/novel.jsonl` (coe9, commit 867226f, method-v2 search, 900 s, wall clock), all
322 val problems, summarised with `novel_check.py summary=` (val_s5-041, the last, finished
2026-11-11 and changes no count: the search is dearer than the reference there; 13 of 322 are
dearer, 98 tie, 211 cheaper). Reference = best of the 4 runs and the finisher alone.
- **Search cheaper than the reference on 211 of 322; 192 of them (91%) hold a novel reused
  intermediate, against 2 of 98 ties (2%).** 123 of the 211 hold one that feeds 2+ later
  mixes (a shared novel intermediate).
- By set (cheaper / with novel (shared) / ties with novel): `val_emrcm_v1` 78 / 70 (37) / 1 of
  41; s1 20 / 20 (11) / 0 of 20; s2 27 / 26 (14) / 0 of 13; s3 27 / 21 (16) / 0 of 13; s4 30 /
  30 (26) / 0 of 1; s5 29 / 25 (19) / 1 of 10.
- **Mean gain over the reference:** 19.7% where a novel intermediate is used, 4.8% where not
  (emrcm 26.1% / 9.6%, s2 23.7% / 6.0%, s3 14.3% / 0.4%, s5 16.0% / 1.4%, s4 8.5%).
- **Largest gains** are 3-fluid single-target mixtures at 1/512: val_emrcm-0018 122 vs 671
  (the runs and the finisher alone), val_emrcm-0009 146 vs 749, val_emrcm-0007 147 vs 734;
  e.g. val_emrcm-0007 makes (1, 2, 1)/4 x4 and uses it in 3 later mixes. val_s2-019 189 vs 520.
- **Reading (D-76):** the story holds (91% vs 2%). **Caveat:** "novel" is partly tied to "a
  different plan" (a tie usually means the same plan), so the contrast with ties is weak
  evidence on its own; the stronger facts are the size of the gains where novel
  intermediates appear and that 58% of the wins reuse one in 2+ mixes. Open next: whether the
  planner's recipe space can make these compositions at all (if not, the planner cannot find
  them by construction), and an ablation (ban a novel intermediate, re-plan, cost rises).
  Figure candidate: val_emrcm-0007 or -0018, planner's plan vs the search's.

### E-77 (2026-11-11) Why the search alone loses to the 4 runs on s4-s5: starved and out-timed
Pilot A3 records (E-74, `outputs/bench/pilot_a3.jsonl`, val, fluid), offline. User: do not
drop the runs at a loss; find the root cause and fix the search. Per problem where the search
alone (its trace) is dearer than the best of the 4 runs:
- **val_s4_v2: 7 of 40, mean excess 0.7%** (largest 2.2%); **val_s5_v2: 3 of 42, 2.7%**
  (largest 6.1%); none on val s3 or `val_emrcm_v1` (E-72's counts).
- **Winning run:** `share_mrcm_look3` (lookahead over MRCM's trees) 7 of 10, `share_orders`
  2, `share_look3` 1. Target order is not the main cause; recipe lookahead is.
- **The winners had far more time:** median 112 s (s4) and 2,294 s (s5), up to 15,223 s
  (val_s5-041), against the search's 900 s.
- **The search was starved:** 1-40 leaves on most of these (val_s5-041 1 leaf, val_s4-036 2,
  val_s4-025 29, val_s5-038 30); all have T 3-10, mostly 7-10. A3's switch fired on 4 of 10.
  Its best plan came late (median 352 s / 827 s), some after 900 s (an uninterruptible finish).
- **Reading:** the same cause as N 4-5 (E-67): on many-target problems each greedy MRCM finish
  takes seconds to minutes, so the search gets a few dozen tries, and the one run that beats it
  is the slowest run with the most time. Not a flaw of the search's moves. Candidate fixes:
  equal time (give the search the time the winning run took) and a faster finisher there.

### E-76 (2026-11-11) How low can the time go? The search alone from 1 s to 900 s (B1 records)
B1 records (E-64, method-v1, coe9 under load), offline: the search alone's cheapest plan by t
(its trace, timed from its own start), at t = 1-900 s. Ratios only over problems with a plan
by t; "no plan" = problems without one yet.
- **Against the published methods (own goal):** beats DFM, Generic, FacDA, MRCM, e-MRCM and
  DFMM at every t from 1 s (e.g. MRCM 0.927 at 1 s, 0.909 at 20 s, 0.902 at 60 s, 0.890 at
  900 s). **NFSP: loses below 20 s** (1.064 at 1 s, 1.049 at 10 s), **level from 20 s** (1.032).
  Every problem in these comparisons has a plan by 20 s under steps and fluid; under waste
  (DFMM's 113) 13 still have none at 20 s, 8 at 30 s, 0 at 60 s.
- **Against the best of the 4 runs, fluid:** s1 0.884 at 10 s (all with a plan), 0.868 at
  900 s; s2 0.945 at 20 s with 16 of 100 still without a plan, all by 60 s (0.927), 0.882 at
  900 s; **s3: 11 of 100 still without a plan at 60 s, 2 at 120 s, 0 by 300 s** (0.928 at 900 s).
- **Reading:** the published verdicts hold from 20 s (60 s under waste). The floor is set by
  the time to the **first** plan, not by improvement: the search's first plan is the root's
  greedy MRCM finish, which also fills MRCM's cache and is slow on some s2-s3 problems (and on
  4-5-fluid mixtures, E-67). A plain-pass plan at the start (milliseconds) would remove the gap.

### E-75 (2026-11-11) The search alone carries every published-method verdict; the 4 runs only matter on s4, s5, held-out
B1 records (E-64, `outputs/bench/b1.jsonl`, coe9, method-v1), offline. User: "take 5
heuristics ... made a portfolio and take the min, it aint smth that great". Search alone =
cheapest plan in the search's trace by 900 s (no planner runs); against each published
method under its own goal, D-69's rule, next to the full method (search + 4 runs):
- **Identical on every row:** DFM (steps, 88) 0.809 beats; Generic (steps, 90) 0.722 beats;
  FacDA (fluid, 88) 0.827 beats; MRCM (fluid, 122) 0.890 beats; e-MRCM (fluid, 133) 0.876
  beats; NFSP (fluid, 80) 1.009 [0.980, 1.044] level; DFMM (waste, 113) 0.639 beats. The
  published methods accept mostly small problems, where the runs add nothing.
- **Where the 4 runs matter (search alone dearer than the best run, count, mean excess on
  those):** s1, s2: 0; s3: waste 6 of 100 (under 0.1%); s4: fluid 17 of 97 (1.4%), steps 18
  (5.3%), waste 21 (25.4%); s5: fluid 7 of 104 (2.7%), steps 13 (6.6%), waste 10 (12.0%);
  held-out: fluid 27 of 100 (1.3%), steps 25 (3.8%), waste 24 (26.5%). Waste ratios are large
  because waste costs are small numbers (E-65).
- **Reading:** no claim against a published method needs the portfolio. Dropping it costs
  1-3% fluid and 4-7% steps on a fifth of the big problems, more under waste; nobody else has
  plans there to compare. Whether the method becomes the search alone is the user's call.
- **Same at 60 s** (search alone by 60 s vs the full method by 900 s): DFM 0.809, Generic
  0.722, FacDA 0.832, MRCM 0.902, e-MRCM 0.888, DFMM 0.680 (10 losses, was 6), all beats;
  NFSP 1.024 [0.990, 1.064] level (14 losses, was 11). Every verdict holds at 60 s.

### E-74 (2026-11-11) Pilot A3 (D-75): passes; one finisher per problem keeps v1 and most of A's gain
`outputs/bench/pilot_a3.jsonl` (coe9, 18 workers, commit c25dc2d, SPEC 0.41), the 242
problems of E-69, fluid goal, 900 s; against E-69's v1 records (method = cheaper of search and
the best of the 4 runs).
- **A3 / v1:** N 4-5 **0.927** [0.904, 0.949], 38 / 52 / 0; DFMM losses 41 → 30 of 60 (A2 23).
  N3 0.988 [0.973, 0.999], 5 / 25 / 0; s3 0.998 [0.995, 1.000], 2 / 38 / 0; s4 0.995 [0.989,
  1.000], 6 / 32 / 2; s5 1.017 [1.000, 1.050], 1 / 40 / 1.
- **Switches:** N 4-5 57 of 90 (median at leaf 2); N3 0 of 30; s3 1 of 40; s4 4; s5 6. Mean
  leaves v1 / A2 / A3: N 4-5 34 / 7,214 / 3,357; N3 1,324 / 4,054 / 1,982.
- **Losses vs v1:** 3 in all (s4 2: one switched, one not; s5 1: switched). The wins where
  nothing switched (N3 5, s3 2) are run-to-run noise (search on a clock, other load), about
  1%.
- **Reading:** by D-75's bar A3 passes (N 4-5 below 0.98 with CI below 1 and fewer DFMM
  losses; N3, s3, s4 at or below 1; s5's CI touches 1, resting on one problem). A3 is
  method-v2. It leaves part of A2's gain (0.927 vs 0.884): 33 of 90 N 4-5 problems ran MRCM
  under 20 s a leaf on this run's load and did not switch. The switch is machine- and
  load-dependent (D-75's Mac trial); a budget-based form is the open refinement.

### E-73 (2026-11-10) One finisher per problem, by MRCM's average time: offline check
Pilot records of E-69 / E-72 (coe9), no rerun. Rule tried: per problem, v1 (greedy MRCM at
every leaf) if v1's search seconds per leaf <= X, else A2. **Hindsight:** X is applied to the
whole run's average, which a real run only knows after the fact; a real rule must decide from
its first finishes. Tuned on development sets (val), not test. Per group, mean / v1 [95% CI],
losses, problems on A2:
- **X = 1:** N3 1.042 (6, 11 of 30); N 4-5 0.884 (0, 89 of 90); s3 0.996; s4 0.995; s5 1.025
  [1.003, 1.063] (7, 16 of 42).
- **X = 5:** N3 0.996 (2, 6); N 4-5 0.884; s3 0.998; s4 0.996 (0, 15); s5 1.020 (4, 9).
- **X = 10:** N3 1.000 (0, 0); N 4-5 0.884; s3 1.004 (1, 2); s4 0.996 (0, 9); s5 1.018 (2, 6).
- **X = 20:** N3 1.000 (0, 0); **N 4-5 0.884** [0.860, 0.907] (0, 88 of 90); s3 1.000 (0, 1);
  s4 0.996 [0.991, 1.000] (0, 4); **s5 1.018** [1.000, 1.053] (2, 6).
- **X = 50:** N 4-5 0.948 (31 of 90 on A2); s5 1.001; the rest 1.000 / 0.996.
- **Reading:** a per-problem choice keeps the whole N 4-5 gain and loses nothing elsewhere
  for X from 10 to 20 (s5 within its CI, 2 losses of 42). N 4-5 sits at 24+ s per leaf (E-69),
  everything else mostly under 5 s, so 20 s has room on both sides.

### E-72 (2026-11-10) Pilot A2 (D-74): same as A; fails on N3 and s5
`outputs/bench/pilot_a2.jsonl` (coe9, 18 workers, commit 1725496, SPEC 0.40), the 242
problems of E-69, fluid goal, 900 s; read against E-69's v1 and A records with a one-off
script (method = cheaper of the search and the best of the 4 runs).
- **A2 / v1:** N 4-5 **0.884** [0.860, 0.907], 66 / 24 / 0 (passes; DFMM losses 41 → 23 of
  60, as A); **N3 1.244** [1.105, 1.403], 9 / 1 / 20 (fails); s3 0.992 [0.973, 1.008] level;
  s4 1.007 [0.990, 1.029] level; **s5 1.034** [1.004, 1.079] (fails, CI above 1).
- **A / v1 for reference:** N 4-5 0.890, N3 1.258, s3 0.993, s4 1.004, s5 1.036.
- **Finishers (means per problem):** leaves v1 / A / A2: N3 1,324 / 3,616 / 4,054; N 4-5 34 /
  7,183 / 7,214; s3 4,812 / 5,088 / 5,473; s4 2,162 / 2,087 / 1,837; s5 3,279 / 3,641 /
  3,665. A2's MRCM checks (wins over the plain pass, seconds): N3 576 (179, 294 s); N 4-5 13
  (4, 318 s); s3 4,486 (846); s4 1,655 (924); s5 2,544 (553).
- **Search alone dearer than the best of the 4 runs:** v1 / A / A2: N3 0 / 6 / 0; s4 8 / 14 /
  8; s5 3 / 6 / 6; none elsewhere.
- **Reading:** by D-74's rule A2 fails. It keeps A's gain at N 4-5 and has A's losses on N3
  and s5, although MRCM still checks hundreds to thousands of leaves there. So the loss is
  not too few MRCM finishes: where MRCM is the better finisher, a tree whose values come
  partly or wholly from the plain pass searches worse than v1's, whose every leaf is valued
  by MRCM. Mixing the two finishers in one tree does not give v1's quality.

### E-71 (2026-11-10) Planner time counted in parallel: the "no plan" cases go away
B1 records (E-64, `outputs/bench/b1.jsonl`, coe9), re-timed offline (no rerun): the time at
which our method has a whole plan, counted three ways. *Serial* (today, F-18): the 4 planner
runs one after another, then the search. *Parallel*: the 4 runs side by side (each run's plan
counts once that run is done), the search after the slowest. *All5*: the search beside them
from the start too (it never uses their plans). Each run's own measured time is used.
- **No plan by 900 s:** serial 97 of 1,815 (problem, goal) pairs (held-out 6 / 10 / 8, s4
  13 / 14 / 13, s5 11 / 11 / 11 under fluid / steps / waste); **parallel 0; all5 0.**
- **No plan by 60 s:** serial 397 (held-out 45-48, s3 10-12, s4 50-51, s5 25 per goal);
  parallel 8 (s4 1-2, s5 1-2); all5 8.
- **Cost where both have a plan:** parallel / serial 0.990-1.000 at 900 s and 0.991-1.000 at
  60 s; all5 / serial 0.989-1.000 at 900 s, 0.968-1.000 at 60 s (waste goal gains most).
- **Reading:** the "no plan" cases are an artefact of counting the 4 runs' times as a sum,
  not of the method; with 4 cores they vanish. How to count is the user's call (Q-144).

### E-70 (2026-11-10) Trial v3 (D-73): planner jumps do not pay
`outputs/bench/pilot_v3.jsonl` (coe9, commit e9888ab, SPEC 0.39), same 242 problems as E-69,
read with a one-off comparison script (per problem, fluid goal; search alone = cheapest plan
in its trace; method = cheaper of search and the best of the 4 planner runs).
- **Bar 1 fails:** v3's search alone is dearer than the best of the 4 runs on 25 of 242
  (10.3%, bar 2%): N3 7 of 30, s4 11 of 40, s5 7 of 42; none on N 4-5 or s3. A's search
  alone (no jumps): 26; v1's: 11.
- **Bar 2 fails:** v3's search alone / v1's method 1.054 [1.024, 1.088], 45 / 107 / 90
  (w / t / l). By group: N3 1.334, N 4-5 0.944, s3 1.050, s4 1.053, s5 1.094.
- **Against A (same finisher, jumps the only change):** no fewer losses to the runs (25 vs
  26), and slower: mean leaves on N 4-5 114 vs A's 7,183; s3-s5 more leaves than A. v3's
  method / v1's method on N 4-5 0.944 vs A's 0.890.
- **Reading:** by D-73's rule (neither bar), jumps do not pay; reported, not kept. v3 also
  carries A's over-eager switch (E-69), so its N3 and s5 numbers are partly A's.

### E-69 (2026-11-10) Pilot A (D-72): a big gain at N 4-5, but the switch fires too often
`outputs/bench/pilot_v1.jsonl` and `pilot_a.jsonl` (coe9, 18 workers each, side by side,
commit 2e4061f, SPEC 0.39), `val_emrcm_v1` + `val_s3_v2` to `val_s5_v2`, 242 problems, fluid
goal, 900 s. Method = cheaper of the search and the best of the 4 runs, any time.
- **N 4-5 (D-72's first bar): passes.** A / v1 0.890 [0.866, 0.913], 62 / 28 / 0. Losses to
  DFMM 41 of 60 (v1) → 23 (A). Mean leaves 34 → 7,183; A switched on all 90.
- **Stages 3-5 (second bar): fails on s5.** s3 0.993 [0.974, 1.011] level; s4 1.004
  [0.997, 1.011] level (13 losses); **s5 1.036 [1.005, 1.080], CI above 1** (9 losses).
- **N3 (not in the bar, but a loss):** A / v1 1.258 [1.154, 1.380], 2 / 8 / 20.
- **Why:** the 2 s leaf limit fired where MRCM's finish is fast on average: A switched on
  24 of 30 N3, 15 of 40 s3, 28 of 40 s4, 19 of 42 s5. v1's mean leaves (900 s): N3 1,324,
  s3 4,812, s4 2,162, s5 3,279 (well under 1 s a leaf on average), against 34 on N 4-5
  (~26 s a leaf). One slow finish (cache fill, 36 busy workers) is enough to switch.
- **Reading:** by D-72's rule A fails as fixed. The gain at N 4-5 is real and large; the
  loss is the switch rule, not the plain pass. Next: the user's call on a switch that
  separates the two (D-72 left the limit fixed in advance; any change is a new decision).

### E-68 (2026-11-09) Can the search drop the 4 planner runs? Not on s4, s5, held-out
B1 records (E-64, `outputs/bench/b1.jsonl`, coe9), search alone (cheapest plan in its trace,
any time) against the best of the 4 planner runs, per set and goal. A diagnosis for the
architecture question (user: "could we possibly try to skip the planners 4 methods"); nothing
tuned on these numbers.
- **s1, s2, s3: the runs add nothing** (search alone dearer on 0 of 100 under every goal;
  s3 waste 6, by under 0.1%).
- **s4, s5, held-out: the runs still win** on 8-27 of 100 per goal. Fluid: 27 / 19 / 8
  (held-out / s4 / s5), by 1.3% / 2.0% / 6.4% on those; steps: 25 / 21 / 14, by 3.8-7.2%;
  waste: 24 / 24 / 11, by 17-27%.
- **Which run wins there:** `share_mrcm_look3` (recipe lookahead with MRCM's tree) most
  often (fluid 29 of 54, waste 34 of 59), `share_orders` (32 target orders) under steps
  (36 of 60); `share_look3` 2-6, `share` 3.
- **Reading:** on the big many-target problems the search spends its sims on single actions
  early in the plan; the target order and the recipe choice of later targets are left to its
  greedy finish, and those are exactly what the winning runs search over.

### E-67 (2026-11-09) B3, the 1:1 engine check (D-71): passes; 3-5% above the best on d 7-8
coe9, `scripts/bench.py` (summarised at `e43ec98`), `outputs/bench/b3.jsonl` (`dmfb_sweep_v1`,
491 dyadic dilutions d 4-8, one 1-unit droplet, fluid goal), method-v1. A test, never a win.
**Checks pass:** 3a (ours cheaper than NFSP) 0, 3b (proved optima dearer than NFSP) 0.
- Ours / NFSP (441 solved): d 4-6 1.000, d 7 1.007, d 8 1.053; ours / bit scanning 0.86 to 0.60.
  Ours / proved optimum 1.073 (180). 60 s and 900 s the same.
- On 1:1 one-target dilution DFM, Generic, DFMM, MRCM, e-MRCM, MTMD, DDMT and Fukui all give the
  same plans (436 / 55 / 0, 0.641). FacDA (74 losses, 1.036), NFSP (58, 1.027), SIMOP (73,
  1.032), MTWM (68, 1.012) and TVODA (67, 1.011) are cheaper on some problems: our method is not
  optimal on deep 1:1 dilutions. Not a claim either way (D-71), reported as it is.

**Q-142 breakdown (E-66 records, by N-T, 900 s).** DFMM is also far above the bound where we are
(N4-T1 5.41, N5-T1 6.27), so **the bound is loose on 4-5 fluids**. But at N 4-5 **the search adds
almost nothing over the planner** (ours / bound 5.43-9.25 vs planner 5.63-9.25; at N 3 it takes
4.67 to 1.67), and DFMM beats us on 307 of 512 (N4-T1, ours / DFMM 1.02) and 353 of 512 (N5-T1,
1.10): the 660 of E-66. Both causes hold; the search's failure at N 4-5 is the one to explain.

**Why the search stalls at N 4-5 (same records):** it is starved of leaves. Every N 4-5
problem hits the time cap, but the search finishes only 105 leaves on N4-T1 and 28 on N5-T1
(2,779 on N2-T1, 1,779 on N3-T1), and 2-10 on N 4-5 with T >= 2. That is about 9 s a leaf on
N4-T1 and over 400 s on N5-T5: the greedy MRCM finisher is slow on 4-5-fluid mixtures at 1/512
(MRCM's own tree search declines most of these, E-66). The trace holds about one entry, and the
search beats the planner on 44 of 512 (N4-T1), 3 of 512 (N5-T1) and 0-8 of 50 elsewhere (N 3:
484 of 512). The planners also take longer (N5-T5 716 s), so search time runs past 900 s.

### E-66 (2026-11-09) B2 part (b), e-MRCM's protocol: beats FacDA, MRCM, e-MRCM; weak on 4-5 fluids
coe9, `scripts/bench.py` (SPEC 0.34 run, summarised at `e43ec98` with F-18's rule),
`outputs/bench/b2_emrcm.jsonl` (`test_emrcm_v1`, 2,847 problems, fluid goal), method-v1.
**Reading (D-69, own goal, 900 s; same at 60 s):** beats FacDA (510: 502 / 8 / 0, mean 0.637),
MRCM (653: 504 / 149 / 0, 0.835), e-MRCM (863: 714 / 149 / 0, 0.802). DFM, Generic and DFMM
are not graded (fluid is not their goal) but read: DFM 0.375, Generic 0.520, **DFMM 0.708 with
660 losses of 2,046** (level, not beaten). No plan on 4 problems.

- **Against our planner:** 0.848 [0.839, 0.857], 1,296 / 1,547 / 0. **Proved optima:** 12.7%
  above on average (65 proved). **Ours / bound: 4.0 overall.**
- **By N (fluids) and T (targets), ours / bound:** N2 1.03-1.31; N3 1.67-1.76; **N4 5.4-7.2;
  N5 6.7-9.3.** e-MRCM (our reading) accepts N2 all, N3 142 of 712, N4 10, N5 none.
- **Next to e-MRCM's printed Table III (not graded, L-7):** our mixes and waste are below the
  paper's at N2, above at N3 (N3-T5 mixes 29.9 vs 23.8), and far above at N4-N5 (N5-T5 mixes 64
  vs 23, waste 173 vs 33). Our weights are per kind (every reagent 8), not e-MRCM's, so this is
  not like for like, but the gap at N4-N5 is too large to be the weights alone.
- **Weak spot (Q-142):** many-reagent mixtures at precision 1/512. Either the bound is loose
  there or our plans are poor; DFMM's 660 wins say at least part is our plans.

**Also (B1, E-64 records): every "no plan by 900 s" is planner time.** All 97 problem-goal pairs
with no plan at 900 s have a planner plan, but the four planner variants' summed time is 903 s
to 20,640 s (s4-075, s4-088, s5-096 above 16,000 s). So the gap is how F-18 counts time (the
variants run one after another, each on the clock), not a failure to find a plan. Pairs: s4 40,
s5 33, held-out 24, as E-64's re-summarised table counts them.

### E-65 (2026-11-08) B2 part (a), the papers' worked problems (D-70): beats six, level with NFSP
coe9, `scripts/bench.py` at `fbd4679` (SPEC 0.34), `outputs/bench/b2_paper.jsonl` (132
problems of `litbench_paper_v1` × 3 goals), method-v1. **Reading (D-69 rule, own goal, 900 s):**
beats DFM (steps, 120), Generic (steps, 128), FacDA (fluid, 120), MRCM (fluid, 131), e-MRCM
(fluid, 131), DFMM (waste, 119); **level with NFSP** (fluid, 128: mean 1.000 [0.989, 1.017],
median 0.992, 111 / 13 / 4). 60 s and 900 s are the same (every search ends early on these
small problems). Coverage is high here (119-131 of 132): these are the papers' own problems.

- **Against our planner:** fluid 0.932 (56 / 76 / 0), steps 0.998, waste 0.765; never dearer.
- **Proved optima:** fluid 1.6% above on average (86 proved), steps exact (108), waste 2.6% (78).
- **NFSP under waste reads "loses"** (mean 1.046 [1.015, 1.085]) although we win 110 of 128 and
  lose 6: the mean ratio is pulled up by a few problems where the waste cost is tiny, so a
  small absolute difference is a large ratio. Not NFSP's own goal (our NFSP is its fluid
  variant), so not in the reading; reported as it is. The 4 fluid losses keep NFSP level.
- The set was seen in development (E-29, E-62), as D-70 says.

### E-64 (2026-11-08) B1, the paper test sets (D-69): beats six published methods, level with NFSP
coe9, `scripts/bench.py` at `91cb874` (SPEC 0.33), `outputs/bench/b1.jsonl` (1,815 problem-goal
pairs: 605 problems × 3 goals), method-v1 (flat prior, greedy MRCM finishes, 256 sims, 900 s).
**Reading (D-69, own goal, 900 s):** beats DFM (steps, 88 problems), Generic (steps, 90), FacDA
(fluid, 88), MRCM (fluid, 122), e-MRCM (fluid, 133), DFMM (waste, 113); **level with NFSP**
(fluid, 80: mean ratio 1.009 [0.980, 1.044], median 0.991, 50 / 19 / 11). Same verdicts at 60 s.
Every published method is beaten under every goal except NFSP (fluid level, waste level 1.049
[0.943, 1.169]; steps 0.528).

| set (900 s) | ours / planner: fluid | steps | waste | no plan | ours / bound (fluid) |
|---|---|---|---|---|---|
| s1 | 0.868 (57/43/0) | 0.974 | 0.737 | 0 | 1.428 |
| s2 | 0.882 (54/46/0) | 0.911 | 0.812 | 0 | 1.818 |
| s3 | 0.928 (68/32/0) | 0.863 | 0.757 | 0 | 1.293 |
| s4 | 0.943 (67/13/17) | 0.957 | 0.825 | 3 | 1.420 |
| s5 | 0.918 (57/40/7) | 0.946 | 0.812 | 1 | 1.502 |
| held-out | 0.976 (60/13/27) | 0.967 | 0.822 | 0 | 1.042 |

- **Coverage is low past stage 2:** the published methods accept s1 42-78 of 100, s2 0-54, s3
  0-16, s4 0-9, s5 10-19, held-out 0-4. Stages 3-5 rest on the bound and our planner.
- **Proved optima:** fluid s1 1.060 above the optimum (37 proved), s2 1.025 (10), s3 1.004 (14);
  steps within 0.3% wherever proved; waste 8-14% above (s1, s2, s3, s5).
- **At 60 s:** 11 / 17 / 20 problems of s3 / s4 / s5 have no plan yet, and on the held-out set
  and s4 under waste our method is dearer than the planner alone (1.297, 1.191). By 900 s all
  but 4 have a plan.
- **Our method loses to our own planner** on 27 of 100 held-out (fluid; 24-25 under the other
  goals) and 17 of 100 s4 problems at 900 s: the search does not start from the best planner's
  plan, its leaves use the weaker greedy pass (Q-140). *Reporting error, fixed by F-18: these rows read the search alone; re-summarised below.*
- An experiment, Q-125 stays open.
- **Re-summarised 2026-11-09 (F-18, `bench.py` at `e43ec98`, same records):** our method =
  the cheaper of the best planner and the search, the planners' time on the clock. At 900 s:

  | set (900 s) | ours / planner: fluid | steps | waste | no plan (fluid / steps / waste) | ours / bound (fluid) |
  |---|---|---|---|---|---|
  | s1 | 0.868 (57/43/0) | 0.974 | 0.737 | 0 / 0 / 0 | 1.428 |
  | s2 | 0.882 (54/46/0) | 0.911 | 0.812 | 0 / 0 / 0 | 1.818 |
  | s3 | 0.928 (68/32/0) | 0.863 | 0.757 | 0 / 0 / 0 | 1.293 |
  | s4 | 0.936 (62/25/0) | 0.942 | 0.751 | 13 / 14 / 13 | 1.394 |
  | s5 | 0.908 (54/40/0) | 0.932 | 0.780 | 11 / 11 / 11 | 1.450 |
  | held-out | 0.971 (53/41/0) | 0.956 | 0.753 | 6 / 10 / 8 | 1.040 |

  No losses to our own planner anywhere (was 27 held-out, 17 s4, 7 s5). But **more problems
  have no plan by 900 s** (s4 13, s5 11, held-out 6-10; was 3, 1, 0): the four planner variants
  run first and their summed time is now on the clock, so where they take most of the 900 s
  neither the planner's plan nor the search's later plans count. Published-method verdicts
  unchanged (six beaten under their own goal, NFSP level: fluid 1.009 [0.980, 1.044], waste
  1.048 [0.941, 1.168]); the comparisons are paired on problems where we have a plan. The 60 s
  table was not pasted; to be re-read.

### E-63 (2026-11-07) Time of our method per stage (E-61 and E-62 records)
One-off read on coe9 of `outputs/finish/{greedy_c,wins_w}.jsonl` (search over the greedy MRCM
pass, flat prior, 256 sims, 900 s cap, one core per problem). Seconds: total = whole search;
to best = when the plan it ends with was found (trace).

| set | n | mean total | median total | mean to best | capped at 900 s |
|---|---|---|---|---|---|
| C3 | 30 | 672 | 900 | 86 | 18 |
| C4 | 32 | 823 | 901 | 370 | 27 |
| C5 | 37 | 669 | 900 | 240 | 22 |
| val_s1_v2 (W) | 7 | 123 | 76 | 4 | 0 |
| litbench_s1_v1 (W) | 22 | 187 | 55 | 3 | 1 |
| litbench_paper_v1 (W) | 17 | 27 | 29 | 1 | 0 |
| litbench_s2_v1 (W) | 8 | 821 | 901 | 431 | 7 |

- On full-size s3-s5 (set C) two thirds of the searches hit the 900 s cap; the final plan is
  found after 1.5 (s3) to 6 (s4) minutes on average. On s1 it is found in seconds.
- The planner alone takes 0.1-2 s; the method is about 100x slower for its 10% (E-61).
- Limits: only hard subsets (set C, set W); not run on the problems already near the bound or
  on s1-s2 as a whole; "to best" on capped runs may undercount (a later plan was possible).

### E-62 (2026-11-07) Published wins (D-66): our method catches 162 of 167; 5 left, two by far
`search_check.py sets=W finishers=share_mrcm uniform=256 sims=256 workers=30`, code `e07ae66`,
coe9, `outputs/finish/{wins_w.jsonl,wins_w.log}` there, 17 min. Set W: 167 problems where a
published method is cheaper than the old best planner (154 s1-s2 / lit-bench, 13 s3-s5). New
planner first (off the clock), then the search (flat prior, greedy MRCM finishes) where a method
still wins. Problems a method beats us on, old planner -> new planner -> search:

| source | old | new | search | | method | old | new | search |
|---|---|---|---|---|---|---|---|---|
| litbench_paper_v1 | 55 | 17 | 1 | | DFM | 6 | 1 | 1 |
| litbench_s1_v1 | 35 | 22 | 2 | | FacDA | 65 | 46 | 3 |
| litbench_s2_v1 | 36 | 8 | 1 | | Generic | 19 | 1 | 0 |
| val_s1_v2 | 14 | 7 | 0 | | DFMM | 33 | 9 | 1 |
| val_s2_v2 | 14 | 1 | 0 | | MRCM | 116 | 0 | 0 |
| val_s3_v2 | 3 | 2 | 1 | | e-MRCM | 8 | 0 | 0 |
| val_s4_v2 | 2 | 0 | 0 | | NFSP | 5 | 4 | 1 |
| val_s5_v2 | 8 | 2 | 0 | | | | | |

- **Reading (D-66, fixed in advance): most published wins closed** (the new planner closes 108
  of 167; on the 59 left the search is at or below the best published method on 54, bar 2/3).
  Q-138 closed.
- **Left (5):** litbench_s1-052 FacDA 76 vs ours 141 (1.855); val_s3-015 NFSP 76 vs 138
  (1.816); litbench_s1-090 FacDA 328 vs 402 (1.226); litbench_s2-021 DFMM 215 vs 250 (1.163);
  litbench_paper-053 FacDA 261 vs 262 (1.004).
- The search does most of the work on FacDA (46 -> 3) and on the val s1 / lit-bench s1 sets;
  MRCM's and e-MRCM's wins are gone with the planner alone.
- The two gaps near 1.8x are too large for search to close; they look like a recipe our planner
  cannot build at all (FacDA's factorised dilution, NFSP's plan), not a choice it gets wrong.
  Not yet looked at.
- Limits: one seed; flat prior; 900 s cap; costs 64/8/1 only; "caught" includes ties.

### E-61 (2026-11-07) Greedy MRCM finisher (D-65): the search makes the recipe choice itself
`search_check.py sets=C finishers=share_mrcm uniform=256 sims=256 workers=30`, code `4d8f59b`,
coe9, `outputs/finish/{greedy_c.jsonl,greedy_c.log}` there; read with `planner_check.py
search=<E-39 race>,<E-60>,<this> look=<E-58 records>`. Set C (99), flat prior, 256 sims, plans
counted if found by 900 s. Leaves finished by MRCM's tree with greedy recipe choice (no
lookahead). Below / mean cost ratio:

| set | search (leaf finisher) | vs old planner | vs new planner |
|---|---|---|---|
| C (99) | uniform (plain pass) | 83, 0.828 | 54, 0.963 |
| C (99) | uniform/strong (lookahead 3 + MRCM) | 82, 0.794 | 72, 0.916 |
| C (99) | **uniform/share_mrcm (greedy MRCM)** | 90, 0.781 | **79, 0.900** |
| C3 (30) | strong / greedy | 23, 0.770 / 24, 0.771 | 20, 0.904 / 21, 0.905 |
| C4 (32) | strong / greedy | 28, 0.818 / 32, 0.794 | 24, 0.941 / 29, 0.914 |
| C5 (37) | strong / greedy | 31, 0.793 / 34, 0.777 | 28, 0.903 / 29, 0.884 |

- **Reading (D-65, fixed in advance): the search makes the recipe choice itself; no faster
  chooser is needed** (greedy 0.900 vs strong 0.916, better, not just within 0.01). Q-137
  closed.
- **Greedy beats lookahead inside the search**, on every stage (C3 equal, C4 and C5 clearly):
  each greedy finish is 2.5x faster, so the search sees more leaves by 900 s, and its own
  branching covers the alternatives lookahead would roll out. Lookahead pays in the planner
  alone (E-58), not under the search.
- **The method on set C is now search over the greedy MRCM pass:** 10.0% below the new best
  planner, below it on 79 of 99; 21.9% below the old best planner, below on 90 of 99.
- Limits: one seed; flat prior only; 900 s cap (the gain over strong may partly be the cap:
  strong finishes on s5 overran it, E-60).

### E-60 (2026-11-07) Search over the stronger planner (D-64): a better finisher makes the search add more
`search_check.py sets=C finishers=strong uniform=256 sims=256 workers=30`, code `3a0d3ed` (after
F-17), coe9, `outputs/finish/{strong_c.jsonl,strong_c.log}` there, about 50 min; read with
`planner_check.py search=<E-39 race>,<this> look=<E-58 records>`. Set C (99), flat prior, 256
sims; strong plans counted if found by 900 s. Below / mean cost ratio:

| set | search (leaf finisher) | vs old planner | vs new planner |
|---|---|---|---|
| C (99) | uniform (plain pass) | 83, 0.828 | 54, 0.963 |
| C (99) | **uniform/strong (new planner)** | 82, 0.794 | **72, 0.916** |
| C3 (30) | uniform / strong | 23, 0.777 / 23, 0.770 | 18, 0.911 / 20, 0.904 |
| C4 (32) | uniform / strong | 30, 0.860 / 28, 0.818 | 16, 1.008 / 24, 0.941 |
| C5 (37) | uniform / strong | 30, 0.843 / 31, 0.793 | 20, 0.967 / 28, 0.903 |

- **Reading (D-64, fixed in advance): a stronger finisher makes the search add more** (mean
  ratio to the new planner 0.916 vs 0.963, 0.047 lower, bar 0.02; below on 72 vs 54). Q-136
  closed.
- **The search over the new planner is 8.4% below it** on average and below it on 72 of 99;
  20.6% below the old best planner. The gain grows with size: C3 almost unchanged (0.904 vs
  0.911), C4 and C5 much larger (0.941 vs 1.008, 0.903 vs 0.967).
- **Fewer, better leaves win:** the strong finisher fits about half the leaves per second (Mac
  trial, D-64) but each is a better estimate. Search and planner are complements: better
  finishes make the search's choices better, not redundant.
- Cost: some s5 searches ran past 900 s (one finish takes minutes); only plans found by 900 s
  count. The run took about 50 min on 30 workers (E-39's plain run: 51 of 99 capped).
- Limits: one seed; flat prior only (no network arm with the strong finisher); 900 s cap.

### E-59 (2026-11-06) Search re-check (D-63): the search still beats the stronger planner, by far less
`planner_check.py search=outputs/expert/round2/race.jsonl look=outputs/planner/look3.jsonl`,
code `7f0f8a5`, coe9, `outputs/planner/recheck.log` there. Set C (99 full-size s3-s5 problems),
E-39's race records (256 sims, 900 s cap, leaves finished by the plain pass); new planner = min
(old best planner, `share_mrcm_look3`). Below / mean cost ratio:

| set | arm | vs old planner | vs new planner | new planner / old |
|---|---|---|---|---|
| C (99) | net | 84, 0.840 | 53, 0.983 | 0.869 |
| C (99) | **uniform** | 83, 0.828 | **54, 0.963** | 0.869 |
| C (99) | zero | 29, 0.931 | 21, 1.119 | 0.869 |
| C3 (30) | uniform | 23, 0.777 | 18, 0.911 | 0.854 |
| C4 (32) | uniform | 30, 0.860 | 16, 1.008 | 0.866 |
| C5 (37) | uniform | 30, 0.843 | 20, 0.967 | 0.884 |

- **Reading (D-63, fixed in advance): the search still earns its place** (below the new planner
  on 54 of 99, bar 33). Q-135 closed.
- **But most of its margin was the planner's greedy recipe choice:** the new planner alone is
  13.1% cheaper than the old on C; the search's average gain drops from 17.2% to 3.7%. On C4
  the search is below on half (16 of 32) but dearer on average (1.008).
- The ratios above count the search alone; in use one would take the cheaper of the search and
  the new planner, so the combined gain over the new planner is at least what the 54 problems
  give (not computed).
- The network arm (`net`) is no better than the flat prior (53 vs 54, 0.983 vs 0.963); the
  network alone (`zero`) is dearer than the new planner on average (1.119).
- Unfair to the search in one way: its leaves are finished by the plain pass, not the new
  planner (15x slower). A search over the new planner is untested.
- Limits: one seed; costs from runs at different times but all deterministic.

### E-58 (2026-11-06) Recipe choice (D-62): lookahead removes every loss of MRCM's recipe
`scripts/planner_check.py sets=val planners=share,share_mrcm,share_look3,share_mrcm_look3
workers=30`, code `46a71e5`, coe9, `outputs/planner/{look3.jsonl,look3.log}` there. 242 val
problems (s1-s5, held-out), 4 target orders in every planner.

| pair | cheaper / dearer | mean ratio |
|---|---|---|
| share_mrcm vs share | 122 / 17 | 0.893 |
| share_mrcm_look3 vs share | **149 / 0** | **0.879** |
| share_look3 vs share | 63 / 0 | 0.988 |
| share_mrcm_look3 vs share_look3 | 123 / 8 | 0.890 |

- **Reading (D-62, fixed in advance): the greedy choice was the problem.** With lookahead over
  each group's 3 cheapest recipes, MRCM's recipe is dearer than the plain pass on 0 of 242
  (bar 12), 12.1% cheaper on average; it fixes all 17 of E-57's losses. Q-134 closed.
- **The gain is the recipe, not the lookahead:** lookahead alone gives 1.2% (0.988); with
  MRCM's tree 12.1%. Against the fair control (`share_look3`) it is cheaper on 123, dearer on
  8, 11% cheaper on average.
- **Cost: time.** Median seconds per problem: share 0.1, share_mrcm 0.6, share_look3 0.0,
  share_mrcm_look3 1.5 (about 15x the plain pass). As the search's leaf finisher this would
  slow every finish by the same factor.
- Held-out row from the log: share_mrcm / share 0.980, 17 / 14 / 9 (as E-57). Per-set rows for
  the lookahead variants are in `look3.jsonl` on coe9, not copied here.
- **Published wins left, against the cheapest of the four planners** (val sets only; one-off
  read of `look3.jsonl` with `planner_check.literature()`, 2026-11-06): DFM 0 of 30, FacDA 7 of
  30, Generic 0 of 34, DFMM 1 of 34, MRCM 0 of 44, NFSP 4 of 17, e-MRCM 0 of 13. Same as E-57 on
  the val sets: lookahead removes our losses to the plain pass, not the wins left to FacDA and
  NFSP. DFMM's 8 wins on litbench_s2 (E-57) were not rechecked (not in this run).
- Limits: one cost model, one seed; lookahead width 3 only; no search on top.

### E-57 (2026-11-06) Planner check (D-61): MRCM's tree makes the planner 11% cheaper and removes MRCM's and e-MRCM's wins, but is dearer on 7%
`scripts/planner_check.py workers=30`, code `3426fb8`, coe9, `outputs/planner/{records.jsonl,
run.log}` there. Both planners (4 target orders, no lookahead) on every problem; published
methods' costs from the lit-bench records (s3-s5 from `runs/full`).

| set | n | share_mrcm / share | cheaper / equal / dearer | median s (share / mrcm) | methods beating us: before -> after (of those they take) |
|---|---|---|---|---|---|
| val_s1 | 40 | 0.952 | 14 / 26 / 0 | 0.0 / 0.0 | DFM 2->0, FacDA 9->7 /30, Generic 3->0, DFMM 1->0, MRCM 10->0 /27 |
| val_s2 | 40 | 0.738 | 26 / 14 / 0 | 0.0 / 1.8 | DFMM 8->1 /15, MRCM 13->0 /17 |
| val_s3 | 40 | 0.892 | 15 / 25 / 0 | 0.0 / 0.1 | NFSP 3->2 /12 |
| val_s4 | 40 | 0.887 | 28 / 7 / 5 | 1.5 / 3.6 | e-MRCM 3->0 /5, NFSP 0->0 /1 |
| val_s5 | 42 | 0.908 | 22 / 17 / 3 | 0.1 / 0.9 | e-MRCM 6->0 /8, NFSP 2->2 /4 |
| held-out | 40 | 0.980 | 17 / 14 / 9 | 0.7 / 1.2 | - |
| litbench_s2 | 100 | 0.766 | 58 / 42 / 0 | 0.0 / 0.7 | DFMM 23->8 /48, MRCM 29->0 /41 |

- **Reading (D-61, fixed in advance): (1) yes, (2) no → a separate variant only.** Cheaper
  than the plain pass on 82 of 162 s3-s5 + held-out problems (bar 1/4), but dearer on 17 of 242
  val problems (7.0%, bar 5%), though 10.7% cheaper on average (0.893). Check passed: at or
  below MRCM on all 13 of set B. Q-133 closed.
- **The dearer cases are the greedy choice, on many targets only:** s4 5, s5 3, held-out 9; none
  on one-target sets. A recipe cheaper for this delivery can leave a pool that serves later
  targets worse. As a variant beside the others (our best planner is already the cheapest of
  `share`, `share_look3`, `share_orders`), it is never dearer by construction.
- **It removes most published wins:** MRCM 52 -> 0, e-MRCM 9 -> 0, DFM 2 -> 0, Generic 3 -> 0,
  DFMM 32 -> 9. **Left:** FacDA 7 of 30 (s1), DFMM 9 (s2 mixtures), NFSP 4 (s3, s5).
- **The gain reaches well past MRCM's own problems:** 11% on s3-s5, where MRCM alone does not
  apply (demand > 1 or many targets); 26% on s2 mixtures.
- Time: median 0.0-3.6 s per problem (plain 0.0-1.5 s).
- Limits: no lookahead or extra orders on either side; one cost model; the search's finishes
  still use the plain pass.

### E-56 (2026-11-06) Finisher test on set F (D-60): the search improves DFM, only weakly FacDA, Generic, DFMM
`scripts/search_check.py sets=F finishers=share,paper sims=256 workers=30`, code `bfb0fee`,
coe9, `outputs/finish/{finish_f.jsonl,run_f.log}` there. Per method its 13 best problems
against our planner; flat prior, 256 sims, 900 s cap (no search with a method finisher hit it).

| method | search with the method's finishes: below it | ratio to it | search with our planner's finishes: below it | ratio to it |
|---|---|---|---|---|
| DFM | **5/13** | 0.950 | 11/13 | 0.818 |
| FacDA | 2/13 | 0.987 | 10/13 | 0.898 |
| Generic | 3/13 | 0.921 | 6/13 | 0.863 |
| DFMM | 4/13 | 0.957 | 10/13 | 0.796 |

- **Reading (D-60, fixed in advance): 1 of 4 improved (DFM); FacDA, Generic and DFMM a weak
  gain.** The search does not improve most published methods put at its leaves; with MRCM
  (E-55) it improves 2 of the 5 tested. Q-132 closed.
- **As expected in D-60, the gain depends on the finisher.** These four build a fixed recipe
  whatever is on chip, so the search can only make one of its droplets more cheaply; MRCM
  re-plans around what is on chip and gains more (7 of 13). Search over a planner is not
  finisher-agnostic.
- **The search over our planner beats each method on its own best problems:** below DFM on
  11, FacDA 10, DFMM 10, Generic 6 of 13; 10-20% cheaper on average; and it is cheaper than the
  search over the method itself for all four (mean cost / our planner 0.74-0.84 vs 0.81-0.91).
- Budget is not the limit: with method finishes the searches end in a median 6-40 s, and the
  race is flat after 60 s.
- Limits: 13 problems per method, one seed, one budget; s1-s2 sizes only (where these methods
  apply).

### E-55 (2026-11-06) Finisher test (D-55): the search improves MRCM put at its leaves
`scripts/search_check.py sets=B finishers=share,mrcm sims=256 workers=26`, code `53d2f06`
(search check as of `9bffa3e`), coe9, `outputs/finish/{finish_b.jsonl,run.log}` there. Set B:
13 `val_s2_v2` single-target mixtures where MRCM beats our best planner; flat prior, 256 sims,
900 s cap.

| search | finisher | below planner | <= MRCM | below MRCM | ratio to planner | ratio to MRCM | capped | median s |
|---|---|---|---|---|---|---|---|---|
| uniform | share (ours) | 11/13 | 7 | 6 | 0.674 | 1.334 | 3 | 155 |
| uniform | mrcm | 13/13 | 13 | 7 | 0.522 | 0.949 | 5 | 566 |

Race (mean cost / best planner if stopped at t; with a plan by t): `share` 0.836 (13), 0.731,
0.675, 0.674, 0.674 at 1/10/60/300/900 s; `mrcm` 0.849 (6), 0.652 (10), 0.523 (13), 0.522, 0.522.

- **Reading (D-55, fixed in advance): the search improves MRCM.** With MRCM finishing the
  leaves it is below MRCM on 7 of 13 (bar >= 5), never dearer (13 of 13 at or below, as
  built), and 5.1% below MRCM on average. Q-128 closed.
- **The finisher matters more than the search budget:** with our sharing pass at the leaves
  the search is below MRCM on 6 of 13 but 33% dearer on average; swapping in MRCM takes the
  mean from 0.674 to 0.522 of our planner. The gain over MRCM is in place by 60 s.
- MRCM leaves are slower: 6 of 13 have no plan by 1 s, the median run takes 566 s, and 5 of
  13 hit the 900 s cap (their best plan so far counts).
- Limits: 13 problems, one seed, one budget; s2 mixtures only; a droplet left part-way
  through an n-input mix is not reused (D-55).

### E-54 (2026-11-04) Race at 40 targets (D-59): the network does not make search faster
`scripts/search_check.py sets=T sims=1,16,256 uniform=256 workers=30`, code `9bffa3e`, coe9,
`outputs/scale/{search_t.jsonl,search_t.log}` there. 10 problems with 40 targets (E-53's probes);
round 2's V network. Mean cost / planner if stopped at t (problems with a plan by t):

| search | sims | 1 s | 10 s | 60 s | 300 s | 900 s |
|---|---|---|---|---|---|---|
| net | 1 | 1.000 (0) | 0.998 (2) | 0.974 (4) | 0.934 (9) | 0.924 (10) |
| net | 16 | 1.000 (0) | 0.996 (2) | 0.974 (4) | 0.955 (9) | 0.938 (10) |
| net | 256 | 1.000 (0) | 0.993 (2) | 0.974 (4) | 0.955 (9) | 0.931 (10) |
| uniform | 256 | 1.000 (0) | 0.993 (3) | 0.971 (5) | 0.947 (9) | 0.935 (10) |
| zero | 1 | 1.000 (0) | 1.000 (0) | 1.000 (1) | 1.000 (1) | 1.000 (1) |
| zero | 16 | 1.000 (0) | 1.000 (0) | 1.000 (0) | 1.000 (0) | 1.000 (0) |
| zero | 256 | 1.000 (0) | 1.000 (0) | 1.000 (0) | 1.000 (0) | 1.000 (0) |

- **Reading (D-59, fixed in advance): no speed gain.** No arm passes D-43 at 10 s or 60 s:
  `net` is level with or 0.003-0.005 dearer than `uniform`, and dearer on more problems than
  cheaper at 10 s; `zero` is dearer on 2-3 problems. Q-131 closed: even where the planner
  finish is slow (26 s), the network does not speed the search up.
- **The network alone cannot plan at 40 targets.** `zero` (value head, no planner) finishes 1
  problem of 10 at 1 sim and none at 16 or 256 in 900 s, and never beats the planner's cost.
  It was trained on at most 10 targets, so part of this may be generalisation (D-59 caveat).
- **The search over the planner still pays at this size:** 6.5-7.6% below the planner by
  900 s with or without the network (`uniform` 0.935; best arm `net` 1 sim 0.924, a 0.011
  gap outside the fixed times and below 0.02). At 60 s it is 2.6-2.9% below.
- Limits: 10 problems, one seed, six arms against one control; probes outside SPEC 1.3.

### E-53 (2026-11-04) Scale check (D-58): at 40 targets one planner finish takes a median 26 s
`scripts/scale_check.py workers=30`, code `179f7ac`, coe9, `outputs/scale/{records.jsonl,run.log}`
there. 10 problems per size over s5's three many-target cells; one finish from the start and one
from halfway along its plan; cap 1800 s.

| size | n | targets (median) | median s | start median | midpoint median | max | over cap |
|---|---|---|---|---|---|---|---|
| s5 (val_s5_v2) | 10 | 8.5 | 2.05 | 2.87 | 1.24 | 8.28 | 0 |
| t20 (probe) | 10 | 20 | 5.02 | 7.90 | 4.49 | 36.60 | 0 |
| t40 (probe) | 10 | 40 | 25.63 | 45.24 | 21.24 | 185.68 | 0 |

- **Reading (D-58, fixed in advance): the finish is unaffordable at t40** (median 25.6 s >= 10 s):
  in the race's 60 s the search with planner finishes gets about 2 leaves. s5 and t20 stay
  affordable (2.1 s, 5.0 s). Step 2 (race the network at t40) waits for the user's go-ahead.
- Finish time grows faster than the target count: ×2.4 from s5 to 20 targets, ×5.1 from 20 to
  40. The midpoint is cheaper than the start (fewer targets left), so leaves deep in the tree
  cost less than the root's.
- Limits: 10 problems per size, one seed; t20 and t40 lie outside SPEC 1.3's training ranges,
  and the network was trained on s1-s5 sizes.

### E-52 (2026-11-04) Goal check (D-57): under steps-first and waste-first the search still reaches the optimum
`scripts/goal_check.py workers=36`, code `d750638`, coe9, `outputs/goals/records.jsonl` there.
E2's 399 small problems × 3 goals, all 1197 done. Gap = cost / optimum - 1 on proved problems.

| goal | problems | proved | searched | planner gap | planner over 2% | after search gap | after search over 2% |
|---|---|---|---|---|---|---|---|
| fluid | 399 | 65 | 3 | 2.5% | 4.6% | 0.1% | 0.0% |
| steps | 399 | 238 | 22 | 2.8% | 9.2% | 0.3% | 1.3% |
| waste | 399 | 228 | 43 | 296.4% | 18.9% | 2.1% | 2.2% |

- **Reading (D-57, fixed in advance): no room under any goal.** After the flat-prior search
  with planner finishes, at most 2.2% of proved problems stay > 2% above the optimum (bar
  1/4) and the mean gap is at most 2.1% (bar 5%). Step 2 (a network trained on a new goal) is
  not run.
- The planner itself misses more under the new goals (steps 9.2%, waste 18.9% of problems
  > 2% above; waste's mean 296% is a few problems where the planner wastes units and the
  optimum wastes none, each wasted unit costing 65,536), and the search closes nearly all of
  it. Same pattern as E-51: where planner finishes exist, lookahead over them fixes the
  planner's misses without learning.
- Limits: small problems only (where optima can be proved); `fluid` uses the optima on record
  (65 proved), so its row is a check, not new evidence. No lexicographic violation was raised.

### E-51 (2026-11-03) Set D (D-56): where published methods beat our planner, the network still does not help
Code `41ab788`, workstation. Step 1: `lit_bench_full.py seconds=600 workers=36`, all 122
`val_s3-s5_v2` problems, records `notes/lit_bench/runs/full/records.jsonl` there. Step 2:
`search_check.py sets=D agent=round2/copy_v sims=256 uniform=256 workers=28`, 900 s cap,
`outputs/setd/{records.jsonl,run.log}` there.

**Published methods at full size** (ratio = cost / best planner, where they apply):

| | NFSP accepted | NFSP < / = / > | e-MRCM accepted | e-MRCM < / = / > |
|---|---|---|---|---|
| s3 (40) | 12 | 3 / 1 / 8 | 0 | - |
| s4 (40) | 1 | 0 / 0 / 1 | 5 | 2 / 0 / 3 |
| s5 (42) | 4 | 2 / 0 / 2 | 8 | 6 / 1 / 1 |

They apply to few problems: NFSP 17 of 122 (two fluids only, targets on the 1/2^d grid), e-MRCM
13 of 122 (demand 1 only, M-smooth denominators). Where they apply they beat our best planner on
13 (NFSP 5, e-MRCM 8): set D. NFSP median 0 s, max 1,592 s per problem.

**Search on D** (13 problems; "<= lit" = at or below the cheaper published method):

| search | below planner | ratio to planner | <= lit | no plan | capped | median s |
|---|---|---|---|---|---|---|
| net 256 (prior + planner finish) | 13 | 0.754 | 11 | 0 | 0 | 56 |
| uniform 256 (flat prior) | 12 | 0.750 | 10 | 0 | 2 | 247 |
| zero 256 (no planner) | 8 | 0.848 | 5 | 2 | 0 | 13 |

Race, mean cost / planner if stopped at t: net 0.858 / 0.785 / 0.754 at 1 / 10 / 60 s, uniform
0.843 / 0.790 / 0.755, zero 0.961 / 0.947 / 0.897.
- **Reading (D-56, fixed in advance; 13 >= 10 so it counts): no speed gain.** At 10 s net 0.785
  vs uniform 0.790 (cheaper on 3, dearer 1); at 60 s 0.754 vs 0.755 (5 / 2). The network does
  not help the search where our planner is weak at full size. Q-129 closed: no. The s2 result
  (set B, E-39) does not carry to full size, as E-41 found for mixtures. n = 13, one seed.
- **The search beats the published methods where they beat our planner:** at or below them on
  11 of 13 with the network, 10 with the flat prior, at ~25% under our planner. The gain comes
  from lookahead with planner finishes.
- **The network finishes its simulations ~4x sooner** (median 56 s vs 247 s, none capped vs 2),
  but the cost by any time is the same: it reaches the same plans no earlier.
- **No-planner search does better here than on C** (0.848 vs 0.891 on finished plans, E-36; 2 of
  13 unfinished) but stays well behind planner finishes (0.750).

### E-50 (2026-11-03) Head check (D-54): ranking loss helps a lot, still below the bar
`scripts/head_check.py`, code `c45e0dc`, workstation (cuda), `outputs/heads/{run.log,
metrics.jsonl,table.json,*.pt}` there. E-49's data: `train_100000.jsonl`, graded on its 60
held-out problems (445 sibling groups); each arm from round 3's network, whole network trained,
6 epochs; 8,287 s for all four. head_best = share of sibling groups where spent + predicted
finish picks the planner's cheapest sibling; top2 = the cheapest is among the head's two best;
error in cost units, median.

| arm | head_best | top2 | bound_best | chance | head error |
|---|---|---|---|---|---|
| global (control) | 0.378 | 0.589 | 0.355 | 0.208 | 144 |
| moves | 0.382 | 0.557 | 0.355 | 0.208 | 127 |
| rank | 0.488 | 0.661 | 0.355 | 0.208 | 830 |
| moves_rank | **0.519** | **0.679** | 0.355 | 0.208 | 987 |

Runner-up gap 7 on every row.
- **Reading (D-54, fixed in advance): no arm reaches 0.55**, so the head cannot rank siblings
  well enough to go into the search; Q-125 (the claim) is next.
- **The ranking loss is the change that matters:** +0.11 over the control (0.378 → 0.488), more
  than 33x the data gave in E-49 (+0.04). Training on the order, not the cost, was the right
  idea; the cost error (830, 987) is meaningless for those arms, as the loss ignores an offset.
- **Reading the moves adds little on its own** (+0.004, though its cost error falls 144 → 127),
  and +0.03 on top of the ranking loss.
- **The control reproduces E-49** (0.378 vs 0.387), so the setup is sound.
- **More epochs would not help.** Per epoch (held-out head_best), rank: 0.45, 0.49, 0.48, 0.50,
  0.46, 0.49; moves_rank: 0.48, 0.48, 0.51, 0.50, 0.49, 0.52, while the training loss keeps
  falling (2.2 → 1.8 / 1.75). Flat from epoch 1-2 on, around 0.49-0.50; the swings (±0.03) are
  the noise of 445 groups (one standard error ≈ 0.024). The 0.52 is the best epoch, not a trend.
- **Closest so far, still short:** 0.52 means the head misses the planner's cheapest sibling
  about half the time; top2 0.68 means pruning to two children before planner finishes would
  lose it a third of the time. Trained on planner labels it can at best rank as the planner
  does (D-54), so even at the bar its use would be speed, not quality.

### E-49 (2026-11-03) Data scaling check (D-53): more clean data helps, far too slowly
`scripts/scaling_check.py` + `scripts/imitation_check.py`, code `f9320c1`, workstation,
`outputs/scaling/{held.jsonl,train_*.jsonl,n*/,check.json,run.log}` there. Labels: round 3's
network plays fresh s4-s5 problems by sampling; at 8 positions per line, the position and 6
children labelled with the planner finish (clean, no search). Copy: value head only
(`arm=visits value_coef=1`, no visit counts), from round 3's network, on nested sets of 3k, 10k,
30k and 100k positions (epochs 100, 40, 15, 6; the 100k set gave 95,108 training steps). Check:
60 separate held-out problems, 3,015 positions, 445 sibling groups. head / bound picks best =
share of sibling groups where spent + predicted (bound) finish picks the planner's cheapest
sibling; errors in cost units, medians.

| network | head error | runner-up gap | head picks best | bound picks best | chance |
|---|---|---|---|---|---|
| n3000 | 194.3 | 7 | 0.344 | 0.355 | 0.208 |
| n10000 | 181.4 | 7 | 0.380 | 0.355 | 0.208 |
| n30000 | 161.0 | 7 | 0.373 | 0.355 | 0.208 |
| n100000 | 138.9 | 7 | 0.387 | 0.355 | 0.208 |

Median cost to finish (target) 741 on every row.
- **Reading (D-53, fixed in advance): data helps, slowly** (0.34 → 0.38 → 0.37 → 0.39). Not
  +0.05 at every tripling (+0.036, -0.007, +0.014); +0.043 overall, above the 0.02 "not data"
  line. D-53 leaves this case to a decision.
- **The error falls, but as a weak power law.** 33x the data cuts the head's error by 28% (194
  → 139), about N^-0.10. To reach the runner-up gap (7) the error must fall ~20x more; at this
  rate that needs on the order of 10^13 times the data. **Extrapolation, unverified**, but no
  feasible amount of bulk labels closes it.
- **The trained head barely beats the free bound.** At 100k it picks the planner's sibling 39%
  of the time vs the bound's 36% (chance 21%); at 3k it was below the bound.
- **What it means:** with clean labels and 33x more of them, the head still cannot rank sibling
  moves the way the planner does, which is the least a replacement for the planner must do.
  Lack of data is not the main obstacle: predicting the whole cost to within ~1% (gap 7 of 741)
  is.

### E-48 (2026-11-02) Gain head (D-52): weak signal, does not help pick moves
`scripts/gain_check.py` + `scripts/imitation_check.py`, code `d5e239b`, workstation,
`outputs/gain/{labels.jsonl,copy/,check.json,run.log}` there. Labels: round 2 + 3 demos, up to
300 training problems per stage + all held-out, 1,597 problems, 93,185 positions with a gain
target, 17,891 above 0 (19%), 3,469 s. Copy: 10 epochs from round 3's network, value target =
-gain x 0.01; last epoch held-out visit agreement 0.75, value error 26.6 cost units (25-31 from
epoch 4 on). Check: the 79 held-out problems, 646 s replay. pred = predicted gain (median);
planner / gain picks best: share of sibling groups where spent + planner (- predicted gain)
picks the cheapest sibling.

| held-out | positions | with gain | gain | pred if gain | pred if none | AUC | groups | planner picks best | gain picks best | chance |
|---|---|---|---|---|---|---|---|---|---|---|
| s1 | 296 | 0.10 | 65 | 9.5 | 3.1 | 0.79 | 39 | 0.85 | 0.74 | 0.27 |
| s2 | 273 | 0.10 | 8.5 | 1.8 | 3.8 | 0.37 | 53 | 0.87 | 0.87 | 0.41 |
| s3 | 701 | 0.22 | 2 | 7.5 | 6.8 | 0.57 | 118 | 0.84 | 0.76 | 0.35 |
| **s4-s5** | **4,704** | **0.23** | **65** | **17.3** | **9.6** | **0.66** | **696** | **0.75** | **0.74** | **0.35** |
| s4 | 2,965 | 0.25 | 70 | 23.2 | 13.7 | 0.67 | 435 | 0.74 | 0.75 | 0.35 |
| s5 | 1,739 | 0.20 | 27 | 8.2 | 4.7 | 0.64 | 261 | 0.76 | 0.72 | 0.34 |

- **Reading (D-52, fixed in advance), held-out s4-s5: fails both bars.** Gain picks the best
  sibling 0.74 vs the planner's 0.75 (needs +0.05); AUC 0.66 < 0.7. Step 4 (search on C) is not
  run.
- **There is a signal, but it is weak and shrunk.** AUC 0.66 on s4-s5 (0.79 on s1) is above
  chance: predictions are higher where a gain exists (17 vs 10). But where a gain exists the
  head predicts 17 against a true 65, and it predicts ~10 where there is none. Subtracting it
  moves siblings by noise about as often as it moves them right, so it does not beat the planner.
- **On mixtures (s2) it is wrong-signed** (AUC 0.37), as the value head was in E-46/E-47.
- **The planner alone picks the best sibling at 75% of s4-s5 groups.** Whatever ranks siblings
  has to beat that, on a quarter of the groups.
- **Caveat: the label depends on how much search the position got.** A gain is "this search
  found a finish cheaper than the planner's from here", so positions the search visited more
  have more chance of a gain, whatever the position is like. Part of what the head is asked to
  learn is how hard the search looked, which is not in its input.

### E-47 (2026-11-02) Bound check (D-51): the bound covers about half the cost; the head ranks no better than the bound
`scripts/resolution_check.py`, code `d95a913`, workstation, `outputs/expert/round4/bound.{log,json}`
there (same data and network as E-46, 1,355 s). Excess = target - bound; projected = head
error / median target x median excess; beats planner = share of positions whose target is
below the planner finish, beat by = median margin there. Picks-best columns: share of sibling
groups where that measure picks the cheapest sibling.

| | target | bound | excess (median / rel) | projected | runner-up gap | beats planner / by | head picks best | bound picks best | planner picks best | chance |
|---|---|---|---|---|---|---|---|---|---|---|
| train small | 136 | 130 | 3 / 0.02 | 0.5 | 1 | 0.17 / 3 | 0.59 | 0.64 | 0.91 | 0.45 |
| held s1 | 76 | 6 | 71 / 0.84 | 34 | 2 | 0.10 / 65 | 0.47 | 0.43 | 0.87 | 0.28 |
| held s2 | 206 | 40 | 138 / 0.78 | 47 | 8 | 0.10 / 12 | 0.35 | 0.65 | 0.88 | 0.42 |
| held s3 | 246 | 108 | 70 / 0.28 | 33 | 3.5 | 0.24 / 10 | 0.42 | 0.54 | 0.84 | 0.35 |
| **held s4-s5** | **777** | **339** | **340 / 0.46** | **62** | **16** | **0.24 / 65** | **0.43** | **0.46** | **0.77** | **0.35** |
| train s4-s5 | 668 | 324 | 195 / 0.43 | 16 | 7 | 0.25 / 66 | 0.51 | 0.55 | 0.79 | 0.39 |

- **Reading (D-51, fixed in advance), held-out s4-s5: the bound carries most of the cost**
  (excess 340 < half of 777, just), **but the projected error on the excess is still too
  coarse** (62 vs runner-up gap 16). On this projection a head on the excess above the bound
  would still not rank sibling moves on full-size problems.
- **The trained head ranks no better than the free bound.** Picking the cheapest sibling: head
  0.43, bound 0.46, chance 0.35 on held-out s4-s5; on mixtures (s2) head 0.35 (below chance),
  bound 0.65. On no stage does the head beat the bound by more than noise; it learned nothing
  a two-line conservation formula does not already give.
- **The bound explains where the no-planner search works.** On the small problems the bound is
  within 2% of the target (excess 3 on 136, projected error 0.5 vs gap 1): the no-planner
  search does well there (17 of 23, E-35-E-45). On s1-s5 the bound is 28-84% short of the
  target and the no-planner search fails. The value it needs is mostly "how far above the
  bound", and that is what no one gives it.
- **Where the planner can be beaten: a quarter of positions, by a lot.** At 24% of held-out
  s4-s5 positions the search found a finish cheaper than the planner's, by a median 65 (8% of
  the cost, 4x the runner-up gap). Elsewhere the planner's finish is the best seen (residual 0
  at the median, E-46). So "cost above the planner" is zero at three positions in four and
  large at the fourth: a learnable "is the planner beatable here, and by how much", which a
  head on top of the planner finish would learn (option A of D-51), not measured.
- **Caveats:** the projection assumes the head's relative error stays as now on a smaller
  quantity, which a head trained for it may beat; targets are cheapest-seen (noisy); "beats
  planner" counts positions inside search trees, which overlap; held s1 (53 groups) is small.

### E-46 (2026-11-01) Resolution check (D-50): the value head recomputes the planner's cost, ten times too coarsely
`scripts/resolution_check.py`, code `024527b`, workstation, `outputs/expert/round4/
resolution.{log,json}` there (`workers=36`, per_stage 50, 415 problems, 1,348 s). Round 3's
network on the rounds 2 + 3 demos. Siblings = children of one position, compared on whole-plan
cost (spent + remaining). Costs in cost units.

| | candidates (median / p90) | share tried | sibling groups | runner-up gap | head error | gap > error | head picks best | planner picks best | chance | target (median) | median target - planner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train small | 38 / 110 | 0.06 | 342 | 1 | 24 | 0.14 | 0.59 | 0.91 | 0.45 | 136 | 0 |
| held s1 | 29 / 202 | 0.37 | 53 | 2 | 36 | 0.25 | 0.47 | 0.87 | 0.28 | 76 | 0 |
| held s2 | 413 / 662 | 0.05 | 85 | 8 | 70 | 0.06 | 0.35 | 0.88 | 0.42 | 206 | 0 |
| held s3 | 165 / 689 | 0.18 | 216 | 3.5 | 115 | 0.09 | 0.42 | 0.84 | 0.35 | 246 | 0 |
| **held s4-s5** | **85 / 513** | **0.10** | 1,040 | **16** | **142** | **0.13** | **0.43** | **0.77** | **0.35** | 777 | **0** |
| train s4-s5 | 58 / 313 | 0.15 | 978 | 7 | 54 | 0.32 | 0.51 | 0.79 | 0.39 | 668 | 0 |

- **Reading (D-50, fixed in advance), held-out s4-s5:** policy: **a prior has room** (median 85
  candidates, 10% tried); value: **the head cannot resolve the choice that matters** (runner-up
  gap 16 < head error 142); residual: |target - planner| 0 vs target 777, **the cost above the
  planner is the smaller quantity.**
- **The policy guess was wrong.** Positions have dozens to hundreds of moves (s2 mixtures
  413) and the search tries a tenth of them, so a prior could steer. That a flat prior matched
  the network (E-36, E-41) is not because there is nothing to steer.
- **The value guess holds, strongly.** The best and the runner-up sibling differ by ~1-2% of
  the cost (16 on 777); the head is off by ~9x that on new s4-s5 problems (2-3x even on its
  training data). Only 13% of sibling choices are wider than its error. It picks the best
  sibling 43% of the time against 35% by chance; the planner finish picks it 77%.
- **Why: the targets are the planner's own finish.** At the median position the target equals
  the planner's cost to finish exactly (residual 0, every stage). The search's "cheapest plan
  seen" is, at most positions, the planner finish it evaluated there. So the value head has been
  trained to recompute, from features, an exact cost the planner computes for free, and it
  does so to about +/-15%, where the choice turns on 1-2%. (This also makes "planner picks best"
  partly circular: the targets are mostly its own numbers.)
- **What this means:** the cost is arithmetic the environment can do exactly (SPEC rule 1);
  the network should not be asked to reproduce it. Its useful job is the part the planner
  gets wrong: where, and by how much, a position can be finished more cheaply than the
  planner's finish (the residual, zero at the median position). AlphaGo's analogue: the value
  net was blended with rollouts, not used to recompute them. How often and how large the
  residual is not measured (the median hides it).
- **Caveats:** targets are the demos' cheapest-seen plans (noisy for rarely tried siblings);
  round 3's network only; the share tried counts every position with visit counts, including
  deep ones with few visits.

### E-45 (2026-11-01) AlphaZero loop pilot (D-49): own-outcome targets do not lift it
`scripts/zero_loop.py`, code `c5f797c`, workstation, `outputs/zero/pilot/` and
`outputs/zero/pilot.log` there (`turns=8 workers=36 device=cuda threads=16`, start = round 3's
network). No-planner search, 256 simulations, on A (23), B (13), C3 (30); below = cheaper than
the best planner; ratio = to the planner, where finished.

| turn | A below / unf / ratio | B below / unf / ratio | C3 below / unf / ratio | **all below / unf** | all ratio |
|---|---|---|---|---|---|
| 0 | 17 / 0 / 0.816 | 0 / 10 / 1.000 | 7 / 13 / 0.952 | **24 / 23** | 0.882 |
| 1 | 16 / 1 / 0.849 | 2 / 8 / 0.868 | 9 / 9 / 0.948 | 27 / 18 | 0.894 |
| 2 | 14 / 1 / 0.849 | 2 / 8 / 1.032 | 7 / 11 / 1.011 | 23 / 20 | 0.936 |
| 3 | 15 / 1 / 0.849 | 2 / 9 / 0.827 | 7 / 11 / 1.024 | 24 / 21 | 0.921 |
| 4 | 14 / 1 / 0.870 | 1 / 10 / 0.891 | 9 / 11 / 0.901 | 24 / 22 | 0.885 |
| 5 | 15 / 1 / 0.867 | 3 / 8 / 0.799 | 9 / 10 / 0.932 | 27 / 19 | 0.887 |
| 6 | 14 / 1 / 0.869 | 0 / 11 / 1.000 | 6 / 15 / 0.940 | 20 / 27 | 0.903 |
| 7 | 15 / 1 / 0.847 | 1 / 10 / 0.945 | 8 / 12 / 0.972 | 24 / 23 | 0.906 |
| 8 | 14 / 2 / 0.874 | 0 / 11 / 1.098 | 10 / 11 / 0.942 | **24 / 24** | 0.916 |

- **Reading (D-49, fixed in advance): does not climb.** Turn 8 vs turn 0: 24 → 24 below, 23 →
  24 unfinished (bar: ≥ 29 below, ≤ 23 unfinished). By D-49 the loop stops and is reported.
- **No trend, only noise.** Across turns "below" moves 20-27 and "unfinished" 18-27 with no
  direction; turn 1 (27 / 18) is the best and is not held. A turn-to-turn swing of ±3-4 is
  about the bar's size, so a gain of a few problems could not have shown at 66 problems
  anyway; there is no sign of one.
- **Small problems got slightly worse.** A: 17 → 14-16 below, ratio 0.816 → 0.874, one or two
  unfinished from turn 1 (none at turn 0). Where the no-planner search already worked, its own
  outcomes pulled it down a little rather than up.
- **Mixtures (B) still mostly unfinished** (8-11 of 13 every turn): own play does not teach it
  to finish them.
- **What this rules out, at this scale:** that the planner-based targets alone (planner-judged
  visit counts, cheapest-seen values) held the network back. Swapping them for its own
  outcomes, with nothing else changed, did not help.
- **Self-play got worse too, and failures took over the value data.** From `pilot.log`:

  | play turn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|
  | finished | 420/500 | 410/500 | 395/500 | 398/499 | 399/500 | 399/500 | 391/500 | 391/500 |
  | positions | 5,418 | 5,603 | 5,700 | 5,528 | 5,593 | 5,713 | 5,658 | 5,580 |
  | with failure penalty | 1,921 (35%) | 1,872 (33%) | 2,261 (40%) | 2,113 (38%) | 2,279 (41%) | 2,259 (40%) | 2,396 (42%) | 2,448 (44%) |

  Finish rate 84% → 78%. A failed game is long (turn 1: ~24 positions per failed game, ~8 per
  finished one), so 16-22% failed games give 35-44% of the value targets, all the same
  penalty number. The share grows each turn: the head is trained more and more on "this is a
  failure" and less on what a good finish costs. A plausible drift (more failures → more
  penalty targets → worse judge → more failures), **unverified** as the cause.
- **What it does not rule out (unverified):** scale (500 games per turn, 4,000 in all, vs
  millions in AlphaZero); the planner hints still in the input; the warm start from round 3.

### E-44 (2026-11-01) Fit check (D-48): the network copies what it is shown, also on new s4-s5 problems
`scripts/fit_check.py`, code `68ef31e`, workstation, `outputs/expert/round4/fit_r{3,4}.{log,json}`
there (`per_stage=150 workers=36`, ~90 s each). Round 3's network on rounds 2 + 3 (held out:
the last 5%, 92 s4-s5 problems with visit counts). Agreement = top move vs the search's most
visited; pair order = sibling positions, targets > 1% apart.

| round 3 network | train agree | held agree | train pair order | held pair order | train value error (rel) | held value error (rel) |
|---|---|---|---|---|---|---|
| small | 0.902 | – | 0.778 | – | 31 (0.15) | – |
| s1 | 0.866 | 0.768 | 0.717 | 0.604 | 45 (0.39) | 71 (0.47) |
| s2 | 0.879 | 0.760 | 0.648 | 0.625 | 43 (0.35) | 75 (0.28) |
| s3 | 0.855 | 0.804 | 0.717 | 0.722 | 47 (0.18) | 128 (0.39) |
| **s4-s5** | **0.842** | **0.780** | **0.731** | **0.668** | 73 (0.08) | 202 (0.16) |

- **Reading (D-48, fixed in advance): guide fits and generalises (0.84 → 0.78); judge fits and
  generalises (0.73 → 0.67).** Neither branch of Q-111 holds: the network is not too weak to
  represent s4-s5, and it does not merely memorise them.
- **The guide is a good copy.** On new full-size problems it picks the search's move 78% of the
  time (the copy log's ~50% `val_agree` is agreement with the sharing pass, a different
  measure). Yet as a prior it adds nothing on set C (E-36, E-39, E-41). So the limit is not the
  copy but what is copied: a search whose judge is the planner, whose moves a flat prior plus
  the same planner already finds.
- **The judge is a weak ranker everywhere, even on its own training data.** Pair order 0.65-0.78
  on training positions of every stage, small problems included (0.78, where the no-planner
  search does work, 17/23). It passed the 0.7 bar by 0.03. On new s4-s5 problems it orders
  sibling moves right 2 times in 3; over a game of dozens of moves that is enough to walk into
  dead ends (E-42, E-43). Its cost error triples on new problems (73 → 202) while its ranking
  drops less (0.73 → 0.67).
- **A caveat on the measure (and a likely cause):** a sibling's target is the cheapest whole
  plan seen through it, so a rarely visited sibling gets a dearer target from fewer tries. The
  targets themselves partly measure visits, not position quality: a hard, noisy thing to fit,
  which would explain low pair order on training data too. Not checked.
- **Round 4's network:** its held-out problems are dead-end labels (one path per game, no
  visits, no siblings), so neither reading applies (the script prints "no data"). Its training
  pair order is round 3's (0.732 vs 0.731): the dead-end labels did not change how it ranks.
- **So:** the network learns what it is given; what it is given is the planner's view. This
  points at the training targets (AlphaZero trains the value on the real outcome of its own
  play to the end, not a hand-made estimate), not the architecture.

### E-43 (2026-11-01) Expert iteration round 4 (D-47): dead-end labels move the head on average, not at the cliff
Code `b86f761`, workstation, `outputs/expert/round4/` there. **Labels** (`dead_ends.py
part=label`, round 3's network, 38 workers): 400 fresh final-weight stage draws, 184 failed
(endings: done 194, step limit 56, stopped 150); **20,934 value samples, 1,042 unfinishable
(5.0%)**. **Copy** from round 3 on rounds 2 + 3 + labels, `arm=visits value_coef=0.5`, 10
epochs, GPU (logged 4,546 s). **Re-test** `search_check.py sets=A,B,C sims=1,256 workers=28`;
the cliff check (`dead_ends.py part=zero`, 10 workers) ran at the same time, so the machine
was shared (40 threads); the zero search hit no cap, the net search's cap count barely moved.

| | R3 (E-40, E-42) | **R4** |
|---|---|---|
| **C zero 256: below planner / no plan (bar ≥ 33 / ≤ 24)** | 24 / 53 | **23 / 50** (C3 8/10, C4 4/22, C5 11/18) |
| C zero 256, ratio to planner (race, 900 s, where finished) | 0.956 (46) | 0.946 (49) |
| C net 256: below, ratio, capped | 84, 0.840, 48 | 82, 0.839, 50 |
| C network alone (zero 1): below / no plan | 13 / 52 | 13 / 53 |
| **A zero 256: below (bar ≥ 14), at opt, × opt** | 17, 6, 1.056 | **17**, 6, 1.064 |
| A net 256: below, at opt, × opt | 21, 11, 1.020 | 21, 13, 1.017 |
| A network alone: × opt | 1.286 | 1.398 |
| B net 256: ratio, ≤ MRCM; B zero 256 no plan | 0.600, 6; 10 of 13 | 0.597, 6; 9 of 13 |
| val greedy success s1 / s2 / s3 / s4 / s5 (%) | 92.5 / 65 / 77.5 / 45 / 50 | 92.5 / 50 / 80 / 37.5 / 50 |
| **Cliff: head at first unfinishable / one before (bar > 1.1)** | 0.98 (39 games) | **1.03** (33 games) |
| Head, finishable vs unfinishable positions (median cost) | 944 vs 472 | 1,197 vs 1,361 |
| Head / planner remaining at finishable positions (median) | 0.75 | 0.91 |

Held-out value error 324 (the held-out 5% are now label positions, the network's own games;
not comparable with round 3's ~180).
- **Pass bar (D-47): (a) not met, (b) met, (c) not met; the gate keeps R2.** Full size is
  unchanged: below on 23 of 99, unfinished on 50.
- **Reading (fixed in advance): not (c) → the labels did not teach the cliff; the network
  stops on s3-s5 and the question goes to the supervisor.**
- **What did change (no bar):** the head learned the average. Hopeless positions went from
  half the finishable ones (472 vs 944) to dearer (1,361 vs 1,197), and the head is less
  optimistic (0.91 vs 0.75 of the planner). It did not learn the step: one move into a dead end
  it still scores about as the move before (1.03). It sees "late and failing" games as
  expensive, not "this move made it unfinishable".
- **Possible causes, unchecked:** dead ends were 5% of this round's labels and a smaller share
  of all the value data (rounds 2-3 have none); the value head reads only the global token
  (Q-111), so it may lack the detail that tells two neighbouring positions apart; and
  "unfinishable" is the planner's verdict, which can be wrong near the cliff. 17 of the 50
  failures stayed finishable to the end (search failures, not dead ends).
- **Side results:** the network alone got worse on the small problems (1.398 vs 1.286 ×
  optimum) and on s2 / s4 greedily (50 / 37.5% vs 65 / 45%): training on its own failing games
  cost some of what round 3 had learned.

### E-42 (2026-11-01) Dead-end check (D-46): the value head is blind to dead ends
`scripts/dead_ends.py`, code `eaa1c17`, workstation, `outputs/expert/round3/dead_{practice,
zero}.{jsonl,log}` there, 14 workers each. "Unfinishable" = the planner's finish fails or does
not fit the step limit (an approximation: the planner can miss a finish that exists).
- **(1) Practice search** (56 fresh final-weight stage draws, seed 3, round 2's V prior, 256
  simulations, 600 s, as round 3's generation): positions kept 111,195, dropped 598, ended 364;
  **dropped share 0.535%** (bar 1%: not met). Guided by planner finishes, the practice search
  almost never meets a dead end, so the value data could not get many from it.
- **(2) No-planner games on set C** (round 3's network, 256 simulations): 53 of 99 failed
  (31 at the step limit, 22 stopped before the end: cause not checked, likely the time cap).
  39 of the 53 passed a point after which the planner could no longer finish, at a median 79%
  of the game; the other 14 stayed finishable to the end (search failures, not dead ends).
  The value head's remaining cost: at finishable positions a median 0.75 × the planner's
  (optimistic); **finishable positions median 944 cost units, unfinishable median 472**; at the
  cliff, head estimate / one move before **median 0.98** over 39 games (bar ≤ 1.1: met).
- **Reading (D-46, fixed in advance): (2) without (1) → take dead ends from the no-planner
  search's own failed games.** The value head scores a position the planner can no longer
  finish as no worse than the move before it, and hopeless positions on average as *cheaper*
  than finishable ones (they come late in the game, with fewer targets left). It has never been
  shown one (the value data has none by construction), and the practice search cannot supply
  them. **Q-115 confirmed** for 39 of the 53 failures.

### E-41 (2026-10-31) Q-116: on full-size s3-s5 the network does not help on mixtures
E-39's race records (`outputs/expert/round2/race.jsonl` on the workstation, round 2's V, 256
simulations, 900 s cap) split by the problem's fluid kind (`cell`). Set C has 63 mixtures and
36 dilutions. Mean cost / best planner if stopped at t:

| fluids | search | n | 10 s | 60 s | 900 s |
|---|---|---|---|---|---|
| mixture | net | 63 | 0.896 | 0.858 | 0.832 |
| mixture | uniform | 63 | **0.882** | **0.848** | **0.809** |
| mixture | zero | 63 | 0.956 | 0.944 | 0.938 |
| dilution | net | 36 | **0.887** | **0.872** | **0.855** |
| dilution | uniform | 36 | 0.913 | 0.887 | 0.862 |
| dilution | zero | 36 | 0.945 | 0.917 | 0.917 |

- **Reading (D-43's rule per fluid kind, fixed before the split was run): no gain on s3-s5
  mixtures.** The flat prior is ahead of the network at every budget (0.882 vs 0.896 at 10 s,
  0.848 vs 0.858 at 60 s). The s2 result (E-39, set B: the network helps on mixtures) does not
  carry over to full size.
- **On dilutions the network is faster:** 0.887 vs 0.913 at 10 s (0.026, past the 0.02 bar),
  0.872 vs 0.887 at 60 s. n = 36, one seed.
- **The planner is weaker on mixtures at full size:** the search gains more there (0.809 vs
  0.862 at 900 s), so the headroom is real; the network does not find it, lookahead does.
- **For the claim:** the "learning wins where hand-made planning fails" story (Go side of the
  chess-vs-Go framing) holds on s2 mixtures only. A guess, unchecked: the network practised
  few full-size mixtures, or its mixture moves copy the planner's.

### E-40 (2026-10-31) Expert iteration round 3 (D-45): the value head still cannot judge full-size problems
Code `982174b`, workstation, `outputs/expert/round3/` there. **Search** (`expert_iteration.py
small=10 first=3000 stages=1000 upto=5 weights=final seed=2 agent=round2/copy_v samples=1
value_cap=64 seconds=600 workers=28`): 1200 problems (200 small, 1000 stage draws, mostly
s3-s5); search cheaper than the planner on **948** (small 97); mean search / planner cost
0.871; 532 capped at 600 s; median 273 s; 91,521 value samples, 22,391 with visit counts
(round 2: 37,220). **Copy** (`imitation_check.py stages=5 demos=round2+round3 arm=visits
value_coef=0.5 init=round2/copy_v epochs=10 threads=16`, `round3/copy`), 3.2 h. A first
attempt at `threads=1` (~3000 s per epoch) was stopped after 2 epochs (`round3/copy_1thread`);
at 16 threads ~1010 s per epoch. A one-epoch GPU check (`device=cuda`, `outputs/scratch/
gpu_speed`) took ~300 s per epoch with the same metrics. **Re-test** `search_check.py
sets=A,B,C sims=1,256 uniform=0 workers=28`, `round3/search.{jsonl,log}`.

| | R2 (V, E-35/E-36) | **R3** |
|---|---|---|
| **C zero 256: below planner / no plan (bar ≥ 33 / ≤ 24)** | 29 / 47 | **24 / 53** (C3 7/13, C4 5/22, C5 12/18) |
| C zero 256, ratio to planner where finished | 0.891 | 0.921 |
| C net 256: below, ratio, capped | 85, 0.842, 51 | 84, 0.840, 48 |
| C network alone (zero 1): below / no plan | 9 / 48 | 13 / 52 |
| **A zero 256: below (bar ≥ 14), at opt, × opt** | 17, 6, 1.077 | **17**, 6, 1.056 |
| A net 256: below, at opt, × opt | 21, 10, 1.018 | 21, 11, 1.020 |
| A network alone: below, solved, × opt | 3, 22/23, 1.390 | 5, 22/23, **1.286** |
| B net 256: ratio, ≤ MRCM | 0.583, 6 | 0.600, 6 |
| B zero 256: no plan | 9 of 13 | 10 of 13 |
| val greedy success s1 / s2 / s3 / s4 / s5 (%) | 95 / 45 / 87.5 / 45 / 50 | 92.5 / **65** / 77.5 / 45 / 50 |
| held-out value error (cost units), epochs 1 / 2 / 3 / 10 | – | 177 / 179 / 166 / 180 |

Race on C (cost / planner at 1 / 10 / 60 / 300 / 900 s): net 256 0.943 / 0.890 / 0.857 / 0.846 /
0.839; zero 256 0.990 / 0.970 / 0.964 / 0.956 / 0.956 (46 with a plan at 900 s).
- **Pass bar (D-45): (a) not met, (b) met; the gate keeps R2.** (a) The no-planner search is
  below the planner on 24 of 99 (bar 33, R2 29) and fails to finish 53 (bar 24, R2 47): worse
  than round 2, not better. (b) On the small problems it holds (17 of 23, 1.056 × optimum).
- **Reading (fixed in advance): unfinished 53 > 36 → judging full-size problems does not come
  from this kind of data; stop the loop on s3-s5.** 2.5× the value data, mostly full-size, did
  not help the judge there: the held-out value error stays at ~180 across epochs while the
  training loss falls. The method on s3-s5 stays search with planner finishes (84 of 99, 16%
  cheaper than the best planner, unchanged).
- **Side results (no bar):** the network alone is cheaper on the small problems (1.286 vs
  1.390 × optimum) and solves more s2 mixtures greedily (65% vs 45%), but fewer s3 (77.5% vs
  87.5%). On the mixtures (B) nothing changed.
- **A likely cause, unchecked (Q-115):** `Search.samples` keeps only positions with a whole
  plan seen through them, and practice searches finish with the planner, so the value data has
  almost no dead ends. The judge's failure is exactly walking into states it cannot finish. More
  data of the same kind cannot teach that, which fits (a) getting worse rather than better.

### E-39 (2026-10-30) Cost-vs-time race (D-43): no speed gain on stages 3-5; a clear gain on mixtures
`search_check.py sets=C,B sims=256 uniform=256 workers=28`, code `0a4b15d`, workstation, round
2's V network, `outputs/expert/round2/race.{jsonl,log}` there. Cost at t = the cheaper of the
best planner and the search's plan by t, mean over problems, / best planner (problems with a
search plan by t in brackets).

| set | search | 1 s | 10 s | 60 s | 300 s | 900 s |
|---|---|---|---|---|---|---|
| C (99) | net | 0.940 (72) | **0.893** (94) | **0.863** (98) | 0.848 | 0.840 |
| C | uniform | 0.953 (73) | **0.893** (95) | **0.862** (99) | 0.844 | 0.828 |
| C | zero | 0.985 (19) | 0.952 (36) | 0.934 (43) | 0.931 (50) | 0.931 (51) |
| B (13) | net | 0.886 | **0.713** | **0.591** | 0.583 | 0.583 |
| B | uniform | 0.836 | 0.761 | 0.675 | 0.674 | 0.674 |
| B | zero | 0.998 (2) | 0.952 (4) | 0.952 (4) | 0.952 (4) | 0.952 (4) |

- **Reading on C (D-43, fixed in advance): no speed gain at these budgets.** At 10 s both 0.893
  (net cheaper on 24, dearer on 10, by small margins); at 60 s 0.863 vs 0.862 (33 / 22). At 900 s
  the flat prior is slightly ahead (0.828 vs 0.840). The 900 s rows repeat E-36 (net below on 84
  of 99, uniform 83; zero 29, 48 unfinished).
- **On the mixtures (B, reported, no bar) the network helps, in speed and in quality:** 0.713 vs
  0.761 at 10 s, 0.591 vs 0.675 at 60 s, and still 0.583 vs 0.674 at 900 s (net cheaper on 7,
  dearer on 2 at 60 s). n = 13.
- **Reading.** As a guide, the network adds nothing on full-size stages 3-5 overall, where the
  planner's finish is a good judge; it helps where the planner's finish is weak (B is by
  construction the problems where MRCM beats our planner). A hypothesis, not tested: the
  network's guidance matters where the hand-made judge is poor, as in Go. By D-43's rule its
  remaining role on stages 3-5 is the judge (round 3).

### E-38 (2026-10-30) Planner speed: where the time goes, and what depth costs
On the Mac (background priority), `share_plan` on all 202 val s1-s5 problems. **Profile:** ~99%
of the pass's time on large problems is the chain search (`_chain`, up to `CHAIN_DEPTH` = 3
mixes worked back from the target): ~180,000 search positions on val_s5-041, most of the
time spent building exact compositions. **Safe changes** (uncommitted at the time of writing):
the dilute-up steps back from a composition and `_unmix` are pure, so cached; last-level calls
that can only return nothing are skipped. **Plans identical on all 202.** Time: s1 3.3 → 1.5 s,
s2 2.4 → 2.0, s3 10.9 → 6.0, s4 298 → 272, s5 230 → 241 (noise): ~2× on s1-s3, nothing on s4-s5,
where compositions rarely repeat (cache misses). **Chain depth 2 instead of 3** (a design
change, not adopted):

| | time d3 → d2 | speed-up | mean cost d2 / d3 | dearer / cheaper with d2 |
|---|---|---|---|---|
| s1 | 1.7 → 0.3 s | 5.3× | 1.179 | 15 / 0 of 40 |
| s2 | 2.3 → 0.5 s | 5.0× | 1.043 | 5 / 0 |
| s3 | 6.5 → 0.9 s | 7.2× | 1.063 | 13 / 4 |
| s4 | 291 → 28 s | 10.3× | 1.101 | 20 / 9 |
| s5 | 253 → 14 s | 18.4× | 1.075 | 20 / 3 of 42 |

- **Reading.** Engineering without changing plans gives ~2× on small problems only. Depth is
  the lever: depth 2 is 10-18× faster on s4-s5 but 7-10% dearer (the code's note "3 adds
  little", measured on E2's small problems, does not hold at full size). The trade-off is
  AlphaGo's: a fast, weaker play-out against a slow, strong one.

### E-37 (2026-10-30) Fair-time test (D-42): the search's gain is lookahead, not time
`scripts/fair_time.py seconds=900 workers=28`, code `f43cdb0`, workstation,
`outputs/expert/round2/fair_time.{jsonl,log}` there. Set C (99), the best planner restarted with
random choices for 900 s per problem (never dearer than the planner).

| | random restarts below the planner at 1 / 10 / 60 / 300 / 900 s | mean cost / planner at 900 s | tries (median) |
|---|---|---|---|
| C3 (30) | 1 / 1 / 1 / 1 / 1 | 0.993 | 20,192 |
| C4 (32) | 2 / 2 / 5 / 12 / 14 | 0.979 | 2,164 |
| C5 (37) | 0 / 1 / 3 / 7 / 8 | 0.987 | 14,310 |

E-36's searches against the planner at 900 s (all of C): `net` 256 cheaper on **79**, equal 10,
dearer 10, mean **0.856**; `uniform` 256: 75 / 13 / 11, 0.845; `net` 1: 31 / 42 / 26, 0.982;
`zero` 256 (52 finished): 29 / 10 / 13, 0.902; `zero` 1 (51 finished): 9 / 8 / 34, 1.211.
- **Reading (D-42, fixed in advance): lookahead is real, not time** (0.856 ≤ 0.95, 79 ≥ 50).
  Given the same 900 s, the planner gains only 1-2% by random restarts (most on C4); the search
  stays ~14% cheaper. Of E-36's 16%, about 14 points survive equal time.
- One walk per move with planner finishes (`net` 1) is already as good as 900 s of restarts
  (0.982), in a median of 2-168 s.

### E-36 (2026-10-30) Search test on full-size stages 3-5 (D-41)
`search_check.py sets=C sims=1,256 uniform=256 workers=28`, code `19d57b5`, workstation, round 2's
V network (`outputs/expert/round2/copy_v`), log `outputs/expert/round2/search_c.log` there. Set C:
99 val s3-s5 problems where the best planner is not within 2% of the bound (C3 30, C4 32, C5 37).
"Below" = cheaper than the best planner; ratio = mean cost / best planner over finished plans;
cap 900 s. "zero 1" = the network alone (top move each step).

| | C3 below, ratio | C4 | C5 | **all C** | no plan | capped | median s (C3/C4/C5) |
|---|---|---|---|---|---|---|---|
| net 256 (prior + planner finish) | 25/30, 0.810 | 28/32, 0.867 | 32/37, 0.847 | **85/99, 0.842** | 0 | 51 | 162 / 901 / 900 |
| uniform 256 (flat prior + planner finish) | 23, 0.776 | 30, 0.868 | 30, 0.846 | **83/99, 0.832** | 0 | 70 | 900 / 901 / 900 |
| zero 256 (no planner) | 13, 0.865 | 5, 1.005 | 11, 0.839 | **29/99, 0.891** | **47** | 3 | 10 / 243 / 14 |
| zero 1 (network alone) | 6, 1.120 | 1, 1.327 | 2, 1.223 | 9/99 | 48 | 0 | 0 / 1 / 0 |
| net 1 | 12, 0.920 | 11, 0.991 | 9, 0.986 | 32/99 | 0 | 13 | 2 / 168 / 14 |

(E-22's stored greedy agent: below on 3 / 1 / 0, solved 22 / 7 / 11.)
- **Reading (D-41, fixed in advance): (1) yes, (2) yes, (3) no.** By the rule: the value head
  does not carry over to full-size stages 3-5, so round 3 must train on them before it can judge
  there.
- **(1) Lookahead with planner finishes beats the best planner on full-size stages 3-5: 85 of
  99, 16% cheaper on average** (C3 19%, C4 13%, C5 15%). This is the first result on the
  paper's claim (D-35) at full size. Caveat: no optimum or tight bound here, so "cheaper than
  our best planner" is the only reference; 51 of 99 hit the 900 s cap, so these costs are
  upper estimates of what this search finds.
- **(2) is a tie in substance.** The network's search is below on 85 against 83 for the flat
  prior, but at a slightly higher mean ratio (0.842 vs 0.832). It is ~5× faster on C3 (162 s vs
  900 s); on C4 and C5 both hit the cap (median 900 s). At full size the gains come from
  lookahead plus planner finishes; the network adds speed on the smaller problems only.
- **(3) The value head does not carry over.** Without the planner the search is below on 29 of
  99 (bar 33) and fails to finish 47 (C4 19 of 32, C5 20 of 37), mostly not from time (3
  capped): it walks into states it cannot complete. Where it finishes it is good (0.891 of the
  planner; C5 0.839). The network alone fails to finish 48 of 99. Likely cause, unchecked:
  round 2's practice problems had ~100 full-size draws per stage, 218 of 1100 capped.

### E-35 (2026-10-30) Expert iteration round 2 (D-40): the value head judges, and the loop climbs
Code at `0f3d808` (notes `70d4694`), workstation, `outputs/expert/round2/` there. **Search**
(`expert_iteration.py small=30 stages=500 upto=5 first=2000 seed=1 agent=round1/copy_search
samples=1 workers=28 seconds=600`): 1100 problems (600 small, 500 stage 1-5 draws); search
cheaper than the planner on **720** (small 334); mean search / planner cost 0.904; 218 capped
at 600 s; median 35 s (round 1: 395 s); 37,220 samples, 20,593 with visit counts. **Copy arms**
(`imitation_check.py arm=visits epochs=10 stages=5`, ~2.55 h each) from `copy_search`.

| | V (policy + value, `value_coef` 0.5) | P (policy only, control) | R1 `copy_search` (E-34) |
|---|---|---|---|
| held-out visit agreement | 71.9% | 74.1% | – |
| held-out value error (cost units, mean abs) | **269** | 642 (untrained head) | – |
| val greedy success s1 / s2 / s3 / s4 / s5 (%) | 95 / **45** / 87.5 / 45 / 50 | 92.5 / 60 / 80 / 47.5 / 50 | 95 / 47.5 / 85 / 45 / 47.6 |
| mean s3-s5 | **60.8** | 59.2 | 59.2 |

Re-test (`search_check.py sims=1,256 uniform=0`; "below" = cheaper than the best planner; greedy
= `zero` at 1 simulation, as in E-34; the table's "greedy agent (stored)" row is E-22's stored
result, not these networks):

| | A greedy: below, solved, × opt | A net 256 | A **zero 256** | B net 256 | B zero 256 |
|---|---|---|---|---|---|
| R1 (E-34) | 1, 21/23, 1.447 | 20, 10 at opt, 1.036, 8 s | 5, 1.246 (3 no plan) | 13, 0.632 (≤ MRCM 8), 48 s | 2 (7 no plan) |
| **V** | 3, **22/23**, **1.390** | 21, 10 at opt, 1.018, 6 s | **17**, 6 at opt, **1.077**, 4 s | 13, 0.583 (≤ MRCM 6), 151 s, 1 capped | 4, 0.843 (**9 no plan**) |
| P | 2, 22/23, 1.478 | 21, 11 at opt, 1.024, 9 s | 7, 1 at opt, 1.294 (2 no plan) | 13, 0.591 (≤ MRCM 7), 123 s | 0, 1.204 (7 no plan) |

- **Pass bar (D-40): (a) met, (b) met.** (a) V's no-planner search is below the best planner on
  **17 of 23** (bar 8; R1 5; P 7) at 1.077 × optimum. (b) V greedy solves 22 of 23 at 1.390 ×
  optimum (R1 21, 1.447) and its mean s3-s5 success is 60.8% (R1 59.2%); (b) is met narrowly.
  The script's own reading at 256 (fixed in advance, D-37): V "(3) yes: learning plus search
  finds them without the planner"; P "(3) no".
- **Reading.** (1) **The value head learned to judge on the small proved problems.** With the
  same policy data, training the value head turns the no-planner search from 7 to 17 of 23,
  near the planner-finish search (21), and the held-out value error falls from 642 to 269 cost
  units. This is the first result where what the network learned, not the planner, finds the
  planner's misses. (2) **It does not judge mixtures yet:** on set B the no-planner search
  fails to finish 9 of 13 (P 7, R1 7); where it finishes it is at 0.843 of the planner. (3)
  **The loop climbs, slightly:** the round 2 network alone is cheaper than round 1 (1.390 vs
  1.447 × optimum) and the search is faster (median 35 s vs 395 s on the practice problems).
  (4) **Stage 2 is still the weak spot** (V 45%, P 60%, R1 47.5%; E-22 85%): training the value
  head did not cure it and may cost policy agreement (V 71.9% vs P 74.1% held out). (5) The
  planner-finish search on B gets slower with V (151 s vs 48 s), not yet examined. n = 23 and
  13; one seed.
- **Next, by D-40's reading:** round 3 with the value head as the judge (the no-planner search
  writes the answers, the planner stays as the bar). Open before it runs: what the no-planner
  search does on problems it cannot finish (B: 9 of 13). **Decision pending (user).**

### E-34 (2026-10-29) Expert iteration round 1 (D-38)
`scripts/expert_iteration.py small=30 stages=400 workers=28 seconds=600` at commit `54f7ab6`,
workstation, 12,833 s (3.6 h), `outputs/expert/round1/demos.jsonl` there. 999 practice problems
(599 from the E2 cells at indices ≥ 1000, 400 fresh stage 1–2 draws; one small draw skipped).
Flat-prior search with planner finishes (256 simulations a move) is cheaper than the sharing
pass on **544 of 999** (300 of 599 small, 244 of 400 stage 1–2); mean search / planner cost
0.902; 422 hit the 600 s cap (median 395 s), so the search answers are a lower estimate of what
search can find.

**Copy arms** (`imitation_check.py stages=5 demos=… init=E-22 epochs=20`, ~95 min each). Greedy
on the val sets at epoch 20 (success %, gap to old best known, cheaper than best known):

| | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| E-22 (before; s3–s5 zero-shot, E-26) | 100 | 85 | 80 | 27.5 | 38 |
| A, search-taught | 95 (−13.1%, 18) | **47.5** (+7.0%, 6) | **85** (−25.4%, 27) | **45** (−28.9%, 17) | 47.6 (−13.7%, 12) |
| B, planner-taught | 95 (−4.9%, 15) | 80 (−3.0%, 7) | 80 (−17.1%, 23) | 37.5 (−31.9%, 14) | 50 (−0.3%, 8) |

**Re-test** (`search_check.py sims=256 uniform=0`; "below" = cheaper than the best planner):

| | A net (prior + planner finish) | A zero (no planner) | B net | B zero |
|---|---|---|---|---|
| E-22 (E-33) | 16 / 23, 1.095 × opt, 5 s | 3, 1.491 | 10 / 13, 0.791 | 5, 0.878 (2 no plan) |
| flat prior (E-33) | 20, 1.035, 273 s | – | 11, 0.674, 253 s | – |
| A, search-taught | **20**, 10 at opt, **1.036**, **8 s** | **5**, 1.246 (3 no plan) | **13**, **0.632** (≤ MRCM on 8), 48 s | 2 (7 no plan) |
| B, planner-taught | 18, 8 at opt, 1.047, 4 s | 3, 1.415 | 10, 0.923, 6 s | 1 |

- **Pass bar (D-38): not met.** `zero` below on 5 of 23 (bar 8; E-22 3); val_s2 47.5% (bar
  80%). The greedy agents (measured as `zero` at 1 simulation, which plays the top move;
  `outputs/expert/round1/greedy_*.log`) are not below the planner either:

  | greedy, alone | A below planner | A solved | A × optimum | B below planner | B failed |
  |---|---|---|---|---|---|
  | E-22 | 1 | 15 / 23 | 1.752 | 3 | 2 / 13 |
  | A, search-taught | 1 | **21 / 23** | **1.447** | 0 | **8 / 13** |
  | B, planner-taught | 0 | 22 / 23 | 1.633 | 1 | 3 / 13 |

  (E-22's fresh run matches its stored result: 1 below, 15 solved.) **Verdict: round 1 fails
  every "alone" criterion of D-38.** Copying the search's plans made the network solve more
  of set A and cheaper (1.75 → 1.45 × optimum), but still dearer than the planner (1.13 ×), and
  worse on mixtures (8 of 13 MRCM problems unsolved).
- **Reading.** (1) **The search-taught network guides search as well as a flat prior, about
  30× faster** (A: 20 below, 1.036 × optimum, 8 s vs 273 s), and on the MRCM mixtures better
  than any search so far (0.632 of the planner; MRCM's cost or lower on 8 of 13). The planner-
  taught control gets 18 and 0.923: the better teacher, not the new problems, makes that
  difference. (2) **Without the planner it is still weak** (5 of 23; on B it fails to finish
  7 of 13). The copy step trains the move choice only, not the value head, so the no-planner
  search's judgment did not improve. (3) **Stages 3–5 improved in both arms**, more with the
  search teacher on s3 and s4 (85% and 45% against 80% and 37.5%) and at lower cost. (4)
  **Stage 2 collapsed in the search arm** (47.5%): the search's mixture plans (a searched
  opening, then the planner's finish) may be harder to imitate than the planner's consistent
  ones; not yet examined.

### E-33 (2026-10-28) Search test: lookahead finds the planner's misses; the network does not help (plan 4.2, D-37)
`scripts/search_check.py` at commit `4582af4`, workstation, 30 workers, E-22 agent
(`outputs/warm/mixed_s0/checkpoints/agent.pt`, planner hints), log `outputs/search.log`,
records `notes/search/records.jsonl` on the workstation. Set A: 23 proved E2 problems where the
best planner is > 2% above the optimum. Set B: 13 `val_s2_v2` problems where MRCM is cheaper
than the best planner. "Below" = cheaper than the best planner.

| set | search | sims | below planner | at optimum | ratio to optimum (A) / planner (B) | no plan | capped | median s |
|---|---|---|---|---|---|---|---|---|
| A | greedy agent | – | 1 / 23 | 0 | – (solved 15) | 8 | – | <1 |
| A | net (prior + planner finish) | 64 | 14 | 7 | 1.125 | 0 | 0 | 4 |
| A | net | 256 | 16 | 8 | 1.095 | 0 | 0 | 5 |
| A | uniform (flat + planner finish) | 256 | **20** | **13** | **1.035** | 0 | 2 | 273 |
| A | zero (network only, no planner) | 64 | 3 | 1 | 1.535 | 4 | 0 | 1 |
| A | zero | 256 | 3 | 1 | 1.491 | 2 | 0 | 1 |
| B | greedy agent | – | 3 / 13 | – | – (solved 11) | 2 | – | <1 |
| B | net | 256 | 10 | – | 0.791 (≤ MRCM on 2) | 0 | 0 | 79 |
| B | uniform | 256 | **11** | – | **0.674 (≤ MRCM on 7)** | 0 | 5 | 253 |
| B | zero | 256 | 5 | – | 0.878 (≤ MRCM on 1) | 2 | 0 | 3 |

- **Verdict by the rule fixed in advance (D-37):** (1) yes, (2) no, (3) no: the gains come
  from planner finishes after a few searched moves, not from what the network learned.
- **Reading.** (1) **Lookahead fixes most of the planner's misses.** Even with a flat prior,
  search with planner finishes is below the best planner on 20 of 23 proved misses and at
  the optimum on 13 (mean 1.035 × optimum); on the MRCM problems it is at 0.674 of the planner
  and reaches MRCM's cost on 7 of 13. The planner's weakness is myopia, not its building
  blocks. (2) **The network's prior makes search worse, not better** (16 vs 20 below, 1.095 vs
  1.035): trained to copy the planner, it steers the search back toward the planner's moves.
  (3) **Without the planner the network cannot find them:** 3 of 23 below, 1.49 × optimum, no
  plan on 2; its value head is too rough to guide search. On mixtures (B) it is below the
  planner on 5 of 13 (0.878), a weak signal. (4) **Caveat, unequal time:** at the same number
  of simulations the flat-prior search took ~50× longer (median 273 s vs 5 s on A; 2 and 5
  capped at 900 s), because the network concentrates visits; an equal-time comparison was not
  run. n = 23 and 13.

### E-32 (2026-10-27) Copy test: planner hints vs problem-only hints (Q-105, plan 5.3)
`scripts/imitation_check.py problems=1000 epochs=20 eval_every=5 seed=0|1 hints=planner|problem`
at commit `00391f1` (SPEC 0.28), workstation, 4 runs in parallel (~58 min each), outputs
`outputs/imitation/hints_<source>_s<seed>/`. Teacher = sharing pass. Epoch 20, unseen val sets:

| hints, seed | s1 mix agree | s1 greedy success | s1 cheaper than best known | s2 mix agree | s2 greedy success | s2 gap |
|---|---|---|---|---|---|---|
| planner, 0 | 74% | 87.5% | 11 | 91% | 67.5% | −4.0% |
| planner, 1 | 70% | 85.0% | 11 | 87% | 45.0% | +4.7% |
| problem, 0 | 66% | **100%** | 14 | **39%** | **32.5%** | 0.0% |
| problem, 1 | 62.5% | **100%** | 14 | **37%** | **32.5%** | −5.0% |

- **Reading.** (1) **Dilutions do not need the planner.** With problem-only hints the network
  copies the teacher's mixes a little less often (62–66% vs 70–74%) but solves every s1 val
  problem (100% vs 85–87.5%), cheaper than best known on 14 vs 11. (2) **Mixtures do.**
  Mix agreement falls from 87–91% to 37–39% and greedy success from 45–67.5% to 32.5% (both
  seeds). 32.5% is well above the no-hint copy test (~0%, E-15), so the arithmetic facts carry
  some of it. (3) Planner-hint s2 success varies 45–67.5% between seeds; copy-test success
  numbers are noisy at 40 problems. (4) The expectation written before the run (s1 holds, s2
  drops) held.

### E-30 (2026-10-27) Hint coverage along the teacher's plans and the agent's episodes (plan 3.2)
`scripts/hint_coverage.py` at commit `d643f05` (SPEC 0.27), workstation, 30 workers, all six
val sets (242 problems), E-22 final weights, greedy, `planner=1`, ~40 min (the failed s4
episodes, one planner call per step, were the tail). Log `outputs/hint_coverage.log`, records
`notes/hint_coverage/records.jsonl` on the workstation.
- **Teacher states: the hint map covers the teacher's route.** Teacher mixes with a hint: s1
  100%, s2 100%, s3 90%, s4 94%, s5 95%, held-out 95% (recipe hint 74–100%). On mixtures the
  hint is selective (5–6% of mix candidates hinted per step, against 40–50% on dilutions) but
  coarse: 17–36% of the teacher's recipe-hinted mixes read "4 or more".
- **Agent episodes** (s3–s5 and held-out are zero-shot; s1–s2 trained):

  | | n | own mixes hinted % | p own move | planner's move hinted % first / last | p planner's move | agent = planner % |
  |---|---|---|---|---|---|---|
  | s2 solved / failed | 34 / 6 | 97 / **22** | 0.92 / 0.46 | 100/85 / 100/100 | 0.32 / **0.00** | 48 / 4 |
  | s3 solved / failed | 32 / 8 | 70 / **17** | 0.84 / 0.39 | 85/95 / 70/67 | 0.07 / 0.00 | 43 / 2 |
  | s4 solved / failed | 11 / 29 | 94 / **33** | 0.63 / 0.27 | 78/69 / 94/90 | 0.00 / 0.00 | 10 / 3 |
  | s5 solved / failed | 16 / 26 | 95 / **50** | 0.86 / 0.45 | 92/74 / 94/93 | 0.00 / 0.00 | 32 / 10 |
  | held-out solved / failed | 20 / 20 | 85 / 97 | 0.88 / 0.97 | 93/86 / 91/91 | 0.00 / 0.00 | 17 / 30 |

  s1: 40/40 solved, own mixes hinted 98%, p planner's move 0.99, agent = planner 69%.
- **Verdict by the rule fixed in advance (D-34):** "will not commit" on s2, s4, s5 and
  held-out; neither rule on s3. **Not blind:** in failed episodes the planner's next move
  is hinted 67–100% of the time, to the last quarter.
- **Reading.** (1) The agent is not lost off the hint map; the map is there and covers the
  progress move. (2) What separates failures from successes is the agent's **own** choice:
  in solved episodes 70–98% of its mixes are hinted, in failed ones 17–50%, with low
  confidence (p 0.27–0.46). It leaves the hinted moves and wanders. (3) The rule's other half,
  p of the planner's move < 0.3, is weak evidence on s3–s5: that probability is 0.00 in
  **solved** episodes too, because the agent follows its own route, not the planner's next
  move from its state. (4) The held-out failures differ: the agent picks hinted mixes
  confidently (97%, p 0.97) and still fails, so there the hint misses what matters
  (sharing and target order across many targets, which the per-target map ignores).
  (5) For plan 3.3: the map's coverage is not the gap, except the cross-target information on
  many-target problems and the coarse "4 or more" on mixtures. The main gap is that the
  agent, trained only on s1–s2, does not stay on the hinted moves in long episodes.

---

## 5. Failures, bugs and lessons

Each one changed behaviour or numbers. The recurring theme: **RL fails silently; only an
independent reference (oracle, optimum, bound, validator) catches it.**

- **F-1 (2026-09-06) Agent "beat the oracle" (−2.09 vs optimal −4).** A dead-end state ended the
  episode cheaply, so the agent learned to fill storage and "commit suicide" to stop the clock.
  Fix: price dead ends in the referee. Lesson: an impossible score is the loudest alarm. **Same
  family as F-11.**
- **F-2 (2026-10-13) Q initialised at 0 is optimistic** when all true values are negative, so the
  greedy policy chases unvisited actions. Fix: an informed prior.
- **F-3 (2026-10-13) State aliasing over the step count:** keys without `step` merged states with
  different remaining budgets; `quarter-m4` failed until `include_step`.
- **F-4 (2026-10-13) α = 1/N averages drifting bootstrap targets:** Q(1:1) converged to −16.02
  where the truth is −15.0 after 1,248 visits. Constant α fixed 3 instances at once.
- **F-5 (2026-10-15) Benchmark leakage, twice.** The curriculum never passed `exclude` (about 1 in
  4 stage-1 draws would have been validation problems); and `instance_hash` included
  `max_denominator`, so tiny-set problems were not recognised in stage 1. Fix: wired exclusion,
  chip-agnostic `problem_hash`, a test that fails if unwired.
- **F-6 (2026-10-20) PyTorch's `TransformerEncoderLayer` gave different outputs in eval and train
  mode once per-head additive biases were added** (0.09 apart, larger than the spread between
  candidates), so PPO's log-probabilities would be inconsistent. Fix: a hand-written attention
  layer.
- **F-7 (2026-10-20) Hidden capability ceilings set by our own code:** droplet volume ≤ M/2 had no
  physical reason; it was where the constructions stopped. A full audit followed (user: "I don't
  want to get stuck on a capability that is easily improvable").
- **F-8 (2026-10-22) Logged `sps` left out the PPO update,** overstating speed by ~2×. Lesson:
  time every phase.
- **F-9 (2026-10-22) Padding dominated memory and speed** (16,384-row observations copied ×32 per
  step; minibatches padded to the widest). See E-12.
- **F-10 (2026-10-22) Small infrastructure bugs found on real hardware:** `device: auto` gave
  `cuda` with no index for the memory cap; resuming on GPU loaded RNG state onto the GPU;
  `evaluate_cli` crashed with the `tree` producer (since 0.12).
- **F-11 (2026-10-23) The give-up pathology (main pilot-1 failure).** The failure penalty was the
  construction's cost from scratch, so a cheap deliberate failure cost only ×1.33 (s1, min 1.10),
  ×1.09 (s2, min 1.03), ×1.16 (s3, min 1.05) of the best known plan. Any finished plan more than
  9% (s2), 16% (s3) or 33% (s1) worse than best known earned less than giving up. The agent
  finished only problems where it could beat the construction: low success, negative gaps, 0%
  mixtures. SPEC 5.8's "an unfinished plan is never cheaper than a finished one" held only
  against finishing *with the construction*. Fix D-26. **Paper-worthy general lesson:** a
  construction-based cost-to-go penalty must exceed the cost of any plausible finished plan, not
  just the construction's.
- **F-12 (2026-10-23) Step limits ignored the fluid count:** 13 of 40 `val_s2` problems allowed
  exactly the witness plan (zero slack; median 1.33×). Fix D-27.
- **F-13 (2026-10-23) Forced-promotion cap 0.3 × 5 stages > 1:** stage 5 would never train. Fix
  D-28.
- **F-14 (2026-10-22/23) The lower bound was inadmissible on tolerant targets** (51% ± 2% at
  volume 2: bound 66.26 vs optimum 66), so exact search's "proved optima" on tolerant targets
  could also be wrong. Fix in 0.21 (E-8).
- **F-15 (2026-10-15/16) Overclaims caught:** exact search's docstring promised branch-and-bound
  the code did not do; 11/16 was "proved" only at a matched accuracy, not on the real instance.
- **F-16 (2026-10-26) Teacher moves matched by droplet uid fail when identical droplets
  exist.** The env offers one candidate per class of identical droplets (canonical keys,
  `legal_actions`), but `imitation.teacher_index` matches the teacher's action exactly (a Mix
  also up to operand order). When the teacher discards or uses a droplet that is the
  non-representative twin, no candidate matches: `val_s4-033` (Discard of uid 56) crashed the
  zero-shot probe, and the same pattern crashed the D3 janitor. It did not occur on the stage
  1–2 demonstrations (E-15–E-21), but it will on stages 3–5. Fix needed before any copy test
  there: match by canonical key and keep a uid map between the teacher's plan and the env.
  The probes now cost the teacher's plan with `rules.replay` instead of through the env.
  **Fixed 2026-10-27** (SPEC 0.27): `imitation.UidMap` matches the move by canonical key and
  lets the teacher's later actions follow the twin the env used; tests cover a discard and a
  partial take of the unlisted twin, `val_s4-033` and six `val_s3_v2` problems (all three
  failed on the old code).
- **F-17 (2026-11-06/07) MRCM's tree lost a shared droplet under tight storage.** D-64's coe9
  run (`strong` finisher, code `501296b`) crashed after 69 of 99 problems (C3 30, C4 30, C5 9):
  `KeyError: no droplet with uid 4 on chip` in `share._build_tree`. A droplet on chip used
  twice in one MRCM tree went back to the pool after its first use; with limited storage
  (s5) the next sibling's build discarded it, and the second use failed. It needs a part-built
  chip, so the plain recipe from the empty chip (E-57, E-58) did not meet it. **Fixed
  2026-11-07:** a shared droplet stays reserved until its last use in the tree; a test builds
  that tree (KeyError on the old code; with too little room it is now a storage violation,
  which the pass skips). No plan that built before changes (the droplet was only ever
  discarded when a later use was still to come). The run is redone in full. Also found: one
  strong finish can take minutes on s5, past the 900 s cap, so D-64's reading counts only
  the plans the search found by 900 s (its trace).
- **F-18 (2026-11-09) B1's report showed the search alone, not our method (Q-140).** E-64's
  tables read our method's cost from the search's trace only, while `method-v1` (D-67 rule 1)
  is the cheaper of the best planner and the search. So on the problems where the search ended
  dearer than the planner (27 of 100 held-out, 17 of 100 s4 under fluid at 900 s) the tables
  showed a dearer number than the method delivers. **Fixed 2026-11-09** in `bench.py`'s
  `ours_at`: the cheaper of the best planner (counted once the planners' time has passed) and
  the search's plans, the search's trace timed after the planners; tests in
  `tests/analysis/test_bench.py`. No rerun: both costs are in the stored records. E-64's
  "dearer than our own planner" rows no longer hold and its tables are to be re-summarised from
  `outputs/bench/b1.jsonl` on coe9 (and B2's from its records). Effect on the 60 s column: a
  problem whose planners take longer than 60 s has no planner plan by then.
- **F-19 (2026-11-16) The steps goal counts published methods' n-input mixes as chains of
  2-input mixes (fairness audit of the final runs, user request).** `paper_graph.emit` turns
  every n-input node into a chain of 2-input mixes, and `bench.stats` reports the chain length
  (`totals.mix_ops`), so under `costs/steps_first.yaml` a method whose nodes take 3 or more
  inputs is charged more mixes than its paper counts (SPEC 10.4 item 6 planned a contracted
  count; it was never wired into `bench.py`). Measured on 25 problems each of
  `litbench_paper_v1`, `test_s1_v1`, `test_s3_v1`, `test_s5_v1` (scratch script, Mac): our count /
  the paper's nm = DFM 1.28, DFMM 1.30, robust 1.25, Fukui 1.24, FacDA 1.21, TVODA 1.18, Generic
  1.17, MRCM / e-MRCM 1.06; DDMT, MTMD, SIMOP, WSPM, Dong 1.00. **Fluid and waste are
  unaffected** (engine waste and units drawn equal the paper's nw and drawn on every method).
  Affected verdicts: the steps-goal headline for DFM and Generic (own goal steps; DDMT's is
  2-input and stands) and every off-goal steps row. A tiny local run (12 s1 problems, 16 sims)
  turns DFM steps from "beats" to "level". **Re-read pending** on coe9 from the final records
  (B1, B2a) with each paper's nm (`steps_recheck.py`, scratch; MTWM skipped, an ILP per problem).
- **F-20 (2026-11-18) A second take from a stored droplet cut short a part's spacing
  exemption (SPEC 0.52).** Found when the 0.51 turning pilot hung on val_s5-040
  (share_mrcm_look3, 30 x 30 u5): the validator rejected the run ("bodies 405 and 410 too close
  at tick 512"), and the pool hung because `RunError` could not be unpickled in the parent
  (fixed: `__reduce__`, test). Cause, not turning (both bodies 1 x 1): at tick 508 a 2 x 2
  droplet gives part 405 and a 1 x 2 remainder (pair exempt to 516); at 509 the remainder gives
  another part and becomes a 1 x 1 body 410 whose window restarted at 509 with the smaller
  footprint (to 512). 405, routed under the longer window, was still diagonal to it at 512.
  Fix: a remainder left in place keeps its parent's exemptions (`exempt_until(..., bodies)` in
  the router and validator), as SPEC 14.10 already describes the remainder (the parent shrunk).
  The saved run validates; new test `test_remainder_keeps_its_parents_exemption`. Earlier grid
  runs could hit the same rejection only on plans with two takes in a row from one droplet
  while the first part lingers; such a run raised an error, so no logged number is wrong. The
  router now also sees the longer windows, so a few routes near such remainders may differ from
  E-94 / E-98 (slightly more freedom, never less).
- **F-21 (2026-12-20) Four runner bugs in the D-113 fixes, found in review of `9b2e2f6`.**
  The teammate's eight synthetic checks (PR #5 review) reproduced four; none touches a
  recorded result (no RE5 run, and RE6's planner part E-131 was run before D-113). (1) RE5:
  `methods=all` ran only our search while the identity said "all", so a restart could accept a
  search-only record as complete. Now methods are resolved once (left out = `all` = every
  published method, a typo stops the run before any write), and a record missing an expected
  producer counts as incomplete (a baseline that did not apply is present). (2) RE6 called a
  target impossible when its droplet exceeded M even if a pure stock is within its tolerance
  (99% sample, tolerance 1%, M = 2: pure sample is a valid output with no mix). Now the output
  rule's own exact test is applied to each pure stock first. (3) RE6 turned any `ValueError`
  from the search (bad settings such as `sims=0`, an invalid graph) into `no_start`. Now
  settings are built outside, `no_start` is decided by checking the search's one refusal
  condition before it runs, and every other error surfaces; no change to the search (PR #2).
  (4) Two recoveries in one second overwrote the first backup; backups are now created
  exclusively with a counter. Lesson: a status or default that hides a failure needs a test
  that injects that failure. SPEC 0.67; `tests/analysis/test_stage_ab.py` (23).
- **F-22 (2026-12-20) Three runner gaps in the F-21 fixes, found in review of `0d99f22`.**
  The teammate's follow-up probes (PR #5) found three; none touches a recorded result (no
  run since D-113). (1) RE6: deciding `no_start` before the search (F-21 item 3) ran the
  planner on the root once more, outside the search's timer: every M paid an extra planner
  call that the recorded search time did not show. Now the search runs directly and `no_start` is taken
  from its own refusal, recognised by the function that raised it
  (`_Run._plan_length_cap`), not by message text; one root planner call, counted by test.
  A dedicated exception in `meda.solvers.search` would be plainer; left to the teammate since
  it changes PR #2. (2) Records were checked only for their producers: an RE6 row with a
  missing or misspelled status, or `impossible` without a reason, counted as done, and a
  producer with a cost but no DAG counted as complete. Now `check_record` checks status,
  reason, method status against cost, and a DAG per plan, on write (refused) and on restart
  (malformed stops the run, file untouched; incomplete runs again). (3) RE5 methods were
  resolved in each worker and `scripts/` was pushed onto `sys.path` on every call. Now `main`
  resolves them once and passes the list; the path is added at most once. The probes' three
  failures on `0d99f22` pass; the seven new tests all fail on `0d99f22`. SPEC 0.68;
  `tests/analysis/test_stage_ab.py` (33).

- **F-23 (2026-12-21) RE6 record contradictions and RE5 method resolution.**
  Supersedes F-22's claim of one RE5 resolution. Five synthetic review checks failed at
  `ff81b6b`. Write and restart each accepted both a null search result and an impossible
  mixer size with successful results. One RE5 problem called the resolver four times.
  SPEC 0.69 and `scripts/stage_ab.py` now reject these contradictions on write, restart
  and summary of records with run identities. RE5 shares one ordered selection per invocation.
  The solver raises `SearchNoStartError` (88ff179) so the runner can distinguish refusal
  from other errors without inspecting a traceback. The five checks pass. Regression
  coverage lives in `tests/analysis/test_stage_ab.py` and `tests/solvers/test_search.py`.
  These checks use synthetic inputs and establish no change to benchmark results.

- **Ops lessons (not for the paper):** Python stdout buffering hid a 10 h background check;
  pytest thrashed at 1,144% CPU without `OMP_NUM_THREADS=1`; parallel checks on the Mac
  overheated it (heavy jobs now run only on the workstation).

---

## 6. Literature notes

- **L-1 (2026-10-16) Training-regime review** (`notes/training_regime_research.md`, ~30 sources).
  Sequential fine-tuning forgets (Lisicki 2020 on neural CO size curricula; CLEAR; Wołczyk
  2024); rehearsal ~50/50 fixes most of it (CLEAR); prioritized level replay beats uniform on
  held-out Procgen levels; training on mixed sizes holds the trained range but does not
  extrapolate (Joshi 2022); Procgen agents overfit at a few hundred levels. No RL work on biochip
  sample preparation was found; RL on these chips is about droplet routing.
- **L-2 (2026-10-19) Size generalisation:** sum aggregation and BatchNorm broke on larger TSP
  graphs; mean/max and LayerNorm held up (from the review; **verify the source** before citing).
- **L-3 (2026-10-22) Paper checks on local PDFs:** TVODA is in the FacDA paper (Kundu et al.,
  "Mixing Models as Integer Factorization", IEEE TCAD 41(3), 2022) and takes a total volume for
  one dilution target. e-MRCM is a greedy heuristic, not RL (per MTWM: Kundu & Roy, ACM TODAES
  28(6), 2023, §7); the 2026 Das review never calls it RL. WSPM incremental (Li et al., IEEE
  TBioCAS 11(6), 2017) and Fukui & Yamashita (ISOCC 2024) are multi-target with one droplet each.
  DDMT (Poddar et al., ACM TODAES 27(1), 2021) has demand and storage but only on 1:1 DMFBs.
  FloSPA-D needs ~216,000 s at accuracy level 6 (from BASELINES.md).
- **L-4 Still to read:** robust-aliquot ILP (TODAES 26(1), 2020) — main risk; Dong 2024 (JETTA
  40(1)); e-MRCM itself (Liang et al., IEEE TCAD 39(10), 2020). A paused side session
  (`paper-checks` branch) waits for these PDFs.
- **L-5 Methods to cite for D-30:** AlphaGo (supervised from expert games, then RL), AlphaGo Zero
  (search instead of demonstrations), AlphaTensor (synthetic demonstrations + search; our
  failure-penalty idea), DD-PPO (Wijmans et al. 2020) for the collector, PPG (Cobbe et al. 2021)
  and PopArt if value interference matters.
- **L-6 (2026-10-31) Objectives of every published method; e-MRCM reimplemented** (benchmarking
  side session; uncommitted at writing). Read from the PDFs in `~/Downloads/sample prepration/`
  (e-MRCM, NFSP, MTMD, DDMT and robust aliquot newly added; closes most of L-4):
  `notes/lit_bench/objectives.md`. Three objective families: steps (DFM, Generic, MTMD, DDMT),
  priced fluid (FacDA, WSPM, MRCM, **e-MRCM**, **NFSP**), waste (STWM, MTWM, robust aliquot).
  e-MRCM prices reactants geometrically 1 to 64 like our 64/8/1, so it is the closest
  competitor; NFSP is optimal within 1:1 mixing; DDMT trades sample for fewer steps.
  **e-MRCM reimplemented** (`src/meda/solvers/baselines/emrcm.py`, tests
  `tests/solvers/test_emrcm.py`): targets in order of largest denominator, each an MRCM search
  in which a droplet an earlier tree left over is a free child. It reproduces Fig. 11(c)
  exactly: 4 mixes, R1 4 / R2 2 / R3 6, waste 4, cost 28 (separate MRCM trees: 46 in the paper;
  our MRCM finds 19 + 25 = 44, as for Fig. 3(b)). The paper prints the second target as
  <3, 6, 44>, which its own tree does not make; the tree makes <75, 6, 44>/125. **Coverage on our
  val sets** (exact targets, demand 1): s2 17 of 40, s3 0 of 40 (all demand > 1), s4 5 of 40,
  s5 8 of 42; the rest is a denominator with a prime above M (tolerant targets; 18 / 0 / 12 /
  12), demand > 1 (0 / 40 / 20 / 18), the search budget (3 / 0 / 0 / 2), no exact tree (2 / 0 /
  3 / 0) or, on s5, a plan over the storage limit (2). **Not yet reproduced: Table III** (N 2-5,
  2-5 targets, P = 1/512, 50 random sets each): our MRCM search exceeds its budget on 4-5
  reactants at 1/512 (6 of 6 draws), where the paper uses a narrower search (its Eq. 11).
  Table III's e-MRCM gain over MRCM is small: reactant cost -0.0% to -8.1% (N 2, 5 targets).
- **L-7 (2026-10-31) e-MRCM's Table III does not reproduce under our reading** (benchmarking
  session; `scripts/emrcm_table3.py`, uncommitted at writing). Eq. 11 ("the first term of Eq. 10
  set to 1") read as: a mix of T units for a node of denominator D needs T | D, and the
  intermediate children's denominators divide D / T together (`mrcm._Search(narrow=True)`,
  off by default). Every tree the paper draws meets it (Fig. 3(a), Fig. 11(c), tests), and it is
  fast at 1/512 (N 2: 0.03 s, N 3: 0.14 s median per target). But on random targets it leaves
  many with no tree: N 3 5 of 30, **N 4 18 of 30**, and on N 5 it still exceeds the search
  budget; the paper reports every set. So it is not the paper's search. Table III protocol on
  N 2-3 (20 sets each, seed 7; our draws, weights 1-64 geometric, 4X targets, 8-unit mixes):
  mix counts close to the paper (N 2: MRCM 10.3 / 16.5 / 19.5 / 24.4 vs 10.8 / 16.8 / 22.1 /
  27.3 for 2-5 targets), but reactant cost 1.5-2.4x the paper's and **our e-MRCM saves far more
  over MRCM at N 2** (-12% to -21% vs the paper's -2% to -8%); at N 3 the gains agree (-2.5% to
  -4.6% vs -0.8% to -3.4%), with 5-11 of 20 sets failing. The paper does not give its target
  draw, weights per N or cost units, so absolute numbers cannot be pinned down. Consequence:
  every e-MRCM number we publish is "e-MRCM, our reading", checked on the worked example only.
  *Decision (user, 2026-10-31):* accepted; e-MRCM is reported as "our reading" and the
  benchmarking moves on to NFSP (closes Q-117).
- **L-8 (2026-10-31) NFSP reimplemented; slow on HiGHS** (benchmarking session; uncommitted at
  writing; `src/meda/solvers/baselines/nfsp.py`, tests `tests/solvers/test_nfsp.py`). Dinh,
  Yamashita and Ho (ASP-DAC 2014): min-cost flow with equal-flow pairs over d levels of 1:1
  dilutions, optimal within 1:1 mixing at precision 2^-d, any number of targets and droplets.
  New dependency scipy (HiGHS, `optimize.milp`; user, 2026-10-31; SPEC 3) instead of the paper's
  CPLEX. Reproduces Fig. 2 exactly (3/8 x 4, 5/8 x 6, cost_s 2, cost_b 1: sample 6, buffer 5,
  F 17), plan replays and validates. Our MEDA reading: n parallel dilutions of a pair are one n:n
  mix (2n <= M); a target droplet of v units comes from one mix (extra ILP variables); tolerant
  targets move to the nearest c/2^d with the smallest d; ties to fewest mixes then least waste.
  **Speed:** HiGHS needs 3-20 s for one single-droplet target at d = 7 and did not finish d = 10
  in 10 min, so the paper's Table I (d = 10, all 1023 targets) cannot be checked on the Mac; a
  level-free model is fast but wrong (cycles make 1/128 from one sample and one buffer).
  **Probe on val_s3_v2 dilutions** (20; 60 s per solve, Mac): 11 solved (0.1-45 s), 4 exact
  targets off the 2^d grid, 2 droplets of 3 units at M 3 (a 1:1 mix is even), 3 over the time
  limit (two at d = 9). Against our planner (`share`) on the 11: mean ratio 0.951, cheaper on 3
  (0.54, 0.79, 0.80), within 3% on 7, dearer on 1 (1.23).
  *Decision (user, 2026-10-31; closes Q-118):* 600 s per ILP solve, run on the workstation, so
  NFSP is judged on its plans, not its solve time; a solve over 600 s is reported as "not
  solved in 600 s". Runner `scripts/lit_bench_full.py`: NFSP and e-MRCM on all of val_s3-s5_v2
  (122) against the best planner, set C marked, E-36's search optional; tried on 9 problems at
  60 s on the Mac (runs end to end). Numbers when the workstation run is back.
- **L-9 (2026-11-08) Coverage audit: 7 of about 25 methods in the folder are benchmarked**
  (user: "we cover and test against all of them"; `notes/lit_bench/coverage_audit.md`). 25 PDFs,
  21 distinct papers (4 duplicates). Built: DFM, FacDA, Generic, DFMM, MRCM, e-MRCM, NFSP. Not
  built, MEDA: **MTWM** (many-target mixture, waste; the paper compares against e-MRCM), **STWM**
  (single-target mixture, waste; DFMM's paper's own optimiser), **robust split-less**
  (Poddar 2020: many dilution targets with copies, zero waste, ILP; the only MEDA method with
  demand), TVODA, WSPM, Dong SDSA, Fukui 2024 (a two-page sketch); RASS is out (impure stocks).
  Not built, 1:1: **MTMD, DDMT** (demand, storage; B4), the 2014 de Bruijn method, SIMOP. Cited
  but not on disk: REMIA, DMRW, IDMA, GORMA, WARA, CoDOS and the other 1:1 baselines. Out of
  scope: flow-based, placement, hardware, the survey. Found on the way: real assay ratio sets
  for B5 (robust paper Table 7; MTWM Tables 1-2). Suggested order: MTWM, STWM, robust
  split-less; then MTMD, DDMT; then the narrow ones (Q-141).
- **L-10 (2026-11-08) STWM and MTWM built (Kundu & Roy, TODAES 2023; Q-141).**
  `src/meda/solvers/baselines/mtwm.py`, registered in `lit_bench_full.METHODS` as `mtwm` (STWM is
  the same model on one target), own goal waste. The paper's SMT clauses (1)-(14) over DFMM
  skeletons, written as an exact ILP (w one-hot, products linear) on HiGHS; the clauses state no
  objective, so we minimise nw, then nr, then nm. HiGHS cannot prove the optimum on M 7 cases
  in minutes (weak linearisation), so the solve stops at 2,000 branch-and-bound nodes and keeps
  the best graph (deterministic: two runs equal; the paper too caps edges on large cases and
  takes sub-optimal graphs). Paper checks (ours vs printed nw/nr/nm):
  Fig. 15 (M 5) 4/15/7 vs 8/20/8, and the paper's own graph fits our model (it is really
  nw 9: node 0:3:2 makes 5, passes 2, drawn with 2 waste dots). Table 2 (M 7):
  5/26/7 vs 28/49/11; 7/28/7 vs 31/52/11; 5/26/7 vs 28/49/12; 12:12:1 x3 2/17/4 vs 8/23/6;
  97:97:6 x3 3/18/9 vs 5/20/12; 49:49:2 x3 **5**/20/6 vs **4**/22/6 (more waste, less reagent;
  not proven optimal). STWM Table 1 (M 5): ChIP 9/13/5 vs 14/18/7; Plasmid 10/14/6 vs 12/16/7;
  Splinkerette 7/11/5 vs 11/15/6; Silver 11/15/6 equal; Colorimetric (M 4) 6/10/3 equal.
  Solve times 0.5-47 s on the Mac. Tests: `tests/solvers/test_mtwm.py`.
- **L-11 (2026-11-08) Robust split-less built (Poddar et al., TODAES 2020; Q-141).**
  `src/meda/solvers/baselines/robust.py`, registered as `robust`, own goal waste. Each target
  droplet is one split-less mix of aliquots of ECFs 2^j/2^n; the paper's ILP (least aliquots k)
  has a closed form (k powers of two up to 2^n sum to T = C k 2^n iff q + popcount(r) <= k <= T),
  so no solver. Paper check: Example 5 (71/128) gives {2, 8, 32, 128}/128 in 1, 1, 1, 3, k 6,
  as printed. ECFs from split-less 1:1 chains shared by all targets (the paper's reservoirs).
  Our reading: one aliquot = one unit, every mix <= M (the paper has no M), demand split over
  ceil(d v / M) mixes, an odd chain need leaves one unit (waste for us; the paper stores it).
  Non-dyadic exact targets are not applicable. The paper's SL_REMIA heuristic is not built (the
  ILP variant is its exact one). Tests: `tests/solvers/test_robust.py`.
- **L-12 (2026-11-08) MTCS / MTR / MTMD built (Shalu et al., TODAES 2018; Q-141).**
  `src/meda/solvers/baselines/mtmd.py`, registered as `mtmd` (MTCS/MTR at demand 1), own goal
  waste. Min-Mix 1:1 trees from the ratios' bit columns, interleaved over targets (MTR); a kept
  droplet replaces the leaves or the pair it mixes (common subtrees); demand by cloning the tree
  top-down from the kept droplets (MTMD's CloneNode). The paper pairs at random; ours pairs
  first what a later column wants (largest common subtree first). Paper checks: MTCS Fig. 3
  (7:7:5:5:3:3:2) Tms 9, W 5 **exact**; MTMD Fig. 12(b) (5:3:2:10:12 x3, 14:6:5:1:6 x2)
  Tms 13, W 7 **exact**; MTR Fig. 7 (39:13:12, 30:23:11) ours 14/9 vs 12/8 (random pairing).
  The paper's W leaves out each root's second droplet. On MEDA every droplet is the target
  volume v, mixes v:v; non-dyadic exact targets are not applicable; storage is the chip's (the
  paper assumes none). Tests: `tests/solvers/test_mtmd.py`. With MTMD built, the claim's scope
  is the narrower one in `coverage_audit.md` section 8.
- **L-13 (2026-11-08) MTC and DDMT built (Mitra et al., TCAD 2014; Poddar et al., TODAES
  2021; Q-141).** `src/meda/solvers/baselines/ddmt.py`, registered as `ddmt` (MTC at demand 1),
  own goal steps. One de Bruijn path from CF 0 through the targets (ATSP, exact Held-Karp up to
  14 targets), demand by DDMT's Algorithm 1 (D_i += ceil(D_{i+1} / 2)); SMkS storage schedule
  not modelled. Paper checks, all **exact**: MTC Figs. 5-6 ({5, 11, 14}/16: 6 steps, 4 sample,
  3 buffer); DDMT Fig. 4 ({3, 5} x {4, 8}: sequence {4, 6, 3, 5}, D {2, 4, 8, 8}); DDMT Fig. 3
  ({3, 4, 5}/8 x {3, 2, 5}: 10 mix-splits, 7 sample). The papers' CFs are n-bit labels; a long
  path's droplet drifts below 2^-n from its label, so an exact target off the path's exact
  part is not applicable (our engine delivers the real droplet).
  **Coverage on the B1 sets** (plan emitted and legal / problems): robust s1 31, s3 21, s4 4,
  s5 14, held-out 2; MTMD s1 32, s2 26, s3 25, s4 1, s5 17, held-out 2; DDMT s1 32, s3 16,
  s5 10, held-out 1 (of 100 or 105). Blockers: a v:v mix above M, targets of different droplet
  volumes, non-dyadic targets. MTWM not counted here (slow; the bench run will).
- **L-14 (2026-11-08) TVODA built (Kundu et al., TCAD 2022, Section IV; Q-141).**
  `src/meda/solvers/baselines/tvoda.py`, registered as `tvoda`, own goal fluid. One dilution
  target wanted in Vt = d v units: a forest of FacDA skeleton chains whose roots hold Vt, solved
  with MTWM's ILP (`mtwm.solve`, now taking an edge rule and a reagent-first objective) under
  TVODA's edges (any shallower node in a chain; between chains only P_src = P of the
  destination's child). The forest ordering is in the paper's supplement (not on disk); ours
  follows Fig. 9 and reproduces its forest **exactly** ([4,5,6], [4,5,6], [4,5,3,2] for 71:49,
  M 6, Vt 13). Graph: ours nm 7, ns 9, nw 4 vs the paper's 9, 9, 6 (sample equal, the rest
  lower). Tests: `tests/solvers/test_tvoda.py`.
- **L-15 (2026-11-08) WSPM built (Li et al., TBioCAS 2017; Q-141).**
  `src/meda/solvers/baselines/wspm.py`, registered as `wspm`, own goal fluid (sample first).
  Primary droplets by search, the top-down choice (left a PD, right lower concentration) as an
  exact recursion over (C, S) by (sample, operations, waste), PD sharing and incremental reuse
  greedily from leftovers (a leftover also acts as a free primary droplet). The paper rounds
  each mix to 1/delta (Eq. 1); our engine is exact, so only exact dilutions are taken (a loss
  of options for WSPM). Paper checks: Fig. 6(c) (1/3 from 64(1) + 0(2): 1 op, 1 sample)
  **exact**; Fig. 12(a) (80/256: 4 ops, 1 sample) **exact**; Fig. 12(d) incremental 80 then 56:
  5 ops, 1 sample, 3 buffer **exact**, waste 2 units vs the paper's 4 droplets (it counts
  droplets later reused). Tests: `tests/solvers/test_wspm.py`.
- **L-16 (2026-11-09) Dong's splitting-droplet sharing built (Dong, Chen & Chen, JETTA 2024;
  Q-141; SPEC 0.38).** `src/meda/solvers/baselines/dong.py`, registered as `dong`, own goal
  fluid. The paper's text is garbled; its numbers fix one reading: a piece of "CF x/1024" is
  x/1024 of one sample droplet's volume, cut off by halving splits, and buffer tops each target
  up (Fig. 8's piece counts are the targets' 1 bits; Table 3's 1 sample droplet and 9..1
  operations and waste for x = 2..512 are one droplet's splits). Our engine dispenses exact
  units, so the splitting tree costs nothing: Dong becomes one sample-buffer mix of 2^h units
  per droplet (x / 2^h dyadic, 2^h <= M), demand packed into mixes up to M. Checks: Fig. 10
  (848/1024) 848 sample + 176 buffer, no waste; Fig. 8's gradient 1408 sample units (the paper
  counts ~1.5 droplets of 1024). The paper's droplet counts have no counterpart. Coverage
  (B1 test sets, plan legal / 100): s1 3, s2 0, s3 3, s4 0, s5 2 (of 105), held-out 1; papers'
  set 10 of 132. Tests: `tests/solvers/test_dong.py`.
- **L-17 (2026-11-09) Fukui's droplet reuse built (Fukui & Yamashita, ISOCC 2024; Q-141; SPEC
  0.38).** `src/meda/solvers/baselines/fukui.py`, registered as `fukui`, own goal fluid. A
  target is plain DFMM, or e_w units of one leftover D_w mixed with e_n units of a DFMM droplet
  D_n whose ratio solves the paper's Eq. 3; the paper does not say how e_w / es is chosen, ours
  tries all es <= M and keeps the fewest reagent units, then waste. Targets in order, each
  reusing one leftover of any earlier graph (`dfmm.best_graph` added for D_n). Check: Fig. 3
  (4:3:5 from <3:0:1> at 1 : 2) gives D_n 1:3:4 **exact**. Table 1's averages (7.97 and 10.52
  reagent droplets without reuse, ratio sums 12 and 16) are not reproduced: plain DFMM averages
  4.7-7.4 over every M from 3 to 11 with 3 fluids, and the paper gives no M, fluid count or
  cost rule. On 7:7:6 then a 12-sum target at M 5, reuse saves reagent on 50 of 52. Coverage:
  s1 45, s2 54, s3 49, s4 26, s5 31, held-out 8; papers' set 119 of 132. Tests:
  `tests/solvers/test_fukui.py`.
- **L-18 (2026-11-09) SIMOP built (Bera et al., SN Comput. Sci. 2021, Part I; Q-141; SPEC
  0.38).** `src/meda/solvers/baselines/simop.py`, registered as `simop` (waste > steps >
  sample > buffer), own goal waste. Every 1:1 chain (each step mixes the newest droplet with
  sample, buffer or an earlier step's spare droplet) by depth-first search with range and
  lower-bound pruning, in place of the paper's look-up table. Checks: Table 5 (313/1024) buffer
  first 2 sample / 3 buffer / 3 waste and sample first 1 / 4 / 3 **exact**; Fig. 1 (799/1024)
  10 steps, waste 2 (the paper's 672 and 802) **exact**; Table 6 averages over the 1023 CFs at
  10 bits: steps 9.01, sample 2.30, buffer 2.30 **exact**, waste 2.98 vs the paper's 2.59 (not
  reproduced; a variant reusing any earlier CF without limit gives 1.98 and breaks the sample
  average, so it is not that). 10 bits take 26 ms a CF on average; 11 bits over 9 s, so
  `MAX_BITS` = 10. Demand d is the chain ceil(d / 2) times. Coverage: s1 32, s3 16, s5 11, the
  rest 0; papers' set 2. Tests: `tests/solvers/test_simop.py`.

---
- **L-19 (2026-11-14) The MEDA chip model for the grid harness (D-88, Q-149).** Read from the
  user's routing library (`~/Downloads/routing`). **Chip size:** fabricated MEDA chips 60 x 30
  (Li et al., TBioCAS 2017, HSM) and 60 x 80 (Liang et al., ICML 2021, MARL, 17.2 mm², 1 kHz,
  reservoirs on the sides); synthesis benchmarks 15 x 15 to 70 x 70 (Kundu et al., TIST 2025,
  RLPM; "sufficiently large" chip per test case, plus the smallest chip that fits); 24 x 72
  (Mandal et al., TODAES 2025); routing 10 x 10 to 180 x 180 (Liang 2022 DRL); exact routing of
  one volume-2 droplet up to 100 x 100 (Nakamura, Yamashita, Tomiyama, Gupta, VLSID 2026: 1 time
  unit = a 1 x 1 move in 8 directions; 2 x 1 moves 1 along its long side, 2 otherwise; split 1;
  morph 2). **Mixers:** module library of Kundu 2025 Table 1: 2 x 2 circular (cap 2, time 10),
  2 x 4 circular (4, 7), 3 x 3 SAR (4, 3), 4 x 4 SAR (8, 4), L-circular (4, 5); detector,
  heater, cooler 3 x 3 (detector time 1). Guard ring 1 cell (Mandal 2025: module height 4 + 2;
  routing lanes 4 wide). **Times:** Li 2017 dispense 3 s, mix (2 x 2 array) 2 s, dilute 3 s,
  sensing 0.01 s; its velocity model was validated on the fabricated chip with droplets 5 x 5 to
  15 x 15 electrodes; a droplet needs ~183 ms per electrode at 1 kHz (Mandal 2025, from Li's
  model). Kundu 2025 assumes crossing the chip (H + W - 1 cells) takes one 3 x 3 SAR mix.
  **Scheduling:** HSM schedules online: a ready operation is placed when it fits, else waits
  for the next event (our executor, 14.9). **Gaps:** no published move-time-per-mix in unit
  cells (spans ~3 to ~60), no MEDA mixer above 8 units, optical detection time varies by assay.

- **L-20 (2026-11-14) Routing literature map** (`notes/routing_literature.md`, plan 8.4). Read 37
  PDFs in `~/Downloads/routing` plus the classics in `~/Downloads/Logic synthesis`; web search for
  gaps. **Four lines:** (A) RL routing (Liang ICML 2020/2021, Elfar DATE 2022 / TCAD 2022-23,
  Jiang TCAD 2023, CaCMARL 2025, routing-based synthesis TCAD 2026): motivated by electrode
  degradation; on a healthy chip the ICML 2021 MARL router only matches the exact offline router
  (Keszocze 2017). (B) Exact routing of 1-2 droplets with MEDA physics (SAT: Keszocze 2017,
  Roy 2020; ILP: the Ritsumeikan group 2022-2026, shape-dependent velocity, split, morph; the
  Dijkstra paper, VLSID 2026: optimal for a 2 x 1 droplet up to 100 x 100, ~3,200 s and GBs
  there, two droplets only). (C) Many droplets, heuristic: prioritised A* (Böhringer 2006,
  Manicka 2023, ours), Cho & Pan 2008, BioRoute 2008, flow-based (FCDR 2025), SwarmRouter TCAD
  2026 (thousands of droplets on active matrix). (D) Synthesis with routing on MEDA (Li 2016/17,
  Kundu 2023/25, Mandal 2025, washing-aware routing Shiro 2024/25). **Missing PDFs:** Liang ICML
  2020, Roy TODAES 2020, Böhringer TCAD 2006, Cho & Pan TCAD 2008, BioRoute TCAD 2008, Lu
  TODAES/ASP-DAC 2018, TDMC Lab Chip 2026, Micromachines 2023 DRL. **Gaps:** no multi-droplet
  router is measured on whole assays at our scale; no routing paper looks at shared-intermediate
  plans; modern multi-agent path finding (CBS, PBS, LNS, LaCAM) is not used in the field.

- **L-21 (2026-11-15) Droplet physics, deep read** (`notes/routing_literature.md` section F,
  D-89 step 2). Read in full: Li DAC 2016, Keszocze 2017, Roy TODAES 2020 (`3365993.pdf`, new),
  Elfar TCAD 2022, Shiro 2022 and the Ritsumeikan group's 2023-2026 papers incl. the Biosensors
  2025 target-guided one, Nakamura VLSID 2026, Eenhakkattu Mana TCAD 2025. **Findings:** (1) only
  Li's size-to-speed model (fabricated 60 x 30 chip) and Eenhakkattu Mana's stretching limits
  (CFD + experiments) are calibrated; (2) the shape-and-direction rule (time per move = volume /
  cells on the leading edge: horizontal = width, vertical = height) is the Ritsumeikan group's
  stated simplification of Li; (3) the group's papers disagree on the diagonal (w + h in Shiro
  2022 and the washing papers; 2 for 2 x 1, 1 for 1 x 1 in Nakamura 2026 on) and on the gap
  after a split (>= 1 or >= 2 cells); (4) every exact paper routes droplets of volume <= 2,
  ours reach 12; (5) Roy 2020 assumes uniform speed, Keszocze 2017 one speed per droplet;
  (6) no RL paper uses any of this. Under the generalised rule our big droplets travel 2-4x
  slower than in M11. Still missing: Li TBioCAS 2017, Lu 2018.
- **L-22 (2026-11-18) Two flow-based papers from Sudip Roy's group read** (user added them to
  `~/Downloads/sample prepration/`; `notes/lit_bench/coverage_audit.md` sections 3b and 5).
  (1) **MTDA**, Kamal et al., TODAES 25(3) 2020 (`3357604.pdf` = `MTDA.pdf`, same file): dilution
  of one sample to many targets on an N-segment rotary mixer, targets as z base-N digits; one
  tree per target from its digits with 7 mix shapes ((a:b), (a:1:b), (a:1:1:b) and their zero
  cases), an intermediate reused up to N units; objectives mixes then waste; no demand, each
  target used whole. Compared against FloSPA-D, MTSE+BCS (5000 random sets, N 2-8, z 4 or 8) and
  WARA (Table 4, N 2, z 10: WARA beats MTDA). **Buildable**: its mixes are k:l mixes of unit
  volumes, so it runs on MEDA like the DMF methods (chip and storage design out of scope); fits
  s1/s3 dilution sets with M = N. Not built. (2) **Fault-tolerant architecture synthesis**,
  Huang, Gupta, Roy, Ho, Pop (`0534-5.pdf`): chip-level redundancy for flow-based chips, no
  sample-preparation algorithm; out of scope. The Scholar profile the user sent was not read
  (Google's robot check).
- **L-23 (2026-11-18) MTDA built** (`src/meda/solvers/baselines/mtda.py`, SPEC 0.53, D-97). STDA
  from the radix-N digits (cases 1-9 as three mix shapes), SharingUtility's global table (N uses
  per mix, preorder registration, IC2 before IC1), N chosen as the fewest mixes then least waste
  unless given. **Fig. 5 reproduces exactly** (90/256, mixer-4: 5 mixes, 4 sample, 11 buffer,
  11 waste units). **Table 4 (N = 2, z = 10), MTDA per target, ours on 300 random sets / paper
  (5000):** eta 2: mixes 8.69 / 8.78, sample 2.72 / 2.96, buffer 4.98 / 4.85, waste 5.70 / 5.81;
  eta 10: 6.34 / 6.63, 2.10 / 2.41, 3.32 / 3.45, 3.42 / 3.80; eta 20: 5.42 / 5.92; eta 50:
  4.48 / 5.41; eta 100: 3.88 / 5.35 mixes, 1.34 / 3.25 waste. Ours shares more as eta grows; five
  other sharing readings (prime CFs only, no leading-zero CFs, across trees only, within a tree
  only, CF keyed by level) all miss further. Kept as "our reading": it is MTDA made cheaper than
  printed, so a win against it is not flattered. Coverage on the final sets (2-fluid, a mixer
  N <= M within tolerance, droplet <= N): test_s1 70 / 100, s3 39, s4 10, s5 24, held-out 6 (16
  break the chip's storage), litbench_paper 128 / 132, dmfb_sweep 491 / 491, test_emrcm 711 /
  2847 (all its dilutions); milliseconds a problem. Light check (30 s search, Mac, not a
  result): on 2 problems with 100 targets ours is 13-22% cheaper under the steps goal.

## 7. Figure and table ideas

1. 7/32: naive vs optimal plan as two small DAGs (E-3).
2. Sharing and reuse: the two E-5 worked examples, tree vs optimum, with sample/waste/mixes.
3. Headroom by cell (E-5 table) and the coverage map of the 16 cells (E-4).
4. Bound tightness: LB/optimum distribution, before and after 0.21 (E-6, E-8).
5. The give-up pathology: failure-cost multiples per stage before/after the fix, and pilot-1 vs
   pilot-2 s1 success curves (F-11, E-9, E-10).
6. Random-play success vs branching factor and plan length (E-11) as the motivation for the warm
   start, and then (once run) learning curves with vs without the warm start.
7. Architecture diagram: fluid tokens → composition embedding → relation-biased attention →
   per-candidate scorer; the c1/c4 example (two candidates that look identical locally; one uses
   up a droplet another target needs). The c1/c4 costs in chats are **illustrative**.
8. Throughput table (E-12) for the appendix.
9. Later: gap-vs-axis curves (SPEC 1.5), held-out cell result, baseline comparisons per cell.

---

## 8. Threats to validity and open items

- **MTDA's mix count (E-108):** we beat MTDA under MEDA's cost (two-input merges, then waste). Counted as on its flow-based chip (one N-segment mix = 1), MTDA uses fewer mixes on 18 of 60 B2(c) rows (17 cells with N >= 3 and 20+ targets, and Fig. 3); we still keep 2-10x less waste and less sample there.
- Two unread papers could narrow the claim (L-4).
- **Home ground of the exact methods (D-100):** on 1:1 deep dilutions (B3) NFSP, SIMOP and MTWM
  are cheaper than method-v3 on 58-73 problems (dearer on 0, 7 and 27); NFSP's many-target 1:1 tables,
  SIMOP's waste-first single targets and MTWM's many-reagent mixtures at M = 5 are not run, and
  would be expected level or worse for us. The claim is MEDA k:l problems, not their ground.
- Frontier "best known" is still our own construction, which never shares; a sharing search
  baseline would make the gaps more convincing (D-18 options). *Partly addressed by E-17: the sharing pass tightens
  best known on many-target problems (not yet written into the answer keys).*
- The bound is still loose on stages 4–5 (median 0.33–0.39 of best known); a forced-waste term
  is the noted next step.
- Limited storage may rarely bind (E-7); measure on trained agents before claiming the storage
  gap.
- Negative gaps averaged over solved problems only are biased toward easy problems (F-11 showed
  how badly). Always report success rate next to gap.
- Pilots used 2 seeds; SPEC 12.3 asks for ≥ 3 for reported results.
- Cost weights are fixed (64/8/1); baselines optimise other metrics, so report each paper's own
  metric too.
- No agent has yet been evaluated on mixtures successfully; the generalisation and frontier
  claims are untested.
- Supervisor questions open: the platform's real M, mixer footprint, reservoir count, real cost
  weights, whether the router can serve as a cost oracle.

---

## 9. Where things live

- Design: `SPEC.md` (changelog at the top, 0.2–0.22). Project thesis: `PROJECT_CONTEXT.md`.
- Experiments: `notes/track2/` (`e1_coverage.md`, `results.md`, raw `.jsonl`),
  `notes/training_regime_research.md`, `scripts/headroom.py`, `scripts/check_bound.py`,
  `scripts/regime_report.py`.
- Pilot runs (workstation): `outputs/pilot_old_penalty/` (pilot 1), `outputs/pilot/` (pilot 2).
- Architecture explainer with a 27-entry decision log: "MEDA Agent Anatomy" artifact,
  https://claude.ai/artifact/A16FRKXRUpFSrXYU5JBv8U (private).
- Chat transcripts: `~/.claude/projects/-Users-adityatully-projects-btp/*.jsonl`.
