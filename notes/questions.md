# Questions

Every question the project has asked, big or small, and where it stands. An **open** question
points to the plan step (`notes/plan.md`) meant to answer it. A **closed** question gives the
answer, how it was settled, and the evidence (IDs like E-22 point to `notes/paper_log.md`).

**How to maintain it**
- Add a question the day it comes up, even a small one. Give it the next free ID; IDs never
  change or get reused.
- Status is one of:
  - **Open → plan x.y**: a plan step will answer it. If no step does yet, write **Open, no step**.
  - **Closed (experiment)**: a measurement answered it. Give the result and the E-/F- ID.
  - **Closed (decision)**: we chose and didn't measure. Give the D- ID. These can be reopened
    if new evidence comes in.
  - **Closed (by construction)**: the code or the definitions answer it. Say where.
  - **Parked**: real, but not worth answering now. Say why.
- When a question closes, keep it and change its status. If a later result overturns the
  answer, reopen it and say which entry did it.
- The first table lists only the open questions. Keep it in sync with the sections below.

*Started 2026-10-27 from the paper log (D-1–D-35, E-1–E-28, F-1–F-16), the plan and the
chats. Last updated 2026-12-20 (Q-168 added, D-113; Q-167 closed, E-130; Q-166 planner part, E-129; Q-31 evidence, now plan 9.5). Before that 2026-12-19 (Q-166, Q-167 added, D-110; Q-167 partly answered, E-128).*

---

## Open questions at a glance

| ID | Question | Where it gets answered |
|---|---|---|
| Q-8 | Is RL worth it here: does the agent beat the best planner on stages 3–5? | 3.5, 4.1 |
| Q-11 | How much does the agent depend on the planner-derived recipe hint? | 5.3 |
| Q-12 | Can search at decision time (AlphaGo Zero style) do what the hints do now? | 4.2 |
| Q-18 | Would progress shaping help long plans? | 3.5 (fallback) |
| Q-31 | Does a storage limit actually change what good plans look like at our sizes? | 9.5 (RE2; was 4.1) |
| Q-34 | Paper benchmarks, tiers 2–6 | Phase 6 |
| Q-40 | Is the sharing pass near-optimal on many-target mixtures? | 2.3 |
| Q-41 | What's the reference ("best known") every grading uses? | 2.1 |
| Q-42 | Can we prove more optima on the val sets? | 2.2 |
| Q-156 | Does the sharing pass need all 4 target orders, or do 1-2 give the same plans faster? | 6.7 (D-96) |
| Q-157 | Does our method beat MTDA (flow-based multi-target dilution) on the final sets and on its own protocol? | Closed (E-107, E-108): yes. 0 losses on the final sets (1,494) and on its own protocol (564, 0.692) |
| Q-161 | Do the three methods we only draw level with (NFSP, MTWM, SIMOP) hold level, or beat us, on their own papers' experiments, which no set covers yet? | **Decided 2026-11-18 (D-100): not built**; expected level or worse (their exact solvers' home ground, B3 evidence); stated as a threat to validity |
| Q-158 | Is every choice in method-v3 backed by an ablation, a sweep, a proof or a citation? | 6.9 (D-98) |
| Q-159 | Is the s4-s5 depth limit (E-81) a property of the method, or of 256 simulations per move? | **Closed 2026-11-20 (E-110):** of sims per move (32 sims: 12 moves on s4-s5; 2048: 0), but deeper is dearer, so not a limit on cost |
| Q-160 | How much do method-v3's results vary between identical runs (CPU deadline, tie order)? | **Closed 2026-11-19 (E-106):** identical runs within 0.2%; random tie-breaking 3% dearer, so the candidate order is part of the method |
| Q-163 | Do chain depth 4 and more target orders, cheaper by ~4-5% in the planner alone (E-109), make method-v3 cheaper too? | Chain: at equal time (900 s) depth 4 is 1.7% cheaper (level), depth 5 has no plan by 900 s on 12/110 (E-115); **depth 3 kept** (user, 2026-11-21); orders: **no** (E-111: +4/+12 orders 0.8-1.0% dearer, emrcm 2.6-3.6% dearer from fewer leaves) |
| Q-164 | Why does each planner recipe exist (chain, split tree, MRCM tree), from first principles and by measurement? | **Closed** (E-113, E-114): in the method, no chain 6.1% dearer, no MRCM 13.4%, no split tree = no plan on 77/110; direct and one mix change nothing (argued) |
| Q-165 | Does a larger MRCM budget (4x, 16x: 5.6% / 8.3% cheaper in the planner alone, E-118) or more blend partners make method-v3 cheaper at 900 s? | **Closed (E-119):** no. At 900 s MRCM budget 4x 1.003, 16x 0.991 (level; 16x overshoots to 8,382 s); blend 2 dearer on s4-s5, 8 level |
| Q-162 | Which noise band reads J2-J7: D-98's (all of J1's runs, seeds included: up to 6.3%) or the repeats' alone (up to 0.2%)? | Waiting on the user (E-106) |
| Q-166 | Without the storage limit, how often and how much do the planner's and the search's plans change (graphs, not only cost)? | 9.5 (RE1, RE2; D-110) |
| Q-168 | Which limit causes the limits-vs-free differences: storage S or the step limit? | Open, no step (control proposed, needs agreement; D-113) |
| Q-49 | How do the agent and planner compare with published heuristics? Could one be a better teacher? | 2.4 (stages 1–2), 6.3 (all) |
| Q-148 | Do the gaps on small problems (s1 6% above optima, deep 1:1 dilutions, NFSP level) close if the search uses its leftover time? | **Closed 2026-11-15 (E-95):** no; more sims at the root cheaper on 8 of 120, gap 2.88% → 2.80%; method-v3 stays |
| Q-101 | Has the agent been fully trained (all stages, regime chosen, 3 seeds)? | 3.5, 3.6, 5.4 |
| Q-103 | Is the mini benchmark's problem set big enough and unseen? | 2.4 |
| Q-104 | Should MRCM become part of our planner and teacher for mixtures? | Open, no step yet (E-29) |
| Q-105 | Too much dependence on the greedy planner's recipe hint? Can hints come from the problem alone? | Dilutions yes, mixtures no (E-32); open for mixtures |
| Q-50 | Does the best planner as teacher beat the plain sharing pass on stages 3–5? | 3.4 |
| Q-60 | What hints do stages 3–5 need? | 3.3 |
| Q-71 | Pure RL vs RL with a teacher on stages 3–5 | Waiting on the user (plan §5) |
| Q-107 | Can the network learn the plans search finds (search as teacher), and beat the planner without it? | Round 1 partly (E-34); 4.2, round 2 (D-40) |
| Q-108 | Can the value head learn to judge positions, so the planner leaves the search? | Small problems yes (E-35, E-40, E-43: 17/23); full size no: neither more data (E-40) nor dead-end labels (E-43) helped; to the supervisor |
| Q-109 | Does the AlphaZero loop climb (each round's network better than the last)? | Small problems slightly (E-35, E-40); not on s3-s5 (E-40); loop stopped there (D-45 rule) |
| Q-110 | Why did s2 drop to 47.5% when copying the search's plans? | Persists in round 2 (E-35: 45%); open, no step |
| Q-119 | Does training on dead ends from its own games teach the value head to judge full-size problems? | No: closed (E-43; on average yes, at the cliff no, 50/99 unfinished) |
| Q-120 | Does training on the outcomes of its own no-planner play (AlphaZero targets) make the loop climb? | Closed → E-45: no (24/23 → 24/24 below/unfinished, 8 turns) |
| Q-121 | Is there anything for the network to do: does the search try every move anyway, and are sibling gaps smaller than the head's error? | Closed → E-46: prior has room (85 moves, 10% tried); sibling gap 16 vs head error 142 |
| Q-122 | Does the exact lower bound carry most of the cost to finish, so the value head can learn only the excess above it? | Closed → E-47: about half (excess 340 of 777); projected error 62 vs gap 16, still too coarse; head ranks no better than the bound |
| Q-123 | Can the network learn where the planner's finish can be beaten (gain head), well enough to help the search? | Closed → E-48: no; weak signal (AUC 0.66), picks best sibling 0.74 vs planner 0.75 |
| Q-124 | Is the value head held back by how much data it sees: with clean planner-finish labels, does its agreement with the planner's sibling choice rise from 3k to 100k positions? | Closed → E-49: helps slowly (0.34 → 0.39); error ~N^-0.10, far from the gap |
| Q-125 | Change the claim to "search over a planner, with learning where the planner is weak", and stop trying to replace the planner on s3-s5? | Open, waiting on the user; after D-54 (plan 4.2) |
| Q-126 | Can a value head rank sibling moves if it reads the candidate moves (and hints), or is trained to rank instead of to hit the cost? | Closed → E-50: ranking helps (0.38 → 0.52), below the 0.55 bar |
| Q-128 | Does the search improve a published planner (MRCM) put at its leaves, as it improves ours? | Closed → E-55: yes, below MRCM on 7 of 13 of set B (bar 5), 5.1% below on average |
| Q-144 | How do we count the 4 planner runs' time: one after another (serial, today), side by side (parallel), or the search beside them too (E-71)? | Closed → D-83: method-v3 frozen; the runs are baselines with their own times, not part of our method |
| Q-143 | Can the search drop the 4 planner runs if the planner's decisions are moves in it (planner jumps, E-68)? | Closed → E-70: no; v3 fails both bars (dearer than the runs on 10.3%, bar 2%; 1.054 of v1), and jumps slow the search |
| Q-142 | Why is our method 5-9x the bound on 4-5-fluid mixtures at 1/512, and why does DFMM beat it on 660 of 2,046 (E-66)? | Closed → E-74: the bound is loose there (DFMM also 5-6x) and the MRCM finisher was too slow for the search (E-67); A3 (one finisher per problem, D-75) is 7.3% cheaper at N 4-5, DFMM losses 41 → 30 of 60, level elsewhere; A3 is method-v2 |
| Q-141 | Which of the 13 unbuilt methods in the folder do we build, and in what order (L-9)? | Closed → L-10 to L-18: all built, one by one (user); Dong collapses to one mix per droplet in our engine, Fukui and SIMOP partly reproduced |
| Q-140 | Why does our method end dearer than our own planner on 27 of 100 held-out and 17 of 100 s4 test problems (E-64)? | Closed → F-18: a reporting error (`bench.py` read the search alone); fixed, B1/B2 to be re-summarised on coe9 |
| Q-139 | What time budget does our method get in the paper's headline tables (900 s, or a smaller fixed budget with 900 s as an extra column)? | Both reported (60 s and 900 s, user 2026-11-07); which one heads the tables is Tom's call |
| Q-138 | Does any published method still beat our method (search over the greedy MRCM pass) on the lit-bench and val problems? | Closed → E-62: on 5 of 167 (FacDA 3, NFSP 1, DFMM 1); two by ~1.8x |
| Q-137 | Does the search need the planner's lookahead, or does it make the recipe choice itself? | Closed → E-61: it makes it itself; greedy MRCM finishes 0.900 of the new planner (below on 79 of 99) vs lookahead 0.916 (72); no faster chooser needed |
| Q-136 | Does the search add more over the new planner when its leaves are finished by that planner? | Closed → E-60: yes; 8.4% below the new planner (was 3.7%), below on 72 of 99 (was 54); gain mostly on s4-s5 |
| Q-135 | With the stronger planner (MRCM's tree + lookahead) as a variant, is the search still below it on set C? | Closed → E-59: yes, below on 54 of 99 (bar 33), but only 3.7% cheaper on average (was 17.2%); most of the margin was greedy recipe choice |
| Q-134 | Is the greedy recipe choice why MRCM's recipe is dearer on some many-target problems, i.e. does choosing recipes matter? | Closed → E-58: yes; with lookahead dearer on 0 of 242, 12.1% cheaper on average, all 17 losses fixed; 15x slower (1.5 s median) |
| Q-133 | With MRCM's tree as one more recipe, does our planner catch the methods that beat it without losing elsewhere? | Closed → E-57: gains (cheaper on 82 of 162 s3-s5, 11% on average) but dearer on 17 of 242 (bar 12): a separate variant; MRCM and e-MRCM no longer beat us anywhere; FacDA 7, DFMM 9, NFSP 4 still do |
| Q-132 | Does the search improve most published heuristics put at its leaves (DFM, FacDA, Generic, DFMM, with MRCM from E-55)? | Closed → E-56: no, 1 of 4 improved (DFM 5/13; FacDA 2, Generic 3, DFMM 4); with MRCM 2 of 5. The search over our planner beats each on 6-11 of its 13 best problems |
| Q-131 | On bigger problems, does one planner finish get so slow (median >= 10 s) that the search affords only a few leaves, leaving room for a network? | Closed → E-54: the finish is slow at 40 targets (E-53, median 25.6 s), but the network does not speed the search there (no arm passes D-43; the network alone finishes 1 of 10) |
| Q-130 | Under the literature's other goals (steps first, waste first), do the planner and the search over it fall short of the optimum, leaving room for a network? | Closed → E-52: no (after the search at most 2.2% of proved problems > 2% above, mean gap <= 2.1%) |
| Q-129 | Does the network guide the search where our planner is weak at full size (s3-s5 problems where e-MRCM or NFSP beats it)? | Closed → E-51: no (0.754 vs 0.755 at 60 s, 13 problems) |
| Q-127 | Does the search build intermediate droplets the planner never makes, reused later to cut cost (the "unexpected moves")? | Closed → E-78: yes; 192 of 211 search wins (91%) use a novel reused intermediate (123 shared by 2+ mixes), 2 of 98 ties; gain 19.7% vs 4.8%. Causal check E-80: they cause the gains (98% outside every single-target recipe; one move explains >= half the gain on 46 of 59) |
| Q-117 | Does our e-MRCM reproduce the paper's Table III (its gain over MRCM on 2-5 targets)? | No, not under our Eq. 11 reading; closed: e-MRCM is reported as "our reading" (L-7) |
| Q-118 | What time limit per ILP solve for NFSP on s3-s5 (3 of 20 s3 dilutions hit 60 s)? | Closed: 600 s on the workstation (user, L-8) |
| Q-72 | Self-imitation if cost stalls near the teacher? | 4.3 |
| Q-73 | Are the results stable across seeds? | 5.1 |
| Q-78 | Root cause of the long-plan failures (s2, and s3–5 zero-shot) | 3.2, then 3.5 |
| Q-82 | Can the network copy the best planner on s3, s4, s5? | 3.4 |
| Q-83 | Does warm start + PPO pass on s1–s3, s1–s4, s1–s5? | 3.5 |
| Q-84 | Can stage 4–5 demonstrations from the best planner be made fast enough? | 3.4 |
| Q-87 | Which training regime? | 3.6 |
| Q-88 | What's the curriculum? | 3.6 (the user designs it) |
| Q-91 | Do robust-aliquot, Dong 2024 or e-MRCM narrow the claim? | 6.1 |
| Q-95 | The real platform: M, mixer footprint, reservoirs, cost weights, router as cost oracle | Supervisor |
| Q-96 | Do the generalisation claims hold (unseen sizes and constraints)? | 5.2, 6.4 |
| Q-146 | What are realistic MEDA durations (dispense, mix, detect hold, detector changeover), mixer count and detector count? | Literature, supervisor; 8.3 sweeps placeholders (SPEC 14.2) |
| Q-147 | Is list scheduling close enough to the optimal schedule (within 5% on average), or does scheduling need search? | Small and medium plans yes (E-84: s1-s3 all optimal); largest s4-s5 plans no: 1.077 x the ILP's best on 17 graded, up to 1.24, plan order beats critical path 16/0 (E-87); 11 ungraded. Open: search over priorities for them? |
| Q-149 | How far does a MEDA droplet travel during one mix (move time against op durations), and how big is a mixer module for each mix volume? | Literature, supervisor; 8.4 sweeps 3/15/60 cells per 3 x 3 mix (D-88, L-19) |
| Q-150 | How much of the grid run time do routing conflicts cost (A* against a perfect router, same placement and order)? | Pilots (E-93): 60 x 60 1.5% at u5; crowded 30 x 30 at u1 15% (up to 40%), D-89's unclear band; mostly travel distance. Full run: user's call |
| Q-151 | Module-based, routing-based or hybrid synthesis for the claim? | Open; hinges on Q-152 (D-89, doc §15 #1) |
| Q-152 | Is there a MEDA model of mixing during transport (mix progress per move and shape)? | Literature, supervisor (doc §15 #2; only Paik's DMFB table known) |
| Q-153 | Under MEDA physics, may a droplet split into many small pieces on the way and merge at the goal, and what does it cost (rounds, spacing of the pieces)? | Closed (decision) → D-102: B only, 2 -> 1 + 1 as published; gap = split window |
| Q-154 | Do the 16 published methods make the search's novel intermediates? | Closed → E-100: 80% of 4352 stay novel, 89% of 1012 wins keep one (bar 90%, missed); matches come mostly from single-target runs |
| Q-155 | Which electrode degradation model does the routing gym use, and what is the fair baseline under it? | Closed (decision) → D-102: Elfar et al. TCAD 2022; baseline A* replanning after failed moves |

---

## A. The problem and the claim

**Q-1 What exactly does the paper claim?** · Closed (decision, 2026-10-21, paper log §1.2)
One policy produces near-best-known plans for MTMD mixture preparation on MEDA with a storage
limit, a class no published method handles, and matches specialised methods on the
sub-classes they do handle. Fixed by the user.

**Q-2 Is "it generalises across sizes" the headline?** · Closed (decision, 2026-10-21, §1.2)
No. It's a requirement of the agent. Classical heuristics already work for any M and any
ratio without training, so "it generalises" alone is weak against them.

**Q-3 Which constraint cells does the literature already cover, and which are frontier?** ·
Closed (experiment, E-4)
Covered: no demand and no storage limit (WSPM, FacDA, MRCM, e-MRCM, MTWM). Frontier: demand > 1
together with many targets or a mixture, and every cell with a storage limit.

**Q-4 MEDA k:l mixing or DMFB 1:1?** · Closed (decision, D-10)
MEDA first. 1:1 (M = 2) is only a sanity check.

**Q-5 Must every frontier result be graded against an optimum before we train?** · Closed
(decision, D-18)
No. A cell is frontier because nobody has tried it. Where we can grade, we grade (optimum,
lower bound, constructions). Elsewhere the agent is first and the result is reported as an
interval.

## B. Why RL, and the planner's role

**Q-6 Why RL, when the transition function is known exactly?** · Closed (argument, §1.4;
user commit `d0da1f9`)
"The model is unknown" isn't the reason. The reasons: (1) amortisation, since exact search
is intractable past tiny problems while a policy answers in milliseconds; (2) a learned value
is the missing heuristic for k:l mixing with many targets, demand and storage; (3) later, the
cost becomes genuinely unknown (completion time from the router). This is an argument, not a
measurement. Q-8 is the measurement.

**Q-7 Where can the sharing pass be beaten, and by how much?** · Closed (experiment, E-28)
Rarely, but by a lot when it can. It's optimal on 141 of 220 proved small problems and more
than 2% off on 27 (12%), up to 90% (one outlier at 301%, checked as real). The 8 cells that
meet the rule are mostly tight storage (5) and many targets (6).

**Q-8 Is RL worth it: can the agent beat the best planner where it matters (stages 3–5)?** ·
**Open → plan 3.5, 4.1**
Partial evidence so far: on stages 1–3 the agent found plans 13–64% cheaper than every planner
variant on a few problems (E-28: s1 7/40, s2 8/40, s3 mixtures 3/20). But it's also dearer on
others (s1: 14/40, E-22). On stages 3–5 nothing has been trained yet.

**Q-9 Doesn't a planner-derived hint at inference undercut the RL claim?** · Closed (decision,
D-35)
The user's argument: if the agent beats the planner while using its hints, the hybrid is a
valid result. The paper says so plainly. Q-11 measures how much the agent depends on the hint.

**Q-10 Does the full planner run at inference?** · Closed (by construction; D-34, D-35)
No. At inference the planner enters only through the recipe hint. That's a fixed map per
target, built once from the problem statement when the episode starts, from the
single-target tree's and the sharing pass's recipes (`solvers/hints.py`). The teacher and the
failure penalty are used only in training. The chain hint is pure arithmetic on the problem,
with no planner involved.

**Q-11 How much does the agent depend on the recipe hint?** · **Open → plan 5.3**
(ablation: chain hint only). Partial evidence: on s1 the planner-free chain feature alone takes
copy success from 25% to 67.5% (E-16). But on s2 the teacher's mix isn't a pure-fluid chain
in 176 of 325 states (E-16), so mixtures probably need the recipe hint.

**Q-12 Can we do AlphaGo Zero style instead: search plus self-play, with no planner prior?** ·
**Open → plan 4.2** (small MCTS test at decision time)
MCTS needs a leaf value ("finish from here" exists, E-18) and a prior (the network's policy,
which only exists after the warm start). It was considered and deferred in D-30, D-32 and
D-34. It's favoured if headroom exists, because lookahead targets the sharing pass's known
miss (Q-55).

**Q-13 Are there benchmark problems the planner can't solve, where the agent is the only
option?** · Closed (by construction and a check, E-28, D-35)
No, not at our ranges. The generator keeps only problems a construction can solve, and the env
refuses problems it can't price. Only 1 val draw was discarded (`val_s5_v2`) and 3 of 48 in E3.

**Q-14 Do cheap planner variants already take the headroom?** · Closed (experiment, E-28)
Much of it, yes. Lookahead 3 and extra target orders found most of the improvements on the
medium and val sets. So the bar is the **best planner**, not the plain pass (D-35).

**Q-15 Can RL beat its teacher at all?** · Closed (experiment, E-19, E-22)
Yes, on s1: the mean gap went from −5% to −16% after imitation ended, and the largest win was
`val_s1-024` at 77 vs 213. It's not a uniform win (dearer on 14/40). On s2 it didn't improve
the cost (mean ratio 1.035).

## C. Environment, reward and penalty

**Q-100 Where is the agent better than the planner on stages 1–2?** · Closed (experiment, E-22,
E-28)

Against the best planner (`notes/headroom/records.jsonl`, E-22 weights, greedy):

| | cheaper | equal | dearer | failed |
|---|---|---|---|---|
| `val_s1_v2` | 7 | 19 | 14 | 0 |
| `val_s2_v2` | 8 | 12 | 14 | 6 |

- **Wins** are on problems where the planner draws many sample units (5–7 on s1). The saving
  is mostly a multiple of 64, so the agent draws 1–3 fewer sample units. Examples:
  `val_s1-003` 209 vs 402, `val_s1-024` 77 vs 213, `val_s2-007` 373 vs 458.
- **Losses** are mostly 1–6 units (a little extra waste). A few are large: `val_s1-016` 455 vs
  325, `val_s1-018` 205 vs 134, `val_s2-023` 459 vs 291, `val_s2-028` 845 vs 635.
- **On the proved small problems** (E2 s1/s2) it never beats the planner, except on
  `mix-one-d1-loose-14` (330 vs 385; the optimum is 96).

The agent's sample units weren't recorded, so "fewer sample units" is inferred from the cost
differences.

**Q-101 Has the agent been fully trained?** · **Open → plan 3.5, 3.6, 5.4**
No. The only trained agent is E-22, a test run:
- one seed, 3M steps;
- stages 1–2 only, half and half, with no promotions, so it wasn't a regime test;
- imitation faded to 0 at 1M steps, then pure PPO.

The regime was never chosen (pilots 1–2 chose none, E-9, E-10). Full training comes once stages
3–5 are learnable: warm start + PPO on s1–s3, s1–s4, s1–s5 (3.5), then regime pilot 3 with the
user's curriculum (3.6), then the full run with 3 seeds (5.4). Every result so far, including
the mini benchmark (2.4), is from the E-22 agent. It gets re-run on the trained agent.

**Q-102 Does the agent learn beyond copying the teacher?** · Closed (experiment, E-22, E-25,
E-28)

Yes. After the imitation term reached 0 it trained 2M steps on reward alone.
- **Cost:** on s1 its mean gap moved from about −5% to −16%, past the teacher's −13.3%.
- **New plans:** some are cheaper than anything the teacher or the planner variants make, and
  the teacher never showed them (`val_s1-024` 77 vs 213).
- **New habit:** it dropped the teacher's discards (probability 0.85–0.96 → 0.00–0.04).

But learning also made it worse in places: dearer on 14/40 problems per stage, and the s2
decay. It still reads the planner's recipe hint at inference (Q-9, Q-11).

**Q-103 Is the mini benchmark's problem set big enough and unseen?** · **Open → plan 2.4**
Adding the problems from each paper's own examples and ~100 fresh s1 and s2 draws (user,
2026-10-27). The val sets and paper problems are unseen by the agent. Fresh draws may overlap
its training draws, so they're reported separately.

**Q-16 Round mixes that can't be represented, or make them illegal?** · Closed (decision, D-1)
Illegal. Rounding makes the arithmetic inexact and breaks the oracle.

**Q-17 What's the reward?** · Closed (decision, D-2, D-3)
−cost per step, γ = 1, no terminal bonus, with exact fractions. V* is then minus the optimal
cost, which can be checked.

**Q-18 Would progress shaping help (reward += the planner's finish cost before − after the
move)?** · **Open → plan 3.5, second fallback**
Deferred in D-34. It costs one planner call per step: ~5 ms on s2, ~2 s on s4 (E-18).

**Q-19 How do we handle a huge, mostly illegal action space?** · Closed (decision, D-4)
Mask illegal actions. Each candidate carries exact afterstate features computed by the env.

**Q-20 How should an unfinished episode be charged?** · Closed (decisions D-5 → D-26 → D-32)
First, the construction's cost from scratch. Then ×2 after F-11. Now ×2 the sharing pass's
finish from the final state (`share` penalty).

**Q-21 Why did pilot 1 learn to give up?** · Closed (experiment, F-11)
Failing cost only ×1.09–1.33 of the best known plan. So any finished plan more than 9–33% worse
earned less than giving up. Fixed by D-26.

**Q-22 After the fix, does finishing always pay?** · Closed (experiment, E-11, E-19)
Under the construction penalty, failing cost a median 6.0× (s1) and 5.1× (s2) the best known.
Under the `share` penalty a failed episode can cost less than the best known, which is correct
when its moves were good. So the test bar became per state (D-32).

**Q-23 Did the old penalty ignore droplets already built?** · Closed (experiment, E-18)
Yes. Finishing from the state costs a median 4% (s1) to 54% (s4) of what the old penalty
charged. Fixed by D-32.

**Q-24 Does the `share` penalty fail to charge leftovers, and does it matter?** · Closed
(experiment, E-24, E-25 D4)
It's a real inconsistency: 17–62 units, 2–12% of the penalty. It's too small to explain the
hoarding.

**Q-25 Should waste be charged up front?** · Closed (decision, D-34, after E-27)
Not adopted. Hoarding turned out to be a symptom (Q-77).

**Q-26 How long should an episode be allowed to run?** · Closed (decisions D-15, D-27; F-12)
A depth rule computed from the problem, counting (fluids − 1) mixes per delivery and floored
at 2× the witness plan.

**Q-27 Should the cost weights be an input to the network?** · Closed (decision, D-12)
No. They're fixed at 64/8/1. Preference conditioning is later multi-objective work.

**Q-28 Does sample cost (64) dominate small plans?** · Closed (decision, D-25)
Yes, so report sample units saved next to cost.

## D. Problem distribution and benchmarks

**Q-29 What ranges of M, F, T, demand, storage and accuracy?** · Closed (decision, D-11)
The widest the literature supports. SPEC 1.3.

**Q-30 Droplet volume up to M/2 or up to M?** · Closed (decision, D-16; F-7)
Up to M. M/2 was only where our own constructions stopped.

**Q-31 Does a storage limit actually change what good plans look like at our sizes?** ·
**Open → plan 9.5 (RE2; was 4.1)**
For constructions it rarely binds: 1 of 180 problems (E-7). But 5 of the 8 headroom cells are
tight storage (E-28), so it matters for optimal plans. It still needs measuring on trained agents.
2026-12-20 (post-review redesign): for the planner it binds where storage is tight (graphs
change on 15 of 21 problems with S <= 5, E-129), but on the 179 small e2 problems whose
chip-free optimum is certified the optimum is the same with and without the limit (E-130).
The search's answer is RE2 (plan 9.5).

**Q-32 Can training draw benchmark problems?** · Closed (fix, F-5, D-24)
Not any more. `exclude` is wired, the hash is chip-agnostic, and a test fails if it's unwired.

**Q-33 How are stages built, and which cell is held out?** · Closed (decisions D-19, D-20)
One constraint is added per stage (dilution → mixture → demand → many targets → storage). The
held-out cell is dilution + many targets + demand + storage, so the headline mixture cell is
still trained.

**Q-34 Paper benchmarks, tiers 2–6.** · **Open → plan Phase 6**
Not built yet.

**Q-35 Total output volume as an input (TVODA style)?** · Parked (D-13)
It needs a core change, and no step needs it yet.

**Q-36 Is a 40-problem val grading reliable?** · Closed (experiment, E-21)
The noise is about ±6 points per grading. E-20's 95% on s1 was noise; repeated runs give
70–77%. Trust a trend over several gradings, never one.

## E. Exact search, bounds and grading

**Q-37 What does "proved optimal" mean, and how does exact search differ from our planner?** ·
Closed (by construction, SPEC 10; E-1, E-28)
Exact search is A* with an admissible lower bound plus branch and bound from a starting plan.
"Proved" means it exhausted the search space, so no cheaper plan exists. On a timeout it
returns only a lower bound. The sharing pass is a fast greedy constructor that proves nothing.

**Q-38 Can exact search grade medium problems?** · Closed (experiment, E-3, E-6, E-28)
No: 0 of 45 medium problems even with 600 s. The search space is the limit, not the bound.

**Q-39 Is the lower bound admissible, and is it tight?** · Closed (experiment, F-14, E-8, E-6,
E-17)
It's admissible after the 0.21 fix (0 failures over 300 problems). It's tight (within 5%) when
the optimum wastes almost nothing, and loose on single targets and mixtures. A val-set ratio
certifies a plan only when it's near 1 (lesson 10).

**Q-40 Is the sharing pass near-optimal on many-target mixtures?** · **Open → plan 2.3**
Uncertified. On val_s4/s5 it sits at 1.65–3.58× the bound, with 22–72 units of waste (E-28).

**Q-41 What's "best known" in every grading?** · **Open → plan 2.1** (decision made, D-35;
answer keys `_v3` not built)
The cheapest of every producer, the agent's plans and the proved optima. The bar to beat is the
best planner (cheapest of `share`, `share_look3`, `share_orders`).

**Q-42 Can we prove more optima on the val sets?** · **Open → plan 2.2**
Exact search seeded with the best planner, with longer budgets.

**Q-43 Is a mean gap over solved problems a fair number?** · Closed (lesson, F-11, §8)
No, on its own it's biased toward easy problems. Always report success next to gap.

## F. Teachers and planners

**Q-44 Is the old construction a good teacher?** · Closed (experiment, E-5, D-31)
It's an expert only on single-target, loose-storage problems (stages 1–2). On stages 3–5 it's
50–135% above the optimum, because it never shares droplets.

**Q-45 Is the sharing pass better?** · Closed (experiment, E-17)
Yes. It's optimal on 51/65 proved small problems against the construction's 34, never dearer,
and cheaper on 237 of 352.

**Q-46 How good is the teacher on stages 3–5?** · Closed (experiment, E-17, E-28)
On small proved problems it's at the optimum on all s3/s4 but one, and s5 median 1.00. Its
weak spots are tight storage and many targets. On many-target mixtures it's uncertified (Q-40).

**Q-47 Is the teacher optimal everywhere on stage 1?** · Closed (experiment, E-19, E-22)
No. On large denominators a cheap buffer-heavy start beats it (`val_s1-008` 168 vs 475;
`val_s1-024` 77 vs 213).

**Q-48 Do lookahead and extra target orders improve the sharing pass?** · Closed (experiment,
E-17, E-28)
Yes, often slightly. Lookahead 3 costs ~15× the time.

**Q-49 How do the agent and planner compare with published heuristics, and could one be a
better teacher?** · **Open → plan 2.4** (stages 1–2, D-36), **then 6.3** (everything)
No comparison exists yet. Methods can't be rebuilt from memory (SPEC 10.4), and E-17 task 3
was skipped for that reason. Step 2.4 implements 5–6 single-target methods from their PDFs.
Multi-target ones (Kundu 2023, Fukui 2024, MTCS, DDMT) wait for 6.3.
**First results (E-29):** on stage 1 the best published methods (FacDA, MRCM) are level with
our planner and the agent. On stage 2, MRCM is clearly cheaper than our planner: mean ratio
0.66 on the val problems it takes, and 1.8% above the optimum against our planner's 43% on 7
proved problems. The agent's costs on the new sets still need the workstation run.

**Q-104 Should MRCM (or its idea) become part of our planner, and the teacher, for
mixtures?** · **Open, no step yet** (raised by E-29)

**Q-105 Does the agent lean too much on the greedy planner through the recipe hint, and can
the hint come from the problem alone?** · **Open, no step yet** (user, 2026-10-27)
What we know:
- Without any hint, copying fails (E-15).
- A planner-free chain hint gets s1 to 67.5% (E-16).
- The agent uses the hints as a map, not a script: it doesn't follow the planner's next move
  (E-30), and it beats the planner on some s1/s2 problems (Q-100).
- But on mixtures it ends up no better than the planner, which MRCM beats (E-29). So the
  recipe hint may cap it there.

Candidate: replace "mixes left along the planner's recipe" with the exact fewest mixes from
a candidate's result to each target, computed from the problem alone.

**Feasibility (E-31).**
- *Dilutions:* yes. A depth-4 pure-fluid chain covers every teacher mix on s1, at under 0.1 s
  per target.
- *Mixtures:* not this way. Coverage is under half, and the search explodes on blends.

Built as SPEC 0.28 `hint_source: problem`.

**Copy test (E-32): s1 holds, s2 drops, as expected.** Problem-only hints: s1 greedy success
100% (planner hints 85–87.5%); s2 mix agreement 37–39% (87–91%) and success 32.5% (45–67.5%).
So the planner can leave inference on dilutions but not, so far, on mixtures. Still open:
whether search at decision time (plan 4.2) can stand in for the planner's recipe on mixtures.

**Q-50 Does the best planner as teacher do better on stages 3–5 than the plain pass?** ·
**Open → plan 3.4** (decision D-35 made, effect unmeasured)

**Q-51 Can the planner finish from a mid-episode state, and how fast?** · Closed (experiment,
E-18)
It always finishes (0 failures in 1,462 states): 4–9 ms on s1–s3 and s5, 1.8 s on s4.

**Q-52 Does the teacher's quality or the hints explain copy success?** · Closed (experiment,
E-21)
The hints. With hints, the old teacher copies as well as the sharing pass. The better teacher
only lowers the cost.

**Q-53 Should we imitate the teacher everywhere?** · Closed (decision, D-31)
No. Only where it's near-optimal, and the imitation fades so RL can leave it.

**Q-54 Exact optima as demonstrations?** · Closed (decision, D-31)
Only where proved. Small problems only.

**Q-55 What does the sharing pass miss?** · Closed (experiment, E-17)
It doesn't build two intermediates ahead and blend them (1/4 at volume 3 on M = 3: 72 vs 136).

## G. Network, observation and hints

**Q-56 One network for any F, T, M, storage?** · Closed (decisions D-8, D-9; E-13)
Yes. A set encoder with fluid tokens and relation-biased attention, 0.88M parameters,
invariant to reordering.

**Q-57 Why did train and eval mode give different outputs?** · Closed (bug, F-6)
PyTorch's encoder layer, once per-head biases were added. Replaced by a hand-written layer.

**Q-58 Can the network find the right first mix from compositions alone?** · Closed
(experiment, E-15, E-16)
No. First-mix agreement was 24% (s1) and 6% (s2), even on trained problems. The arithmetic
(why 1/8 leads to 33/40) is invisible to it.

**Q-59 Is the agent lost off the hint map, or does it see the right move and not take it?** ·
Closed (experiment, E-30)
It isn't lost. In failed episodes the planner's next move is hinted 67–100% of the time, but
the agent picks unhinted mixes (17–50% of its mixes hinted, against 70–98% when it solves)
with low confidence. The rule says "will not commit" on s2, s4, s5 and held-out. The held-out
failures are different: the agent picks hinted moves confidently and still fails, because the
map has no cross-target information.

The rule as first written (kept for the record):
The rule was fixed in advance. Lost: the planner's next move is hinted on < 50% of late steps
in failed episodes, and less than half as often as in solved ones. Doesn't take it: hinted on
≥ 70% of failed steps, but median probability < 0.3.

**Q-60 What hints do stages 3–5 need?** · **Open → plan 3.3** (designed after Q-59)
Candidates: recipes from the best planner across targets; a map extended on the fly from
compositions the agent makes; the planner's next move per state (too slow on s4 as it stands).

**Q-61 How are hints made, and do they look at the chip?** · Closed (by construction, D-32,
D-34, D-35)
10 of 27 candidate columns, on Mix candidates only:
- Recipe hint: fewest mixes from the result to an open target along the planner's
  single-target recipes, capped at "4 or more".
- Chain hint: depth-2 pure-fluid chains, pure arithmetic.

Both are fixed per target. They ignore what's on the chip and reuse across targets
(`val_s2-000`'s map has 15 compositions, 9 of them "4 or more").

**Q-62 Can the whole planner be run per candidate as a hint?** · Closed (experiment, E-18)
No. 4 ms × 200–800 candidates per step is too slow.

**Q-63 Would more data or a bigger network fix copying?** · Closed (experiment, E-15)
No. 3.3× the data moved train agreement only from 0.55 to 0.64.

**Q-64 Does an exact "mixes left" feature fix copying?** · Closed (experiment, E-16, E-20)
Yes, it was the missing information. s1 greedy went 25% → 67.5% with a crude feature, and
s2 went 0% → 65–72.5% with the hint columns.

## H. Training method

**Q-65 Why did pure PPO stall?** · Closed (experiment, E-11, E-14)
Exploration. Random play solves 2/1,200 s1 and 0/1,200 s2 problems, with 200–800 legal moves
per step and 6–12 correct moves needed in a row. A greedy "get closer" policy solves 20% of
s1 problems: the agent can see the distance but lacks the algorithm.

**Q-66 Imitation warm start, reward shaping, easier sub-stages, or MCTS?** · Closed (decision,
D-30)
Imitation warm start, then PPO (AlphaGo-style). The others were deferred.

**Q-67 Can the network copy the teacher?** · Closed (experiment, E-15, E-20, E-21)
Without hints, no (s2 0%). With hints, s1 ~70–77% and s2 ~60–70% greedy success.

**Q-68 Does warm start + PPO work?** · Closed (experiment, E-22)
Yes. s1 100%, s2 85% (peak 97.5%), from the first 100k steps. Pilot 2 had s1 at 42% and s2
at 0% after 10M steps.

**Q-69 Should the imitation term fade or stay?** · Closed (decision, D-31; D-33)
Fade to 0. A constant anchor was dropped as a crutch. It stays the third fallback in plan 3.5.

**Q-70 Is the critic any good?** · Closed (experiment, E-22)
Explained variance 0.88–0.89 at the end of the warm-start run.

**Q-71 Pure RL vs RL with a teacher on stages 3–5?** · **Open → waiting on the user** (plan §5;
was D-31 (6))

**Q-106 Can learning plus search find plans cheaper than the planner, without the planner at
play time?** · Closed (experiment, E-33)
Asked because the agent alone ends level with the planner (E-22, E-29) and every fix so far
improved the planner or its hints. `scripts/search_check.py` compares the greedy agent, search
with planner finishes (network or flat prior) and search with the network's own value (no
planner) on 23 proved planner misses; the reading is fixed in D-37.
**Answer (E-33, 2026-10-28): no, not with today's network.** Without the planner, search with
the network is below the planner on 3 of 23 (1.49 × optimum). Lookahead with planner finishes
finds most misses even with a flat prior (20 of 23, 13 at the optimum), and the network's prior
makes it worse (16 of 23). Learning has not yet added anything search with the planner does not
find.

**Q-107 Can the network learn the plans search finds, and then beat the planner without
it?** · **Open → plan 4.2, expert iteration round 1** (D-38; user, 2026-10-28)
E-33: search with planner finishes finds most of the planner's misses, slowly; the network,
taught by the planner, adds nothing. Round 1 teaches it the search's plans, with a
planner-taught control arm; pass bar in D-38.
**Round 1 (E-34): partly.** The search-taught network guides search as well as a flat prior,
~30× faster, and beats MRCM's cost on 8 of 13 mixtures with planner finishes; alone, or in search
without the planner, it is still not below the planner (greedy 1 of 23, no-planner search 5 of
23), and it got worse on mixtures (val_s2 47.5%). Its value head was not trained.
**Next: round 2 (D-40)**, with the value head trained on what the search observed.

**Q-108 Can the value head learn to judge positions, so the planner leaves the search?** ·
**Open → plan 4.2, round 2** (D-40; user, 2026-10-29)
The no-planner search runs on the value head, which PPO trained on stages 1-2 only and round 1
did not train at all (E-34: 5 of 23). Round 2 trains it on the cheapest remaining cost the
search saw, with a policy-only control; bar (a) in D-40.
**Round 2 (E-35): yes on the small proved problems, not on mixtures.** With the value head
trained, the no-planner search is below the planner on 17 of 23 (policy-only control 7; held-out
value error 269 vs 642 cost units), but fails to finish 9 of 13 MRCM problems. **Next: round 3**
with the value head as judge; handling unfinished problems is to be decided.
**Round 3 (E-40): not at full size, and more data of the same kind does not help.** With 2.5×
the value data, mostly full-size s3-s5, the no-planner search on set C is below the planner on
24 of 99 and fails to finish 53 (round 2: 29, 47); held-out value error stays ~180 cost units.
Small problems hold (17 of 23). Next: Q-115 (the value data has almost no dead ends).

**Q-109 Does the AlphaZero loop climb?** · **Open → plan 4.2, round 2** (D-40; user,
2026-10-29)
Round 1 was half a turn (search taught, the network copied); the new network has not yet guided
a search that teaches it again. Bar (b) in D-40.
**Round 2 (E-35): one turn, slightly.** The round 2 network alone solves 22 of 23 at 1.390 ×
optimum (round 1: 21, 1.447); s3-s5 success 60.8% (59.2%). Bar met narrowly; more turns needed
to call it a climb.
**Round 3 (E-40): on small problems yes, on s3-s5 no.** The network alone is cheaper on set A
(1.286 vs 1.390 × optimum) and solves more s2 greedily (65% vs 45%), but the judge on s3-s5 got
worse; by D-45's rule the loop stops on s3-s5.

**Q-110 Why did s2 drop to 47.5% when copying the search's plans?** · **Open, no step** (E-34)
A guess, unchecked: a searched opening spliced onto the planner's finish is harder to copy
than the planner's consistent style. Round 2 copies visit counts instead of one plan; look
again if the drop persists.
**Round 2 (E-35): it persists** (V 45%, policy-only P 60%), so copying visit counts instead of
one plan did not cure it.

**Q-112 Does search beat the planner on full-size stages 3-5?** · **Closed** (E-36)
(user, 2026-10-30)
Every search result so far is on small problems (set A) or stage 2 mixtures (set B); the claim
is about full-size stages 3-5. D-41 runs the search test on 99 val s3-s5 problems with round 2's
network before round 3 is built.
**Closed (E-36): with the planner yes, without it no.** Search with planner finishes is below
the best planner on 85 of 99 (16% cheaper on average), about the same with a flat prior (83);
with the value head alone 29 of 99, and 47 not finished.

**Q-113 Is search's gain on full-size s3-s5 lookahead, or only more time?** · **Closed** (E-37;
user, 2026-10-30)
E-36's search ran up to 900 s against the planner's ~1 s. D-42 gives the planner the same time
(random restarts) and checks whether the search still wins.
**Closed (E-37): lookahead.** With 900 s of random restarts the planner gains 1-2%; the search
stays ~14% cheaper, on 79 of 99.

**Q-114 Does the network make search faster on full-size s3-s5?** · **Closed** (E-39; user,
2026-10-30)
At 900 s the network adds no quality (E-36: 85 vs 83 of 99); the gain is lookahead (E-37). Its
remaining role as a guide is speed. D-43 races search with and without it at 10 s, 60 s, 900 s.
**Closed (E-39): no on set C** (tied at 10 s and 60 s); **yes on the mixtures** (B: 0.591 vs
0.675 of the planner at 60 s, still better at 900 s), where the planner's finish is weak.

**Q-115 Does the value head get stuck because it never saw a dead end in training?** · **Closed** (E-42)
(2026-10-31, from the user's question on a separate "can I finish?" head, after AlphaDev)
`Search.samples` drops every position with no whole plan seen through it, and the practice
searches finish with the planner, which almost always completes. So the value head's training
data has close to no positions that cannot be finished, and it cannot tell them apart: E-36's
no-planner search fails to finish 47 of 99, mostly not from time. Candidate fix without a
second head: keep positions the search proved dead (the planner finish fails, or the step limit
cannot be met) with the worst value. Check after round 3, only if D-45's bar fails.
**Round 3 failed (E-40)**, and in the way this predicts: more data of the same kind made the
judge worse at full size (53 unfinished, round 2 47). This is now the first thing to check.
Correction (2026-10-31): the value data has *no* dead ends by construction, not "close to none";
what was open is whether that is why the judge fails. D-46 checks it (`scripts/dead_ends.py`).
**Closed (E-42): yes, for 39 of the 53 failed games.** At the first position the planner can no
longer finish, the head's remaining cost is 0.98 × the move before (it does not see the cliff),
and unfinishable positions score cheaper than finishable ones (median 472 vs 944). The practice
search drops only 0.5% of positions, so the dead ends must come from the no-planner search's own
failed games (D-46's rule). Whether to train on them is the user's choice (plan 4.2).

**Q-116 On full-size s3-s5, is the planner weaker on mixtures than on dilutions, and does the
network help there?** · **Closed** (E-41; 2026-10-31, user)
Mixtures are about half of every s3-s5 val set (20/40, 20/40, 24/42). The planner's mixture
weakness is measured on s2 only (lit-bench, set B), and E-39's "the network helps on mixtures"
is from set B; on set C as a whole it tied. Split E-36 and E-39's set C records by fluid kind.
**Closed (E-41): the planner is weaker on mixtures (the search gains 19% there, 14% on
dilutions), but the network does not help there:** the flat prior is ahead at 10, 60 and 900 s.
On dilutions the network is faster at 10 s (0.887 vs 0.913).

**Q-118 What time limit per NFSP solve?** · **Closed** (2026-10-31, benchmarking session;
user: 600 s per solve on the workstation → L-8)
NFSP's ILP is NP-hard and HiGHS is slower than the paper's CPLEX: at 60 s per solve, 3 of the 20
val_s3 dilutions are not solved (L-8). A longer limit on the workstation, or report "not solved
in T s" as a reason the method declines.

**Q-117 Does our e-MRCM reproduce the paper's Table III?** · **Closed** (2026-10-31, benchmarking
session; user: label it "our reading" and move on → L-7)
Our reading reproduces the worked example (Fig. 11(c), cost 28; L-6). Table III averages 50
random sets per (reactants N 2-5, targets 2-5) at P = 1/512; e-MRCM saves 0-8% of reactant cost
over MRCM there. Our MRCM search runs out of budget on 4-5 reactants at 1/512, where the paper
narrows it (Eq. 11). Until it reproduces, e-MRCM results stay "our reading".
*2026-10-31 (L-7):* our reading of Eq. 11 matches every drawn tree but leaves most 4-reactant
targets with no tree; on N 2-3 mix counts are close, costs and e-MRCM's gain at N 2 are not.

**Q-119 Does training on dead ends from its own games teach the value head to judge full-size
problems?** · **Closed → E-43: no** (D-47; user, 2026-11-01)
E-42: the head is blind to dead ends, and the practice search cannot supply them. Round 4 labels
every position of the no-planner search's own games (planner cost, or the failure penalty past
the point of no return) and re-tests with D-45's bar plus a cliff check.
*2026-11-01 (E-43):* bar not met (23 below, 50 unfinished; cliff 1.03). The head now scores
hopeless positions as dearer on average (1,361 vs 1,197) but not the move into one. Candidate
causes left: dead ends are a small share of the value data, and the value head reads only the
global token (Q-111).

**Q-144 How do we count the planner runs' time (E-71)?** · **Closed → D-83** (moot: the runs are baselines)
(2026-11-10) Today the 4 runs are counted one after another before the search (F-18), so
97 B1 pairs have no plan by 900 s. Re-timed from the B1 records: side by side, 0 by 900 s and
8 by 60 s (was 397), costs within 1%. Options: parallel (4 cores, search after the slowest)
or all5 (5 cores, search from the start). The user's call; it changes how B1/B2 report time.

**Q-143 Can the search drop the 4 planner runs (E-68)?** · Closed → E-70
(2026-11-09) The search alone loses to the runs on 8-27 of 100 s4 / s5 / held-out problems
(never on s1-s3); target order and recipe lookahead win. Trial v3 (D-73): the planner's next
moves as jumps in the search, besides single actions; bar in D-73.

*2026-11-10 (E-70):* no. v3 fails both of D-73's bars (dearer than the runs on 25 of 242, 10.3%; search alone / v1's method 1.054 [1.024, 1.088]); against A, jumps cut no losses (25 vs 26) and slow the search (N 4-5 leaves 114 vs 7,183). The 4 runs stay.

**Q-142 Our method on 4-5-fluid mixtures at 1/512 (E-66)?** · Closed → E-74
(2026-11-09) On e-MRCM's protocol our method is 5.4-9.3x the bound at N 4-5 (1.0-1.3 at N 2,
1.7 at N 3), and DFMM beats it on 660 of the 2,046 problems DFMM accepts. Is the bound loose
there, or are our plans poor? First step: the losses to DFMM and ours/bound by N-T from the
stored records (no rerun).
*2026-11-09 (E-67):* both. DFMM is also 5.4-6.3x the bound (loose bound), but at N 4-5 the
search adds almost nothing over the planner (at N 3 it cuts 4.67 to 1.67), and DFMM beats us
on 307 + 353 single targets. Next: is the search stopped by time, its caps, or few leaves?
Same day: few leaves. At the time cap it has finished 105 (N4-T1) and 28 (N5-T1) leaves, against
1,779 on N3-T1; the greedy MRCM finisher takes ~9 s to 400+ s a leaf at N 4-5. A faster
finisher there would change method-v1: the user's call. User chose pilot A (D-72): finisher by
speed, tested on the new `val_emrcm_v1` and stages 3-5 val.
*2026-11-10 (E-69):* pilot A passes at N 4-5 (A / v1 0.890 [0.866, 0.913], 0 losses; DFMM losses 41 → 23 of 60) but fails on s5 (1.036 [1.005, 1.080]) and is 26% dearer on N3: the 2 s leaf limit also fires where MRCM's finish is fast on average (one slow finish is enough). Next: a switch rule that separates the two (user's call).
*2026-11-11 (E-74):* closed. A2 failed like A (E-72); one finisher per problem by MRCM's average time (A3, D-75) passes: N 4-5 0.927 of v1, DFMM losses 41 → 30 of 60, N3 / s3 / s4 at or below v1, s5 1.017 (CI touches 1, one problem). A3 is method-v2.

**Q-141 Which unbuilt methods do we build, in what order?** · Closed → L-10 to L-18
(2026-11-08) The audit (L-9, `notes/lit_bench/coverage_audit.md`) finds 13 methods in the
folder with no implementation. Suggested: MTWM, STWM, robust split-less (MEDA, our home
ground); then MTMD, DDMT (1:1 with demand and storage, B4); then TVODA, WSPM, Dong, Fukui.
User (2026-11-08): "build all one by one". Done: STWM and MTWM (L-10), robust split-less
(L-11), MTCS/MTR/MTMD (L-12), MTC/DDMT (L-13), TVODA (L-14), WSPM (L-15), Dong (L-16),
Fukui (L-17), SIMOP (L-18). Closed 2026-11-09: every method in the folder that sets a sample-
preparation problem of ours is built (RASS stays out: impure stocks). The 1:1 baselines the
papers cite (REMIA, DMRW, IDMA, GORMA, BS) are not on disk.

**Q-140 Our method dearer than our own planner on held-out and s4 (E-64)?** · Closed → F-18
(2026-11-08) B1 at 900 s: dearer on 27 of 100 held-out and 17 of 100 s4 (fluid). The search
never sees the best planner's plan (its leaves use the greedy pass), and `bench.py` reports the
search alone, while the frozen method (D-67 rule 1) and every earlier experiment take the
cheaper of the planner and the search. Fix: report that, with the planner's time on the
clock, from the stored records (no rerun). Done 2026-11-09 (user: "proceed"), F-18.

**Q-139 Headline time budget for our method?** · **Both run (user, 2026-11-07); headline: Tom**
(2026-11-07) Most s3-s5 searches use the whole 900 s (E-63); the published methods run in
milliseconds. The budget is fixed before the test sets run.

**Q-138 Does any published method still beat our method?** · **Closed → E-62: on 5 of 167**
(user, 2026-11-07; closed 2026-11-07: the new planner closes 108, the search 54 of the 59 left;
left FacDA 3, NFSP 1, DFMM 1, two by ~1.8x; an experiment, Q-125 stays open)
E-61 fixed the method (search over the greedy MRCM pass); the published comparisons predate it.

**Q-137 Does the search need the planner's lookahead?** · **Closed → E-61: no**
(user, 2026-11-07; closed 2026-11-07: greedy MRCM finishes 0.900 of the new planner, below on
79 of 99, vs 0.916 / 72 with lookahead; an experiment, Q-125 stays open)
E-60: search over the planner with MRCM's tree and lookahead is 0.916 of the new planner. With
MRCM's tree and greedy recipes (2.5x faster per finish): within 0.01 → no chooser needed.

**Q-136 Does a stronger finisher make the search add more?** · **Closed → E-60: yes**
(user, 2026-11-06; closed 2026-11-07: mean 0.916 of the new planner vs 0.963 with plain
finishes, below on 72 vs 54 of 99; an experiment, Q-125 stays open)
E-59: 3.7% below the new planner with plain finishes. With the new planner at the leaves (15x
slower per finish): at least 0.02 lower mean ratio and below on more than 54 → it adds more.

**Q-135 Does the search still beat the stronger planner?** · **Closed → E-59: yes, by far
less** (user, 2026-11-06; closed 2026-11-06: below on 54 of 99, mean 0.963 (was 0.828 against
the old planner); the new planner alone is 13% cheaper; an experiment, Q-125 stays open)
E-36/E-39: the search was 16% below the best planner on set C. E-58's planner is about 12%
cheaper on its own. Still below it on >= 1/3 of C → the search earns its place; else the
planner's greedy choices were most of what it fixed.

**Q-134 Does the choice among recipes matter?** · **Closed → E-58: yes** (user, 2026-11-06;
closed 2026-11-06: lookahead over 3 recipes with MRCM's tree is dearer than the plain pass on
0 of 242, 12.1% cheaper on average, fixes all 17 losses; median 1.5 s vs 0.1 s; an experiment,
Q-125 stays open)
E-57: with MRCM's tree the pass is 11% cheaper but dearer on 17 of 242, all many-target, from
taking the cheapest recipe per delivery. Lookahead over each group's 3 cheapest recipes: if it
removes the losses (dearer on <= 12), recipe choice matters and a faster chooser is next.

**Q-133 Can our planner take MRCM's strength without losing its generality?** · **Closed →
E-57: yes, as a separate variant** (user, 2026-11-06; closed 2026-11-06: cheaper on 82 of 162
s3-s5 + held-out, 10.7% on average, but dearer on 17 of 242 (bar 5%), all on many targets;
MRCM's and e-MRCM's wins go to 0; FacDA 7, DFMM 9, NFSP 4 left; Q-125 stays open)
Published methods beat our planner on single-target mixtures (MRCM) and on 13 of 122
full-size problems (e-MRCM, NFSP). Add MRCM's tree as a fifth recipe; gain if cheaper on >= 1/4
of s3-s5, generality kept if dearer on <= 5% of the val sets.

**Q-132 Does the search improve most published heuristics put at its leaves?** · **Closed →
E-56: no** (user, 2026-11-06; closed 2026-11-06: improves DFM (5 of 13), only weakly FacDA 2,
Generic 3, DFMM 4; with MRCM 2 of 5 methods; fixed-recipe methods leave the search little to
gain; the search over our planner is below each on 6-11 of 13; an experiment, Q-125 stays open)
E-55: with MRCM finishing its leaves the search is below MRCM on 7 of 13. A claim that search
improves the heuristic it searches over needs most published methods, not one. DFM, FacDA,
Generic and DFMM as finishers, each on its 13 best problems; improved if below on >= 1/3;
most if >= 3 of 4.

**Q-131 On bigger problems, is the planner finish too slow to search with?** ·
**Closed → E-54: slow, but no room for the network** (user, 2026-11-04; closed 2026-11-04: step 1
E-53, one finish takes a median 25.6 s at 40 targets, 5.0 s at 20, 2.1 s on s5; step 2 E-54, at
60 s net 0.974 vs flat prior 0.971 of the planner, no arm passes D-43, the network alone finishes
1 of 10)
A network costs the same at any size; a planner finish grows with the problem. On set D one
finish took about 1 s and the network still added nothing (E-51). Time one finish on s5 and on
probes with 20 and 40 targets; unaffordable if the median is >= 10 s, then race the network.

**Q-130 Under the literature's other goals, does the search over the planner fall short?** ·
**Closed → E-52: no** (user, 2026-11-03; closed 2026-11-04: steps 0.3% mean gap, 1.3% of problems
> 2% above after the search; waste 2.1%, 2.2%; the planner alone misses 9.2% and 18.9%)
E-51: where planner finishes aim at the right goal, the search fixes the planner and the network
adds nothing. The literature also optimises steps (mixes) and waste first. On E2's small problems,
per goal: the planner's gap to the optimum, and what is left after the flat-prior search; room
if >= 1/4 of proved problems stay > 2% above, or the mean gap >= 5%.

**Q-129 Does the network guide the search where our planner is weak, at full size?** ·
**Closed → E-51: no** (user, 2026-11-03; closed 2026-11-03: on the 13 s3-s5 problems where
e-MRCM or NFSP beats our planner, net 0.785 / 0.754 vs flat prior 0.790 / 0.755 at 10 / 60 s;
the search is at or below the published methods on 11 of 13)
The network helped the search only on s2 mixtures where MRCM beats our planner (set B, E-39);
set C was never chosen as "planner weak". Set D: s3-s5 problems where e-MRCM or NFSP beats our
planner; net vs flat prior, D-43's race rule.

**Q-128 Does the search improve a published planner put at its leaves?** · **Closed → E-55: yes**
(user, 2026-11-03; closed 2026-11-06: with MRCM at the leaves the search is below MRCM on 7 of
13 of set B, never dearer, 5.1% below on average; an experiment, Q-125 stays open)
The search is never dearer than the planner at its leaves (its first leaf is that planner's own
plan). With our sharing pass there it is cheaper on 85 of 99 (E-36). Put MRCM there instead, on
the 13 mixtures where MRCM beats our planner (set B): below MRCM on >= 5 of 13 → it improves MRCM.

**Q-127 Does the search build intermediate droplets the planner never makes?** · **Closed → E-78** (opened as plan
4.2, plan check after D-54; user, 2026-11-03)
The search beats the best planner on 85 of 99 full-size problems (E-36) and reaches proved optima
the planner misses, where the optimum builds two intermediates and blends them (E-17, E-33).
The search records keep costs, not plans, so which droplets it makes has never been looked at.
Save the plans on set A and part of C; list droplets the planner's plan never makes, and those
a later step (e.g. 4 moves on) reuses.
*2026-11-11 (D-76):* built as `scripts/novel_check.py` with method-v2 (A3): novel = made by
none of the 4 runs nor the finisher alone, reused = a later mix takes from it; reading fixed
in D-76. Run on coe9 on val s1-s5 v2 and `val_emrcm_v1`.
*2026-11-11 (E-78):* yes. Of 211 problems where the search beats the 4 runs and its finisher
alone, 192 (91%) use a novel reused intermediate, 123 of them shared by 2+ mixes; 2 of 98 ties.
Mean gain 19.7% with, 4.8% without. Caveat and causal follow-ups in E-78.

**Q-126 Can a value head rank sibling moves with the moves in view, or trained to rank?** ·
**Closed → E-50: closer, not enough** (user, 2026-11-03; closed 2026-11-03: the ranking loss
lifts it 0.38 → 0.49, reading the moves adds 0.03 more, 0.52 < 0.55; top2 0.68)
E-49: the head picks the planner's cheapest sibling 0.39 (bound 0.36). The head reads only the
global token, never the candidates or hints, and was always trained to hit the cost. Arms:
moves-reading, ranking loss, both, and the control; useful at >= 0.55.

**Q-125 Change the claim to search over a planner, with learning where it is weak?** · **Closed → D-105 (user, 2026-12-07).** The claim is tree search over our planner (method-v3) under demand and storage constraints; reused intermediates explain the savings. Nothing claims RL: RL and learned guidance get their own section on what was tried and why it failed. (Codex marked it closed 2026-12-06 with E-124; D-105 is the user's confirmation.)

Original question (2026-11-03, after E-49).
Six value-head attempts (E-40, E-43, E-45, E-46-E-49) show the head cannot replace the planner's
finish on s4-s5: the gap between sibling moves is ~1% of the cost, and neither the target, the
data nor the amount closes it. Search with planner finishes beats the best planner on 85 of 99
(E-36, 14% at equal time, E-37); the network helps as a guide on mixtures (E-39).

**Q-124 Is the value head held back by how much data it sees?** · **Closed → E-49: helps,
far too slowly** (2026-11-03; agreement with the planner's sibling choice 0.34 → 0.38 → 0.37 →
0.39 over 3k-100k; error 194 → 139, ~N^-0.10, vs a sibling gap of 7) (user, 2026-11-02)
After E-48 five value targets have failed on s4-s5, all noisy and from ~1,600 problems. With
clean labels (the planner finish) on 3k-100k positions, does the head's agreement with the
planner's sibling choice climb? Rises >= 0.05 per tripling → build bulk labels; < 0.02 overall →
not data.

**Q-123 Can the network learn where the planner's finish can be beaten?** · **Closed → E-48:
no** (user, 2026-11-02; held-out s4-s5: AUC 0.66 < 0.7, gain picks the best sibling 0.74 vs the
planner's 0.75; predicted gain 17 where the true gain is 65, 10 where there is none)
E-47: at 24% of s4-s5 positions the search finds a finish cheaper than the planner's, by ~65 (4x
the sibling gap). A head predicting that gain, on top of the planner finish, asks for a smaller
and sparser number than the whole cost. Bars in D-52: sibling picks 0.77 → >= 0.82, AUC >= 0.7,
then the search on set C.

**Q-122 Does the bound carry most of the cost, so the head can learn only the excess?** · **Closed
→ E-47** (user, 2026-11-02; about half on s4-s5, excess 340 of 777; projected head error on the
excess 62 vs sibling gap 16, still too coarse; the trained head picks the best sibling no more
often than the bound alone, 0.43 vs 0.46; on small problems the bound is within 2%)
E-46: the head cannot rank sibling moves because it predicts the whole cost (error ~142 vs gaps
~16). If the exact conservation bound accounts for most of that cost, the head predicts only the
excess and its error should shrink with it.

**Q-121 Is there anything for the network to do?** · **Closed → E-46** (user, 2026-11-01;
resolution check D-50: the prior has room, median 85 candidates, 10% tried; the head cannot
resolve siblings, gap 16 vs error 142; targets equal the planner's finish at the median position)
After E-45 every change of teacher has failed. Two guesses independent of the teacher: positions
have so few moves that the search tries them all (a prior cannot steer), and sibling moves
differ by less than the value head's error (it cannot rank them whatever it is taught).

**Q-120 Does training on the outcomes of its own no-planner play make the loop climb?** · **Closed
→ E-45: no, at this scale** (user, 2026-11-01; pilot D-49: turn 8 vs 0 on A+B+C3, 24 → 24 below,
23 → 24 unfinished; small problems slightly worse)
E-44: the network copies what it is shown, and it was shown the planner's view. The pilot trains
it, AlphaZero-style, on visit counts and own outcomes at the positions its no-planner search
played, small problems and s1-s3, and checks whether that search improves turn over turn.

**Q-111 Is the network itself what limits stages 4-5?** · **Closed → E-44: no** (parked 2026-10-29; reopened 2026-11-01 after E-43; the fit check: it fits s4-s5 and generalises, guide 0.84 → 0.78, judge pair order 0.73 → 0.67)
Never questioned since E-16 (fixed by input features, not architecture). E-34: copy agreement on
the val sets falls to 47% / 46% on s4 / s5 (s1-s3 68-79%). Three explanations fit: too little
s4-s5 data (round 1 had no stage 3-5 draws), an inconsistent teacher, or a network that cannot
represent them (3 layers of width 128; the value head reads only the global token). Check after
round 2: per-stage agreement and value error on the training problems against validation. Low
on training too → architecture (deeper, or a value head attending over the tokens); high on
training only → data or generalisation.

**Q-72 Self-imitation if cost stalls near the teacher?** · **Open → plan 4.3**

**Q-73 Are the results stable across seeds?** · **Open → plan 5.1**
Every run so far uses one seed (the pilots used 2).

**Q-74 Can the agent learn a single mixture problem when it doesn't have to generalise?** ·
Parked (E-14 open item)
The warm start answered the bigger question first.

## I. Stage 2 failures

**Q-75 Why does s2 decay after imitation ends?** · Partly closed (experiment, E-23–E-27)
The 6 failures are exactly the 6 longest mixture plans (23–41 teacher steps). They hoard
droplets and dither until the step limit. The root cause is Q-78.

**Q-76 Do the failures loop, hit dead ends, or run out of steps?** · Closed (experiment, E-24)
They run out of steps while hoarding (10–25 droplets, mean p 0.31–0.64). The copy network
loops instead.

**Q-77 Did RL learn to avoid discarding, and is clutter the cause?** · Closed (experiment, E-25,
E-27)
RL unlearned discards (probability of the teacher's discard 0.85–0.96 → 0.00–0.04). But a
clean chip and twice the steps rescue 0 of 6. Hoarding is a symptom.

**Q-78 What is the root cause of the long-plan failures?** · **Open → plan 3.4, 3.5**
Narrowed by E-30: the right move is on the map, but in long episodes the agent drifts onto
unhinted mixes and doesn't come back. Next to test: whether training on s3–s5 (copy tests,
then PPO) keeps it on the map, and if not, search at decision time (4.2). The same failure appears on every untrained mixture cell of stages
3–5 (E-26).

**Q-79 Does s1 dominate the shared update once imitation stops?** · Parked (E-22 candidate
cause, never tested)
Stage 2 polish is parked (D-35).

## J. Stages 3–5

**Q-80 Does the stage 1–2 agent transfer zero-shot?** · Closed (experiment, E-26)
Single-target dilutions transfer at the teacher's cost: s3 32/40, s4 11/40, s5 16/42, held-out
20/40. Many-target mixtures: 0/32.

**Q-81 Can we copy the teacher on problems with identical droplets?** · Closed (fix, F-16,
SPEC 0.27)
Fixed with a uid map that matches moves by canonical key.

**Q-82 Can the network copy the best planner on s3, s4, s5?** · **Open → plan 3.4**
Pass bar: agreement ≥ 70% and greedy success ≥ 60%.

**Q-83 Does warm start + PPO pass on s1–s3, s1–s4, s1–s5?** · **Open → plan 3.5**
Pass bar: ≥ 90% on s3, ≥ 80% on s4–s5, median cost within 5% of the best planner.

**Q-84 Can stage 4–5 demonstrations from the best planner be made fast enough?** · **Open →
plan 3.4**
The best planner is up to ~15× slower than the plain pass, and demonstrations are made once in
one process. They need generating in parallel or caching.

**Q-85 Is the `share` failure penalty affordable on s4 (~2 s per failed episode)?** · Parked
(D-35)
The plain pass is kept for the penalty. Revisit if stage 4 training is slow.

## K. Training regime and curriculum

**Q-86 Does the regime matter while nothing is learned?** · Closed (experiment, E-9, E-10)
No. All three plateaued on the same walls (s2 0%).

**Q-87 Which regime: sequential, expanding or mixed?** · **Open → plan 3.6** (regime pilot 3)
Expanding was best in pilot 2 and is the stand-in until then.

**Q-88 What's the curriculum?** · **Open → plan 3.6** (the user designs it before pilot 3)

**Q-89 An automatic difficulty ladder?** · Closed (decision, 2026-10-16, D-21)
Rejected. Stages are a diagnostic, not the goal.

**Q-90 How are regimes judged and stages promoted?** · Closed (decision, D-21, D-28)
The rule was fixed before running. Promotion happens on validation success, or is forced and
logged.

## L. Literature and baselines

**Q-91 Do robust-aliquot (Poddar 2020), Dong 2024 or e-MRCM narrow the claim?** · **Open →
plan 6.1**
Partial: the unmerged `paper-checks` branch reads the first two as MEDA multi-target dilution
with no demand or storage. e-MRCM is still unread.

**Q-92 Is e-MRCM an RL method?** · Closed (literature, L-3)
No, it's a greedy heuristic.

**Q-93 Can we compare with baselines that use n-input mixes?** · Closed (by construction, D-29)
Yes: a chain of 2-input mixes, n − 2 extra mixes, no extra waste.

**Q-94 Can published methods be rebuilt from memory?** · Closed (rule, SPEC 10.4)
No. Only from the paper.

## M. Platform and supervisor

**Q-95 What are the real platform's M, mixer footprint, reservoir count and cost weights, and
can the router serve as a cost oracle?** · **Open → supervisor** (§8 of the paper log)

**Q-96 Do the generalisation claims hold on unseen sizes and constraints?** · **Open → plan
5.2, 6.4**

**Q-145 Do the savings from shared intermediates survive execution?** · **Closed (experiment) → E-89, E-92** (D-84, 2026-11-12) Our method wins by making intermediates no heuristic makes and sharing
them (E-78, E-80). Shared droplets wait longer on the chip (storage, obstacles) and feed
detector queues. The M10 scheduler measures makespan and storage x duration for our plans
against the planner's and the published methods'. If sharing costs time, 8.5 makes the search
see it. *Schedule half answered 2026-11-14 (E-89): no time cost on many targets (0.936 x no
sharing; level with published methods); 6-12% slower than published methods on s1-s2. Storage
x time 1.3-3.9x: the routing half stays open → plan 8.4.* *Routing half answered 2026-11-15
(E-92): on the grid sharing costs no feasibility or chip size and stays faster than not sharing
(0.918); against published methods our plans run 5-14% longer for less fluid. 8.5 is the
user's call.*

**Q-150 How much of the grid run time do routing conflicts cost?** · **Open → plan 8.6 step 1**
(D-89, 2026-11-15) Real runs take 2.4-2.7x the no-travel schedule (E-92). The same plan run with
`FreeRouter` (shortest paths, no conflicts, same placer and order) separates what a better
router could save from travel and placement no router removes. Reading in D-89 (< 10%: not a
makespan result; >= 25%: it is). *Pilots 2026-11-15 (E-93): small plans 0.4% at u5; big plans (8+ targets) 1.5% on 60 x 60
at u5, 15% (up to 40%) on 30 x 30 at u1; distance is the largest part everywhere.* *With shape speeds (E-94, D-90): runs 1.4-1.6x
longer, gap 1.8% on 60 x 60 u5, 6.5% on 30 x 30 u5, 15% on 30 x 30 u1.*

**Q-151 Module-based, routing-based or hybrid synthesis?** · **Open → Q-152** (D-89,
2026-11-15) The user finds routing-based more interesting (no blocked areas); the doc's default
is a module-based harness first, hybrid end state. The router work (D-89 steps 2-6) is needed
for every choice.

**Q-165 Does a larger MRCM budget pay inside the search?** · **Closed (E-119)** (E-118,
2026-11-22) In the planner alone the MRCM tree's budget does not saturate: 4x is 5.6% cheaper,
16x 8.3% (mixtures 20%), at 2.5x / 8.5x the time on mixtures. Blend partners past 4 gain under
0.8%. As with chain depth (E-115), read inside the search at equal time: `ablation.py
runs=leaf_mrcm_budget4x,leaf_mrcm_budget16x,leaf_blend2,leaf_blend8`. **Closed (E-119,
2026-11-23):** at 900 s 4x 1.003 and 16x 0.991, level (s3 3.4% cheaper at both); blend 2 dearer
on s4-s5, 8 level. Both numbers kept.

**Q-164 Why does each planner recipe exist?** · **Closed (E-114)** (user, 2026-11-20) The
recipes answer "how can this droplet be made from what is on the chip": 0 mixes (direct), 1 mix
(one mix), up to d mixes stacking leftovers (chain), or from pure fluids only (split tree, MRCM
tree: the only recipes that can always make a target). Direct and one mix are argued. The chain
and the two trees need numbers: (#8) per delivery group, which recipe wins, how often it is
legal, and its saving over the next best recipe (`justify_planner.py recipes=1`); (#9) each
taken out of the planner (`drop_*`, both bases) and of the whole method (`leaf_chain1` = no
chain, `leaf_drop_tree`, `leaf_drop_mrcm`; group J7r). **Planner half (E-113, 2026-11-21):**
removing the chain costs 12.9% (plain) / 3.0% (MRCM base), the split tree 19.1% / 8.7%, MRCM
20.9%; direct is never legal and one mix always ties a chain (both 1.000). Open until the search
half (J7r) is read. **Closed (E-114, 2026-11-21):** inside the method, no chain costs 6.1%,
no MRCM 13.4%, and without the split tree 77 of 110 problems get no plan at all.

**Q-163 Do chain depth 4 and more target orders make method-v3 cheaper?** · **Closed (E-111,
E-115): depth 3 kept (user, 2026-11-21); 4 orders justified as a time trade (E-111)** (E-109, 2026-11-20) In the planner alone chain depth 4 is 4.8% cheaper than 3 (10x
the time) and the best of 36 orders 4.2% cheaper than the 4 rules on > 4 targets, so neither
number is at its saturation point. The search may make up both (it tries other moves); check
with method-v3 at its leaves: `ablation.py runs=v3,leaf_chain4` and more orders.

**Q-162 Which noise band reads J2-J7?** · **Open, waiting on the user** (E-106, 2026-11-19)
D-98 fixed the band as the largest gap of all of J1's other runs. The seed runs turned out to
measure a design choice (tie order, ~3%), not noise, and push the band to 6.3% on s1-s2 and
emrcm, where any later setting within 6% would read level. The repeats alone give 0-0.2%.

**Q-160 How much do method-v3's results vary between identical runs?** · **Closed (experiment,
E-106)** Identical runs differ by at most 0.2% (s1-s3 identical); random tie-breaking is 2.9-3.4%
dearer overall, so the candidate order is part of the method. Asked 2026-11-18 (D-98). The search has no random seed, but its deadline is CPU time, and ties
go in candidate order. Three repeats and two tie-break seeds on the dev subset give the noise
band every other sweep is read against.

**Q-159 Is the s4-s5 depth limit a property of the method or of 256 sims?** · **Closed
(experiment, E-110, 2026-11-20):** depth falls as sims per move rise (s4-s5 median 12 moves at
32 sims, 5 at 256, 0 at 2048), but fewer sims are dearer (s4-s5 1.7-2.3%), so the shallow tree
is the right trade at 900 s. · Was: **Open → plan
6.9, J2** (D-98, 2026-11-18) E-81: on s4-s5 the tree commits only 0-2 moves, since each leaf
needs a long finish and every move takes 256 simulations. Fewer sims per move may go deeper in
the same 900 s. J2 sweeps sims x C_PUCT and records depth.

**Q-158 Is every choice in method-v3 justified?** · **Open → plan 6.9** (D-98, 2026-11-18)
`notes/justification_audit.md` lists 62 decisions; 17 have never been measured and 18 only
partly. Runs J0-J9 close them.

**Q-161 Do NFSP, MTWM and SIMOP hold up on their own experiments?** · **Decided: not built
(D-100)** (2026-11-18, coverage check after D-99) On B1 these three are level with us under their
own goal (E-91: NFSP fluid 1.009, MTWM waste 0.893 with median 1.000, SIMOP waste 0.663 with
median 0.500), and all three are exact solvers on their own models. None of their own papers'
experiments is a set: NFSP's many-target 1:1 dilutions (its Table II; D-71 left it out as the
protocol is incomplete, B3 has single targets only, fluid goal), MTWM's random mixtures (2-5
targets, 3-7 reagents, M = 5, Figs. 12-14) and Table 2 (M = 7), SIMOP's single dyadic targets
under its waste-first goal (B3 ran fluid only). The other 13 published methods are beaten
clearly on B1-B2 (ratios 0.42-0.90), DFM, FacDA, Generic and e-MRCM on their own protocols too;
Dong only ties (one mix per droplet) and cannot be cheaper; MTDA is covered (D-99).

**Q-157 Does our method beat MTDA?** · **Closed → E-107, E-108 (2026-11-19): yes**, 0 losses in 2,058 problems; on its own protocol 553 / 11 / 0, 0.692. On the paper's N-segment mix count MTDA has fewer mixes at N >= 3 with 20+ targets; we keep far less waste and sample. Was: Open → plan 6.8 (D-97, 2026-11-18) MTDA (Kamal
et al., TODAES 2020) is a flow-based multi-target dilution method from Sudip Roy's group, built
as our reading (L-23). Check: added to the final B1-B3 records (`bench.py add=`), and B2(c) on
its own protocol (`test_mtda_v2`, steps goal); bar in D-97.

**Q-156 Does the sharing pass need all 4 target orders?** · **Open → plan 6.7** (D-96,
2026-11-17) The pass runs once per distinct target order and the search calls it at every
leaf; if 1-2 orders almost always give the cheapest finish, the finisher is up to ~3x faster on
multi-target problems (s1-s3 have one order already), so the search reaches more leaves where
it is short of time. Also: `finish_from` reruns orders that become equal mid-plan. Check:
`scripts/order_check.py` on val s4, s5, `val_emrcm_v1`; bar in D-96.

**Q-155 Which degradation model does the routing gym use?** · **Closed (decision) → D-102**
*(2026-12-04: Elfar et al. TCAD 2022, as below; baseline A* replanning.)*
(D-95, 2026-11-17) Degradation is where RL routers beat the offline router in the literature
(L-20 A). Candidate: Elfar et al., TCAD 41(8) 2022, fitted on fabricated PCB prototypes (force
tau^(2n/c) per actuation count n, move success = mean force over the frontier set, b-bit health
sensing). Alternative: Liang et al. ICML 2021, tau^floor(n/50). The user named a paper that
"models degradation correctly"; which one is to confirm. Baseline: A* that replans after a
failed move.

**Q-154 Do the published methods make the search's novel intermediates?** · **Closed →
E-100** (D-94, 2026-11-17) Asked for the doc to Tom: E-78 checked novelty against our own
planners only. 3493 of 4352 novel intermediates in the B1 wins (80%) appear in no published
plan, whole or per target; 904 of 1012 wins (89%) keep one. Short of the 90% bar; the matches
are mostly single-target methods run on one target alone.

**Q-153 May a droplet split into many pieces on the way, and at what cost?** · **Closed
(decision) → D-102** *(2026-12-04: option B only, 2 -> 1 + 1 as published.)* (E-97, 2026-11-16) Splitting is most of the headroom of shape actions (28% of run time
on 60 x 60 u5, an optimistic bound). The exact papers only split a size-2 droplet into two 1 x 1
(1 unit, pieces >= 1-2 cells apart); splitting a 9-unit droplet into nine pieces, and the
pieces' spacing, are not in the literature (L-21). *E-99 (2026-11-17): on the Dijkstra paper's
five chips, even the published 2 -> 1 + 1 split makes routes 20-50% faster (8, 7, 9, 10, 15
units vs 10, 11, 14, 16, 24 without).*

**Q-152 Is there a MEDA model of mixing during transport?** · **Open → literature,
supervisor** (D-89, 2026-11-15) Routing-based synthesis needs mix progress per move; only Paik's
DMFB table is known (doc §5). Without it, mixing stays in modules.

**Q-149 How far does a droplet travel during one mix, and how big is a mixer?** · **Open →
literature, supervisor; 8.4 sweeps it** (D-88, 2026-11-14) On the grid, run time is travel plus
operations, so what matters is their ratio: cells a droplet moves during one mix. Literature
(L-19) spans ~3 (Li 2017's 2 s mix) to ~60 (Kundu 2025's assumption); default 15, swept 3 / 15 /
60. Mixers from Kundu 2025's library (3 x 3 up to 4 units, 4 x 4 up to 8); nothing published
above 8 units (our sets reach 10).

**Q-147 Is list scheduling close enough to the optimal schedule?** · **Open → plan 8.2**
(D-85, 2026-11-12) Bar: the better of critical-path and plan-order priority averages <= 1.05 x
the ILP optimum and is within 10% on >= 90% of plans. E-83 saw critical path lose to plan order
on 2 of 6 s3 plans.

**Q-146 What are realistic MEDA durations, mixer and detector counts?** · **Open → literature,
supervisor** (D-84) SPEC 14.2 uses placeholders (dispense 1, mix 2, detect 4, changeover 2
ticks; 4 mixers, 2 detectors). Plan 8.3 repeats its measurements over a grid of them.

## N. Early rungs and checks

**Q-97 Can tabular Q solve tiny problems?** · Closed (experiment, E-2, D-7)
It solves 9 of 10 at the optimum and breaks at M = 8. It's kept as a canary, not as a method.

**Q-98 Did the prototype agent really beat the oracle?** · Closed (bug, F-1)
No. A dead end ended the episode cheaply. Fixed by pricing dead ends.

**Q-99 Is reported throughput real?** · Closed (bug, F-8, E-12)
No, `sps` left out the update and overstated speed ~2×. Every phase is now timed.

## O. Sample preparation without the chip (Phase 9)

**Q-166 Does the storage limit change the plans?** · **Open → plan 9.5 (RE1, RE2)** (D-110,
2026-12-19) Narrower form of Q-31 for the post-review redesign. A greedy pilot (cloud copy,
2026-12-10, planner only, script lost) saw 23 of 82 costs change on val_s5 and
heldout_combo (20 lower, 3 higher; the planner is not monotone) and almost none on the S = 32
sets. RE1 repeats it for the planner and compares graphs; RE2 for the search at equal
simulations and equal CPU, to tell lost quality from an easier or harder search.
Planner part answered 2026-12-20 (E-129): the graph changes on 26 of 282 problems (15 of 21
with S <= 5, 3 of 40 at S = 32); 23 cheaper, 3 dearer; summed cost 0.908 on val_s5, 0.965 on
heldout_combo. Without the limit the plans share more and need about one more droplet of
storage. The search part (RE2) is on the workstation.

**Q-167 Can chip-free optima be certified?** · **Closed (experiment), E-128, E-130** (D-110,
2026-12-19) More room means more states: on 7/100 at M = 5 exact search proves 81 at S = 2 in
about 5 s but times out at S >= 3 (incumbent 216, root bound 67). Plan: incumbent seeded with
the cheapest known plan, step left out of the key, timeouts reported with (U - L) / L.
Partly answered 2026-12-19 (E-128): all 10 `tiny_exact_v1` problems certified chip-free, same
optima (storage never bound there); 7/100 certified at 81 in 29 s once seeded with the
storage-2 optimum. The small validation problems (RE4 on e2) remain.
Answer 2026-12-20 (E-130): on e2, 179 of 220 certified chip-free in 60 s, every one equal to
the proved optimum under the limits; the 41 timeouts have (U - L) / L of 0.44% median, 3.3%
mean, 39.7% at most, mostly in tight-storage many-target cells. Our method's own gaps come
with RE4's search part (workstation, plan 9.5).

**Q-168 Which limit causes the limits-vs-free differences: storage S or the step limit?** ·
**Open, no step** (D-113, 2026-12-20) RE1 and RE2 drop both limits at once, so a change can
come from either. The teammate's review proposes a control on the same tight cases: both
limits, S relaxed only, steps relaxed only, both relaxed, with M, costs, problems and budget
fixed. It changes the study, so it waits for agreement before it gets a plan step.
