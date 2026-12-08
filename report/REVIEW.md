# Review log

Claude's reviews of each drafted chapter, newest first. Each entry gives the date, the
chapter, what was checked (against which evidence), what was changed and why, and anything
left for the user.

| Date | Chapter | Status |
|---|---|---|
| 2026-12-08 | 1, 3, 5 | Implemented items 23–26, 28 and 31. Verified the recipe order against the planner and the learning results against the experiment records. Rendered 20 A4 pages with resolved references. |
| 2026-12-08 | 4, 5 | Applied approved items 15–19. Figure 5.1 shows B1 coverage. Verified the 20-page A4 PDF and resolved cross-references. |
| 2026-12-08 | 1, 2, 3 | Completed approved items 3, 8 and 9. Verified Figure 1.3, Table 2.2 and Algorithm 1 in the rendered 20-page report. |
| 2026-12-07 | Chapters 1, 2 and 5 | Codex incorporated all six approved additions. The rebuilt PDF has 20 A4 pages including references. |
| 2026-12-08 | 1, 3, 5, 6 | Items 23–26, 28, 31 checked; five fixes; 20 pages. |
| 2026-12-08 | All | Second revision list and items 15–19 checked; full read-through; continuity fixes; 20 pages. |
| 2026-12-08 | 0, 1, 3, front page | User's revision list as done by Codex: checked, two fixes; 19 pages. |
| 2026-12-08 | 1, 2, 3 | Codex built suggestions 3, 8, 9; checked, fixes below; 20 pages. |
| 2026-12-07 | 1, 2, 5 | Codex built suggestions 1–6; checked, fixes below; 20 pages. |
| 2026-12-07 | All | Codex full draft audited; fixes below; 21 pages. |
| 2026-12-07 | All | Skeleton set up; nothing drafted yet. |

## 2026-12-08: items 27, 29, 30 done directly by Claude (user: "proceed")

| File | Change | Why |
|---|---|---|
| 00_abstract | E-100 / E-80 sentences rewritten: "In 904 of the 1,012 test runs where search lowered the cost by making such a new droplet, at least one of those droplets appears in no published method's plan. On 46 of 59 selected development cases, a single such mix accounted for at least half of the saving." | Item 27: the old sentence was hard to parse; facts unchanged (E-100, E-80) |
| 00_abstract | Trimmed to 250 words (DAG sentence shortened, washing clause, verdict counts in brackets). | Word limit |
| 05_results | Deleted the width-16 beam-search sentence. | Item 29: the report never describes beam search |
| 06_conclusion | 6.2 opens with the limit itself (search decides only the first few operations on long plans); the nine cases follow as evidence. | Item 30 / D-107: no longer opens with "search lost to the planner" |

Items 27, 29, 30 closed this way; no Codex work needed. Build: 20 pages, no warnings.

## 2026-12-08: items 23–26, 28, 31 as built

### Checked
| Item | Done? | Notes |
|---|---|---|
| 23 contributions and outline | Yes | Four contributions; numbers match E-91 |
| 24 tiny example | Yes | Half then quarter strength from one sample unit: mass balance correct; saves one sample draw |
| 25 intuition-first 3.3 / 3.4 | Yes | 3.3 builds up direct → one mix → backward chain → trees, as in `share.py`; 3.4 opens with why, a game-search analogy, the loop in words, then PUCT |
| 26 less detail | Yes | MRCM switch, J_0 fallbacks, tie order, late-completion paragraph cut; step-count paragraph is one sentence |
| 28 learning as roles | Yes | Eight roles; checked 2 of 1,200 (E-11), 97.5 / 72.5 / 85 (E-22), 85 / 83 of 99 and 0.754 / 0.755 (E-36, E-51), 47 of 99 unfinished (E-36), 1 of 4 rounds and 8 AlphaZero rounds (E-34–E-45), 142 vs 16, 74 vs 75, 52 vs 55 (E-46–E-50), 28% (E-49), 99 of 147 (E-82) |
| 31 project history | Yes | Opening of 5.5 |
| Cost weights | Yes | 64 / 8 / 1 as geometric default and inputs; 65,536 explained, hedged "on the tested instances" |

### Changed
| File | Change | Why |
|---|---|---|
| 01_introduction | Motivation regains one sentence: each published method fixes some choices in advance; we wanted one method taking them all as inputs. | User's motivation request (generality) had dropped out of 1.1 |
| 01_introduction | Chip figure width .70 → .45; outline shortened. | Page fit (21 → 20) |
| 03_methodology | 3.4: "The planner's own plan is the first incumbent, so the answer is never worse than that plan"; "a cheaper finished plan scores higher". | D-107 framing had dropped; Q's direction was undefined |
| 05_results | "Guide search" row adds why: the planner completions, not the network, produced the gain. | Row gave a result without the reason (item 28) |
| 06_conclusion | Limitation: on e-MRCM's four- and five-fluid protocol our costs remain above that paper's printed aggregates (accounting differs). | Item 26 cut the only place this limitation was stated (E-96) |

Build: 20 pages, no warnings. Open: the chip figure is now small; drop it if a page is needed.

## 2026-12-08: second revision list, items 15–19, and a full read-through

### Checked
| Request | Done? | Notes |
|---|---|---|
| Abstract: two-stage premise (sample preparation, then high-level synthesis) | Yes | |
| Motivation: drop the worked example, motivate the gap | Yes | Example paragraph removed; gap paragraph added. "Parameters as inputs" sits in 1.2 |
| Objectives as a numbered list | Yes | |
| 3.1 rewritten without jargon | Yes | Plain-language input, mix rule, storage check; three-copies batch example correct |
| 3.3 improved | Yes | Quarter-strength example is arithmetically right (x_a = 1/2 for k = l = 1, buffer partner) |
| Item 15 coverage | Yes | Figure 5.1 bars equal the Pairs column of Table 5.2 for all 16 methods |
| Item 16 largest savings | Yes | DDMT 0.419 / 59, MTMD 0.475 / 103 (E-91), objectives named, 1:1 caveat present |
| Item 17 ties NFSP | Yes | 1.000 at 4–6, 1.053 at 8, B1 1.009 mixed (E-86, E-91) |
| Item 18 papers' problems | Yes | One sentence, source stated |
| Item 19 one engine | Yes | Ch 4.3, no "first" |

### Changed (continuity fixes)
| File | Change | Why |
|---|---|---|
| 03_methodology | 3.1 defines M ("at most M units") before using M = 2. | M was used undefined after the rewrite |
| 03_methodology | "reactant-cost tree (the MRCM tree of Figure 3.1)". | Text and figure used two names for one recipe |
| 03_methodology | New sentence naming the three slower planner variants (lookahead, 32 orders, MRCM + lookahead). | Ch 5 compares against "the best of four planner variants", which were never described |
| 04_platform | 4.2 introduces the names B1, B2a, B2b, B3 and the MTDA set. | Ch 5 used the names without definition |
| 05_results | Decision rule: "fixed before the final runs" (D-69); the 5% / 20% threshold sentence moved next to the rule. | It sat inside the NFSP paragraph |
| 05_results | Table 5.2 caption says the ratio is ours divided by theirs, below 1 favours us. | The direction of the ratio was never stated |
| 05_results | Figure 5.2 caption defines "default" as the frozen configuration. | Undefined axis label |
| 05_results | Table 5.4 caption notes that no instance of the multiple-target and held-out sets was certified. | The table silently skipped two sets |

Build: 20 pages, no warnings.

## 2026-12-08: review of the user's revision list (Codex's edits)

### Checked against the user's list
| Request | Done? | Notes |
|---|---|---|
| Date off the front page | Yes | |
| Abstract opens with MEDA and the prepare-once-then-execute context | Yes | Routing is named there as downstream synthesis, at the user's request; it overrides D-106 for this sentence only |
| Drop the 0.868–0.975 line | Yes | |
| Emphasise reused intermediates no other method makes | Yes | Scoped correctly to E-100 (904 of 1,012 wins) and E-80 (46 of 59); not claimed for the opening example, where MTMD also makes 1:2:1 (E-126) |
| Opening example compared with published methods | Yes | MTWM 178 vs 147, both 1 sample unit, 12 vs 8 reagent, 5 vs 8 mixes, waste 11 vs 8; 4 of 16 methods return a plan: all match E-126 |
| Figures 1.2 and 1.3 | Removed | Chip figure kept, caption shortened |
| Objective stresses the full combination and a general method | Yes | No "solved" claim; "12 of 16" matches E-91 |
| Objectives as a list | Yes | |
| 3.3 from first principles | Yes | Now derives the backward chain from conservation, then split tree and reactant-cost tree, then the choice rule. Checked against `share.py`: CHAIN_DEPTH 3, BLEND_PARTNERS 4, batch = M // v, direct and one-mix cases, prices by fluid kind (`CostWeights.scalar`) |

### Changed
| File | Change | Why |
|---|---|---|
| 00_abstract | "general planner" → "general method". | "Planner" names our standalone planner elsewhere; the method is search plus planner |
| 01_introduction | "Search first made" → "Early on, search made". | The 1:2:1 droplet is the second mix, not the first |
| notes/paper_log.md (E-126) | "The other 12" → "the other 10 of the 16, and MTDA". | Count error in Claude's entry |

Build: 19 pages, abstract 236 words, no warnings.

## 2026-12-08: review of suggestions 3, 8, 9 as built

### Checked and correct
- Mix-sequence figure (item 3): all eight mixes and the M2 unit counts (4, 4, 3, 3, 1, 0)
  match `SEARCH` in `paper/scripts/paired_plans.py`.
- Method table (item 8): labels, years and citations match the code docstrings in
  `src/meda/solvers/baselines/`; every objective matches `paper/tables/specialists.tex`.
- Algorithm box (item 9) matches `scripts/search_check.py` (`_pass`, `_descend`, `score`):
  plain-planner first plan, J_0 from the root finish, then the first plan, then 1; deadline
  checked before each simulation; value max(-1, 1 - J/J_0), -1 on failure; commit the
  most-visited move and keep its subtree.

### Changed

| File | Change | Why |
|---|---|---|
| 02_literature | WSPM's full name: "Droplet-size-aware, error-correcting sample preparation". | "Weighted sample-preparation method" is not its name (Li et al. 2017, TBioCAS) |
| 02_literature | Restored the citations in the condensed survey paragraph and pointed to the method table (`tab:methods`). | Codex's cut left the survey prose with no citations |
| 02_literature | Merged the last two gap sentences; dropped "the experiments compare learned and uniform preferences". | Page fit; the RL comparison is not the report's question (D-105) |
| 01_introduction | Restored a one-line takeaway after the example: the saving comes from the leftover volume. Tightened the objective paragraph. | The example lost its point; page fit |
| 03_methodology | Restored the opening of 3.4: the plain planner's plan exists before the search, which can only replace it with a cheaper one. | D-107 framing; Codex's cut removed it from the prose |

## 2026-12-07: review of suggestions 1–6 as built

### Checked and correct
- Paired-plans caption walk-through (M2 holds 4; M4 draws 1, M6 2, M7 1; M8 = 2 of M7 + 2 R)
  matches `SEARCH` in `paper/scripts/paired_plans.py`, which is replayed and validated.
- DMFB vs MEDA table: consistent with SPEC and the method chapter.
- Coverage table agrees with the paper's `tab:scope` (`paper/sections/related.tex`). KMS left
  out: fine.
- Benchmark table: E-85 (11 beaten, all 10 Dong cases tied), E-86, E-91, E-96, E-108.
- Optimum-gap table: E-91 (s1 6.0/37, s2 2.5/10, s3 0.4/14, s5 6.6/14), E-85 (1.6/86),
  B2b 12.7/65, B3 7.3/180. Stage names match s1–s5.
- RL table, all 12 rows: E-9/E-10 (40% / 0%), E-11, E-20 (hints), E-22, E-34/E-35/E-40/E-43,
  E-45 (8 rounds), E-46 (142 vs 16), E-48 (0.74 vs 0.75 on s4–s5), E-50 (52% < 55%),
  E-49 (3,000 → 100,000; 194 → 139; gap 7), E-82 (99 of 147), E-51 (0.754 / 0.755).

### Changed

| File | Change | Why |
|---|---|---|
| 05_results | Joint cases: "advantage remains uncertain" became "on par". | D-107; matches the abstract |
| 05_results | Removed the timeline figure. | The RL table now tells the same story in more detail; saved a page |
| 05_results | Section renamed "What we tried with learning, and why it failed". | D-105 |
| 05_results | Imitation row says what the hints are (fewest mixes from a candidate to an open target, SPEC 9.3). | "estimating the mixes remaining" was vague |

## 2026-12-07: audit of Codex's full draft

### Checked and correct

Every number in the draft was traced to its paper-log entry. All match:
- B1: E-91 (12 / 3 / 1; the 10% / 5% / 20% thresholds; NFSP 1.009; MTWM 0.893).
- B2a: E-85. B3: NFSP 441 solved. e-MRCM protocol: 0.802 over 863. MTDA: 553 / 11.
- Stage ratios and optimum gaps: E-91. Mechanism: E-78, E-80, E-100.
- Ablations: E-110 to E-119. Times: E-101, E-112.
- Learning: E-22, E-36, E-46, E-49, E-51, E-54, E-82. Finisher losses: E-81.
- Cost weights match `configs/costs`. The D-75 switch formula matches the code.
- Planner orders and eviction rule match `share.py`.
- The E-22 figure matches the E-22 table point by point.
- Build: no undefined references or citations, no overfull boxes.

### Changed

| File | Change | Why |
|---|---|---|
| 00_abstract | Added the 4,075 valid plans and the 0.868–0.975 range. Reframed search vs planner as "starts from our planner's plan, can only add to it". "Uncertain" became "on par". The RL sentence now says "negative result". Shortened the published-methods sentence. | D-105, D-107; sourcebook 3.2 |
| 01_introduction | The example now states the waste difference (32 → 8 units). | The cost gap 587 = 7·64 + 14·8 + 3 + 24 needs it |
| 01_introduction | Paired-plans caption: panel (a) is the planner's own output, not "reconstructed". | Re-ran `share_plan` on val_emrcm-0007: the same 8 mixes |
| 03_methodology | Added an objectives sentence (i)–(v). | The chapter title promises objectives |
| 03_methodology | Removed the stray `\label{sec:background}` after the first figure, the missing paragraph break before 3.3, and the partial-withdrawal example (4 lines). | Mechanics; page fit |
| 05_results | The timeline figure moved here from the Conclusion, next to the E-22 figure, and was compacted. | It belongs with the learning story |
| 06_conclusion | Now leads with the published methods and 4,075 plans. Added an RL negative-result paragraph. Future work lists five directions, routing last as one item. | D-105, D-106, D-107; sourcebook 9.2 |
| main.tex | References single-spaced in small type. Removed the stale `\nocite{*}` comment. | Page fit |

### Left for the user

- Page count: was 21; resolved later the same day (20 pages after suggestions 1–6).

## Suggested additions (implemented after approval)

All six suggestions below were approved and incorporated. Figure 1.2 uses the existing eight-step replay with an expanded walkthrough of the three withdrawals. Tables 2.1 and 2.2 cover chip operations and published methods. Tables 5.1, 5.4 and 5.5 cover the benchmarks, certified optima and learning experiments. Results now occupies five pages. The final PDF was rendered and checked for pagination, unresolved references and overflowing boxes.

| # | Addition | Where | Source | Status |
|---|---|---|---|---|
| 1 | **RL attempts table**: one row per attempt (what we tried, result, why it failed): PPO regime pilots from scratch (E-9, E-10), random-play diagnosis: exploration, not reward (E-11), imitation needs hint features (E-15, E-16, E-20, E-21), warm start (E-22), expert iteration rounds (E-34, E-35, E-40, E-43), AlphaZero loop (E-45), sibling ranking (E-46), gain and rank heads (E-48, E-50), data scaling (E-49), prior check (E-82), equal-time prior test (E-51). Makes the RL section the "complete detailed section" D-105 asks for. Recommended first. | Ch 5, learning section | Sourcebook 6.8; the 18-row table in `notes/report_sources/progress_2026-11-18.md` | approved 2026-12-07 |
| 2 | **Coverage table**: method × (unequal mixing, several fluids, several targets, repeated demand, storage limit). Shows the gap at a glance. | Ch 2, end | Sourcebook literature sections; `paper/` related-work table | approved 2026-12-07 |
| 3 | **Step-by-step figure of the 734 → 147 example**, one mix at a time (suits the supervisor). | Ch 1 or Ch 3 | E-78; `paper/scripts/paired_plans.py` (plans are replayed and validated there) | approved 2026-12-07; implemented in Figure 1.3 on 2026-12-08 |
| 4 | **Benchmark summary table**: B1, B2a, B2b, B3, MTDA with size, source, headline result. | Ch 5, start | E-85, E-86, E-91, E-96, E-107, E-108 | approved 2026-12-07 |
| 5 | **Optimum-gap table**, adding B2b and B3 gaps (12.7%, 7.3%) to the E-91 gaps. | Ch 5 | E-91 and the B2b / B3 entries in the sourcebook | approved 2026-12-07 |
| 6 | **DMFB vs MEDA table** (mix ratios, droplet sizes, splitting, storage). | Ch 2, start | Sourcebook background | approved 2026-12-07 |
| 7 | **NSUT front matter**: certificate, candidates' declaration, acknowledgement. NSUT reports usually require them. Front matter is unnumbered and may not count toward the page limit. User to confirm the department's format. | Before the contents | User | proposed |
| 8 | **Method-name table**: the 16 published methods with full name, year, citation and objective. The results tables use bare acronyms (NFSP, MTWM, SIMOP...). | Ch 2 or Ch 5 | `paper/tables/specialists.tex`, sourcebook 10 | approved 2026-12-08; implemented |
| 9 | **Algorithm box**: pseudo-code of search with planner completions (select, complete, score, back up, keep incumbent). `algorithm` packages are already loaded. Could replace the text-box figure at the start of Ch 3. | Ch 3.4 | Ch 3 text, D-79, D-83 | approved 2026-12-08; implemented |
| 10 | **One-iteration search figure**: a small tree showing one simulation: choose a mix, the planner finishes from there, the plan's cost is backed up. Suits the supervisor's visual style. | Ch 3.4 | E-78 example or a toy case | proposed |
| 11 | **Notation table**: F, M, S, k, l, t_j, ε_j, v_j, d_j, p_f, p_m, p_w, J, c, N, Q. | Ch 3.1 | Ch 3 | proposed |
| 12 | **Run-time paragraph or table**: the planner takes 0.1–2 s, the search 900 CPU seconds per problem. A reader will ask what the saving costs in time. | Ch 5 ablations | E-61, E-63, E-101 | proposed |
| 13 | **Anytime curve**: mean cost ratio to the planner against CPU time (0–900 s) per set, from the recorded incumbent timestamps. Shows how fast savings arrive. Needs a small script over the E-91 records, no new runs. | Ch 5.2 | E-91 records (trace of improved incumbents) | proposed |
| 14 | **Limitations paragraph**: weaker on four- and five-fluid mixtures than e-MRCM's reported aggregates, depth limit on long plans (E-81), time cost, simulated chip only. Now spread over Ch 5–6. | Ch 6 | E-81, E-96, D-106 | proposed |
| 15 | **Coverage headline**: published methods accept only part of the 605 B1 problems (pairs column of `tab:specialists`: Dong 9, DDMT 59, SIMOP 59 … Fukui 213); ours plans all 605, and every one of 4,075. Say it as one sentence plus a bar chart of problems accepted per method. | Ch 5.1 | E-91 (`paper/tables/specialists.tex`) | approved 2026-12-08; implemented |
| 16 | **Largest savings**: up to 58% cheaper than DDMT (0.419) and 53% than MTMD (0.475) on their own objectives. | Ch 5.1, abstract | E-91 | approved 2026-12-08; implemented |
| 17 | **Matches an optimal method on its home ground**: NFSP is provably optimal for 1:1 dilution; our general method, not built for 1:1, ties it (mean 1.000 at precisions 4–6 on 441 pairs, B3). | Ch 5.1 | E-86 | approved 2026-12-08; implemented |
| 18 | **Papers' own examples**: on the 132 problems from the published papers (B2a), lower cost than 11 methods, level with NFSP and Dong, never worse than our planner, and at the proved minimum step count on all 108 certified cases. | Ch 5.1 | E-85 | approved 2026-12-08 as one sentence only (see instructions); implemented |
| 19 | **One engine for 16 reimplemented methods**: every published method re-implemented and run under one exact simulator, every plan replay-validated. A contribution in itself (fair comparison; the first such common benchmark we know of: claim level (3), check before saying "first"). | Ch 4 | E-85, E-91, SPEC 10.4 | approved 2026-12-08 as a side contribution; implemented |
| 20 | **Prespecified decision rule**: verdict thresholds (paired bootstrap, 10% loss cap) were fixed before the final runs (D-69). One sentence: it shows the comparisons were not tuned after the fact. | Ch 5.1 | D-69 | proposed |
| 21 | **Sample saved in physical units**: total sample units saved against each published method over the shared problems. Intuitive for a biologist reader. Needs a short script over the E-91 records; no new runs. | Ch 5.1 | E-91 records | proposed |
| 22 | **Scale**: plans 40-target problems (E-53, E-54). "Larger than the papers' experiments" is level (3) until checked against their instance sizes. | Ch 5.4 | E-53, E-54 | proposed |
| 23 | **Contributions and outline** at the end of Ch 1: 3–4 numbered contributions (general method; search that finds new intermediates; one engine with 16 reimplemented methods, as a side contribution; RL negative result) and one line on what each chapter does. | Ch 1 | — | approved 2026-12-08; implemented |
| 24 | **Tiny worked example in the motivation** (3–4 lines, no figure): two dilutions that share one half-strength droplet, showing the saving and the storage cost. The reader currently meets no concrete example until Fig. 3.1. | Ch 1.1 | — | approved 2026-12-08 (keep it tiny); implemented |
| 25 | **MCTS in plain words before the formula** in 3.4: select, try one move, let the planner finish, score, pass the score back up; then the formula. Define "incumbent" (best plan so far) and "prior". Pair with item 10 (one-iteration figure). | Ch 3.4 | — | approved 2026-12-08 (see writing rule); implemented |
| 26 | **Move implementation details out of the main text**: the MRCM time-switch rule (20 max(n, 3) s), J_0 fallbacks, overlength completions, tie order, and the binary-merge / rotary-mix step-count paragraph in 5.1. Keep one plain sentence each, or an appendix. | Ch 3.4, 5.1 | D-75, F-19 | approved 2026-12-08; implemented |
| 27 | **One term for the key idea**: the report says "new intermediate", "composition absent from the reference plans", "novel" and "reused composition". Pick one ("new intermediate"), define it once in 3.4 or 5.3, and use it in the abstract too; the abstract's E-100 sentence is hard to parse. | Abstract, 5.3 | E-78, E-80, E-100 | done by Claude 2026-12-08 (reduced form) |
| 28 | **Lessons paragraph closing 5.5**: why learning failed in 3 lines: exploration (hundreds of legal moves, 6–12 right moves in a row), imitation needed hand-built hints, value errors 9–20 times the gap between the best moves (142 vs 16 in E-46; 139 vs 7 in E-49), more data helped too slowly. D-105 asks for "why it failed". | Ch 5.5 | E-11, E-20, E-46, E-49 | approved 2026-12-08, expanded (see instructions); implemented |
| 29 | **Beam search and run time**: the beam-search result in 5.4 appears with no method description; either one line in 3.4 or cut it. Add one sentence on time: planner seconds, search up to 900 s, which the prepare-once argument in the abstract makes acceptable. | Ch 5.4 | E-101, E-117 | done by Claude 2026-12-08 (reduced form) |
| 30 | **Limitations reframed**: 6.2 opens with cases where search lost to the planner (D-107 tension). Lead with the depth limit itself, then add the missing limits: e-MRCM four/five-fluid aggregates, B2b gap 12.7%, run time, simulation only. | Ch 6.2 | E-81, E-96 | done by Claude 2026-12-08 (reduced form) |
| 31 | **How the project evolved** (3–4 lines, intro or 5.5 opening): RL first, the exploration wall, imitation of our planner, then search over the planner. Gives the reader the story behind Table 5.5. | Ch 1 or 5.5 | sourcebook 4.2 | approved 2026-12-08; implemented |

### Instructions for Codex: items 15, 16, 17, 19 (approved 2026-12-08)

General: the report is at 19 pages; stay at 20 or fewer. Prefer one or two sentences in
existing paragraphs over new figures or sections. Every number keeps its log-ID comment. Lead
with published methods; never set the search against our own planner (D-107).

**15 Coverage.** Where: Ch 5.1, first paragraph after `tab:specialists`; one clause may go in
the abstract's results sentence. Content: each published method returned a plan on only part
of the 605 B1 problems (the Pairs column: from 9 for Dong to 213 for Fukui, i.e. at most about
35%), while our method planned all 605, and all 4,075 across the four benchmarks. Framing: say
"returned a plan on", not "accepts": a pair also needs both plans, and a few methods fail on
problems inside their scope. The reason is scope: most methods take two fluids, one delivery
per target or 1:1 mixing (link to the coverage table in Ch 2). A small bar chart (problems
planned per method, ours as the last bar at 605) is welcome only if it fits on the page;
otherwise the sentence is enough.

**16 Largest savings.** Where: Ch 5.1, same paragraph or right after the 12 / 3 / 1 verdict.
Content: the largest gaps are against DDMT (mean cost ratio 0.419 on its own objective,
steps-prioritized, 59 problems) and MTMD (0.475, waste-prioritized, 103 problems), i.e. about
58% and 53% lower on average. Framing: always name the objective; say "mean cost ratio" and
"on average", not "58% less fluid". Both are equal-volume (1:1) methods, so add half a
sentence: part of the gap comes from MEDA's unequal mixing, which they cannot use. Not in the
abstract.

**17 Ties an optimal method.** Where: Ch 5.1, the NFSP / B3 sentences. Content: NFSP is
provably optimal within 1:1 dilution; on the 1:1 benchmark (B3, 441 pairs) our general method,
not designed for 1:1, matched it (mean ratio 1.000 at precisions 4 to 6). Framing: keep the
honest limits in the same sentence: 1.053 at precision 8, and on B1 the NFSP comparison is
mixed (1.009). The message is generality: one method, configured with M = 2, reaches an optimal
specialist's cost on its home ground. This also supports the "general method" claim in 1.2.

**19 One engine for 16 methods (side contribution).** Where: Ch 4 (simulation platform), one
short paragraph; optionally one line in the Ch 6 conclusion. Not in the abstract or 1.2.
Content: we reimplemented the 16 published methods (and MTDA) from their papers and run all of
them, and ours, under the same exact simulator, which replays and validates every plan; the
B2a problems reproduce the papers' own experiments. Framing: present it as what makes the
comparison fair, a by-product of the main goal. Do not say "first"; we have not checked that.

**18 Papers' own problems (one sentence only, approved 2026-12-08).** Where: Ch 5.1, next to
the B2a row of `tab:suites`. Content and framing, close to: "On 132 problems taken from four
papers' printed examples and tables (125 from one dilution table~\cite{poddar2022generic}), the
method reached the proved minimum step count on all 108 certified cases." % E-85.
Say where the problems come from (the papers' PDFs; there was no released data), and do not
call them "the papers' own benchmarks" or imply breadth across many papers. Do not repeat the
11-of-16 B2a verdict here: it is already in `tab:suites`.

### Instructions for Codex: items 23–26, 28, 31 (approved 2026-12-08)

**Writing rule for the whole report (user, 2026-12-08).** Intuition and working first,
formulas last. For each method part, say what it does, why we expected it to work and how it
behaves, in plain words; give a formula only after that, as a compact statement of what was
already explained. A reader who skips every equation must still follow the report. This
applies most to Ch 3.

**Page budget.** The report is at 20 pages. These items add text, so cut as you go: item 26's
details, the late-completion paragraph in 5.4 (the 2,442 s runs; user: omit it), and anything
that repeats a table. If the report still exceeds 20 pages, stop and say by how much; do not
shrink fonts or margins.

**23 Contributions and outline.** End of Ch 1, after 1.2. A numbered list of 3–4
contributions: (1) a general method: all chip limits, fluids, targets, demands and costs are
inputs; (2) a tree search over our own planner that finds new intermediates no recipe asks
for; (3) a negative result: what reinforcement learning, imitation and expert iteration could
and could not do here; (4) side contribution: 16 published methods reimplemented and compared
in one exact simulator. Then one or two sentences on what each chapter does.

**24 Tiny example in the motivation (Ch 1.1).** At most four lines, no figure, small numbers
the user can explain from memory. Suggested: an assay needs one unit of a quarter-strength and
one unit of a half-strength dilution of a sample. Making each alone wastes fluid; making a
two-unit half-strength droplet, delivering one unit and mixing the other with one unit of
buffer gives both and keeps the leftover useful, but the leftover holds a storage slot until
it is used. Check every number by hand and in a comment (it must satisfy equation 3.1). Do not
reuse the 29:414:69 example.

**25 Ch 3.3 and 3.4 rewritten intuition-first.**
- *3.3 planner as a build-up of recipes, simplest first, in the order the code tries them
  (`share.py::_candidates`):* (1) a stored droplet already matches: deliver it; (2) one mix of
  two available sources makes it; (3) a backward chain of up to three mixes ends at something
  available (the quarter-strength example stays here); (4) a split tree builds it from pure
  fluids when nothing helps; (5) the MRCM tree saves expensive fluid by joining two
  sub-mixtures. Then: the planner prices each recipe by what it adds (fluid already in storage
  is paid for), picks the cheapest per delivery, and tries a few target orders. The reasoning
  to give: cheap and obvious recipes first, more expensive constructions only when needed;
  leftovers are an asset, so price only what is new. The formula for x_a goes at the end of
  the chain paragraph, or is dropped.
- *3.4 search, intuition before formula:* start from why: the planner is greedy, so it never
  makes a mix that no recipe asks for, even when that mix would pay off later. A tree search
  tries such moves and asks the planner to finish the plan from there, so each trial is a whole
  plan with a real cost. Analogy: like a chess or Go engine (AlphaZero), it looks a few moves
  ahead and judges each line by how the game ends; here the "end of the game" is the planner's
  finished plan and its cost. Then the loop in words: pick a promising move (balancing moves
  that scored well with moves tried rarely), let the planner finish, score the plan, pass the
  score back up, keep the best plan ever seen; after enough trials, commit one move and repeat.
  Define "incumbent" (best complete plan so far) and "prior" (how likely each move is thought
  to be good before trying it; ours treats every legal move as equally likely). The PUCT
  formula and Algorithm 1 come last, as the compact version. Pair with item 10 if space allows.

**26 Less implementation detail.** Cut or reduce to one plain sentence each: the MRCM time
switch (20 max(n, 3) s), the J_0 fallbacks, overlength completions, the tie order, and the
binary-merge / rotary-mix step-count paragraph in 5.1 (keep only: "mix counts are not directly
comparable for methods with multi-input mixers"). Delete the late-completion (2,442 s)
paragraph in 5.4. Keep the comments with log IDs.

**28 The learning section as a history of what we asked the network to do.** Rebuild 5.5 (and
shorten 3.5 to a pointer) around the roles the network was given, in the order we tried them.
For each role: the intuition (why we expected it to work), what happened (one number), and why
it failed. Source: sourcebook 6.8.1–6.8.4 and the log entries named there; every number with
its ID. Roles, in order:
1. *Policy that plays alone, trained by PPO from scratch* (E-9, E-10): intuition: the
   simulator gives exact rewards, so an agent can learn by trial. Failed: exploration (E-11:
   random play solved 2 of 1,200 dilutions; 200–800 legal moves per step, 6–12 right moves in
   a row needed).
2. *Policy that imitates our planner, then improves with PPO* (E-15, E-16, E-20, E-21, E-22):
   intuition: start from a good teacher, then improve past it. Imitation worked only with
   hand-built hint features; after imitation ended, single-mixture success fell from 97.5%
   to 72.5% and ended at 85%.
3. *Network as the search's prior* (E-33, E-36, E-51): intuition: a learned prior focuses the
   search on good moves. Same result as a uniform prior (85 vs 83 of 99; 0.754 vs 0.755 at
   equal time): the planner completions carried the gain.
4. *Value head as a judge of unfinished plans, replacing the planner at the leaves* (E-35,
   E-36): intuition: a fast judge allows more trials. Alone it planned far fewer problems
   (sourcebook 6.8.2 numbers).
5. *Expert iteration and an AlphaZero-style loop* (E-34, E-35, E-40, E-43, E-45): intuition:
   let search teach the network and the network guide search. Only one of four rounds passed;
   own-outcome targets did not climb.
6. *Value, gain and ranking heads that compare sibling moves* (E-46, E-48, E-50): intuition:
   the search only needs to rank moves, not predict costs. Errors 9–20 times the gap between
   the best moves; the ranking head reached 52% against a 55% bar.
7. *More data* (E-49): intuition: the heads were data-starved. 33 times the data cut the error
   by 28%, far too slowly.
8. *Prior to prune moves so the search can go deeper* (E-82): would have dropped 99 of the 147
   moves the search chose.
Close with 2–3 lines of lessons (sourcebook 6.8.3) and the one-sentence reason (6.8.4). Keep
Table 5.5 only if it does not repeat this list; a compact table with columns role /
intuition / result / why it failed may replace both the list and the table. Keep Figure 5.3.

**31 How the project evolved.** 3–4 lines, at the start of 5.5 or in Ch 1 after the
contributions: we began with reinforcement learning, hit the exploration wall, built our
planner as a teacher, found the planner strong on its own, and put a search on top of it; the
network was then tested in each role above. Source: sourcebook 4.2 and the timeline in
`notes/plan.md`. No dates needed.

**Cost weights (for 3.2, one sentence each, no more).** 64 / 8 / 1: a simple geometric
pricing (sample dearest, buffer cheapest), following e-MRCM; the prices are inputs, so any
lab can set its own. 65,536: when a comparison ranks plans by number of mixes (or waste)
first, that weight is made large enough that one fewer mix always beats any fluid saving, and
fluid cost only breaks ties.

