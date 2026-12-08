# End-sem presentation: how we make it

B.Tech. Project-I end-semester presentation, NSUT, 10 December 2026. Beamer (LaTeX) PDF, built
from the finished report in `../report/` (D-109). Talk: about **15 minutes**, then Q&A. Time is not the constraint: clear explanation comes first (user, 2026-12-08).

**Model deck.** The user liked the mid-semester deck (a PowerPoint made in another session).
This deck must follow its **flow, slide types and design**, with end-semester content. The
current draft does not: it shows bare figures and three-word tiles with all explanation hidden
in the notes. Redraft every main slide by the slide-by-slide plan below.

## Who does what

| Who | Role |
|---|---|
| Codex | Drafts the slides from the report, one section file at a time. |
| Claude | Reviews every drafted section against the report, `notes/paper_log.md` and the data; edits directly and has the final say on content and numbers; logs each review in `REVIEW.md`. |
| User | Reads the PDF, edits wording, presents. |

One writer at a time, as for the report.

## Build

```bash
make          # builds main.pdf with Tectonic
make watch    # rebuilds on every save; open main.pdf in Skim
```

## Files

- `main.tex`: preamble (theme, colours, macros), title, section order.
- `sections/01_context.tex` … `05_close.tex`, `99_backup.tex`: one file per part.
- Figures: `figs/` for slide-only figures, then `../report/figs/` and `../paper/figs/`
  (found through `\graphicspath`). Tables: `\input{../paper/tables/...}`. Never retype a
  number that a generated table already holds.
- A new data figure needs a script that makes it (`slides/figs/make_*.py`). Explanatory
  diagrams are TikZ in the section file.

## Rules

1. **Source.** Every slide comes from the report as committed. A number not in the report
   needs its paper-log ID and Claude's check. Each number keeps a comment, e.g. `% E-91`.
2. **Claim (D-105), scope (D-106), framing (D-107)** as in `../report/README.md`: the method is
   tree search over our planner, one method; RL is a negative result told as a history;
   routing, scheduling, placement and washing only as context and future work; published
   methods lead; no search-versus-planner win/loss counts on any slide.
3. **Numbers where they make a point (user, 2026-12-08; replaces "numbers only in Results").**
   Use numbers from the report and the progress report wherever they build intuition: how
   large the problem is, how many choices a step has, what each part contributes. Each number
   keeps its `% E-` comment. No formula on a main slide; say it in words. One exception: the
   search rule may appear once, small, beside its explanation in words.
4. **Explain on the slide, not only in the notes.** This is the main change from the draft.
   A listener who hears nothing must still follow each slide. Every main slide has:
   a kicker, a sentence title, a visual, short explanation text (two to four labelled
   blocks, one or two sentences each, at most about 50 words outside the figure (design v2)), and usually a takeaway bar.
   No bare figure, no tile with only a label.
5. **Build-ups with overlays.** The planner recipes and the search iteration grow one step per
   click (`\only<n>`, `\visible<n->`), with the explanation text changing on each click.
6. **Speaker notes** in `\note{}` under every frame, in the mid-sem format (see below).
7. **Tiny examples.** The only running example is half- and quarter-strength sample. Use the
   report's recipe figure (`recipes.pdf`) only on the planner-trees slide.
8. **Done means:** `make` builds with no errors or overfull boxes;
   `grep -rn 'pending\|todo' sections main.tex` finds nothing; every main slide passes rule 4.

## Design system (v2, Claude, 2026-12-08; replaces v1)

The user found the v1 look weak and asked Claude to set the design. The colours, fonts, block
styles and helpers below are already in `main.tex`. Codex applies them slide by slide. Do not
change the tokens in `main.tex` without asking.

**Why v1 looked weak, and the rule that fixes each problem.**

| Problem in v1 | Rule now |
|---|---|
| Every slide had the same shape: a small strip on top, two grey cards, a pink bar. | Pick one of the layouts L1–L7 below for each slide, as the table at the end says. |
| Diagrams were small and floated in white space; the text carried the slide. | **The picture is the hero.** On L1–L3 it takes at least half the content area. Size it with TikZ `x=`/`y=` and node distances, not by shrinking fonts. |
| Colour everywhere, so nothing stood out. | **Colour roles** (below). At most one coral element per slide: the thing to look at. |
| Times titles with thin Fira body text. | **Fira Sans only.** Titles SemiBold, body Book. |
| Badges that mean nothing (?, !, A, B, tick). | A badge only for numbered steps (1, 2, 3). `\Panel` hides any other badge. |
| Grey filled boxes for every paragraph. | Text blocks have a thin coloured rule on the left and no fill. Fill only for `\Compare` panels and diagram nodes. |

**Colour roles** (defined in `main.tex`)

| Token | Hex | Role |
|---|---|---|
| `ink` | 1B2B33 | All body text |
| `navy` | 1F4E5F | Titles; background of the title, divider and thank-you slides |
| `teal` | 167D7F | Our method, its droplets and paths; kickers |
| `coral` | D9573A | The one key element per slide: the early mix, the trial move, the takeaway edge |
| `amber` | C98A1C | Only on the learning slide, for "fell short" |
| `grey` | 66777E | Context: other stages, published methods, inactive steps, captions |
| `card` | F3F6F7 | Fill of `\Compare` panels and diagram nodes |
| `rule` | D3DCDF | Thin lines, inactive step badges |

Arrows are grey by default (`patharrow`); coral (`keyarrow`) only on the path that matters.

**Type scale.**
- Kicker: Fira Medium, 8 pt, letter-spaced, teal (`\kicker`).
- Title: Fira SemiBold, 20 pt, navy, **one line, at most about 50 characters** (`\heading`).
- Body: 11 pt Book, ink. Captions: `\small`, grey. Text in diagrams: at least `\small`.
  Never `\footnotesize` or smaller on a main slide.

**Amount of text.** At most about 50 words on a slide outside the figure. If a slide needs
more, the picture is not doing its job: redraw it, or move the words to the notes.

**Takeaway bar** (`\Take`): only where the slide has one sentence to remember; about half the
slides. One line, at most about 90 characters.

**Layouts.** Each main slide uses exactly one. Copy the exemplars Claude built.

| Layout | Use for | Shape | Exemplar |
|---|---|---|---|
| L1 Hero figure + steps | Anything that unfolds in clicks | Figure in the left 60–65%; right column a `\StepItem` list: the current step bold with its sentence, the other steps grey titles only | "Each trial tests a move against a finished plan" |
| L2 Comparison | Two ways side by side | Two `\Compare` panels (grey header = the usual way, teal = ours); two lines of text below; takeaway | "A mix no recipe asks for can pay off later" |
| L3 Full-width figure | A chart, the recipe trees, the two plans | Figure across the width, at least 45% of the slide height; one grey caption saying what to look at; at most two short text blocks | – |
| L4 Big numbers | Results headlines | Two or three `\Stat` blocks in a row, each with a one-line label; a small figure if any | – |
| L5 Text blocks | Summary, contributions, conclusion | 2×2 or 1×3 `\Panel` blocks, at most 25 words each, plus one small strip diagram | – |
| L6 Table | The gap table, the game analogy | One table, the "ours" row in `tealtint`, one caption | – |
| L7 Divider | The start of each part | `\Divider{01}{Problem}{one sentence}`, navy, with the electrode motif | "02 Method" |

**Dividers.** One before each part, with these sentences:
- 01 Problem: "What has to be prepared, and why no published method covers it."
- 02 Method: already built.
- 03 Results: "Sixteen published methods, one simulator, the same problems."
- 04 Learning: "What we tried with a network, and why the final method does not use one."

**Slide → layout.**

| Slide (title) | Layout | What changes |
|---|---|---|
| Summary | L5 | Keep; shorten each block to about 20 words |
| MEDA mixes unequal volumes… | L1 | Electrode grid as hero (larger), three steps: size, unequal mix, keep the rest |
| The recipe is decided before… | L3 | Stage strip enlarged across the width; two short blocks under it |
| A planner built to teach… (history) | L1 | Timeline as hero; its place is set by T2 |
| A leftover droplet can make the next delivery | L1 | Droplet row as hero, about 1.4× larger; the three clicks as `\StepItem`s; the droplet key as a grey caption |
| Inputs in, a checked mixing graph out | L3 | Keep the hub; make it fill the width |
| No published method covers all five needs | L6 | Table larger; the how-to-read text becomes a one-line caption |
| One method, built and checked end to end | L5 | Keep |
| The planner tries the simplest recipe first | L1 | Droplet chain as hero; the clicks as steps 1–3 |
| Two kinds of tree… | L3 | Three trees across the width, larger; the two explanation blocks below, one line each |
| A mix no recipe asks for… | L2 | Done (exemplar) |
| How would you judge a move… | L6 | Keep; add a small chess-board icon (TikZ 4×4 squares) beside the title row |
| Each trial tests a move… | L1 | Done (exemplar) |
| Every problem planned… | L4 + chart | Chart full width on top, two stats below; already close |
| The advantage depends on… | L4 | Big numbers with the comparator (T5); two blocks below |
| Search finds mixtures… | L4 | Droplet diagram left, the two stats right |
| One problem, two plans | L2 | Two `\Compare` panels: MTWM (grey header) and ours (teal); costs as `\Stat` under each |
| Learning | L1 | Three-phase timeline as hero; the roles as items under each phase |
| Conclusion | L5 | Keep |

**Before handing back.** For every changed slide, render it
(`pdftoppm -r 80 -png -f N -l N main.pdf /tmp/s`), look at it, and check:
- the title is one line;
- the figure is the largest thing on the slide;
- there is at most one coral element;
- no text overlaps a line or a node;
- the left edges of the title, text and figure line up;
- nothing is smaller than `\small`.

**Speaker notes** follow the mid-sem format, plain sentences:
```
WHAT TO SAY
<what the presenter says, 60–120 words, in the order the slide reveals things>

IF ASKED
- "<likely question>" <short answer, with numbers if needed>

BE CAREFUL            (only where a framing trap exists)
<what not to claim, and what to say instead>
```

## Slide-by-slide plan (v3, trimmed, Claude, 2026-12-08; approved by the user, 2026-12-08)

**This plan wins.** Where the slide → layout table above or "What to fix in the current
draft" below disagrees with it, follow this plan.

**What the mid-sem deck did that this deck must do.** The user liked how the mid-sem deck
flowed. What made it work:
1. Every slide answers the question the audience would ask next. "Why is this hard?" comes
   after the problem; "why has nobody solved it?" comes after that.
2. Each claim comes with a concrete fact or number: 1,260 choices per step, 45 million
   states, 16 assays on one chip.
3. A worked example is checked with real numbers.
4. The method is shown as a whole before its parts.
5. Honest limits and the next steps close the talk.

The v2 deck had the layouts but thin content: one idea per slide with little evidence. v3
keeps the design system and adds the evidence.

**Sources.**
- `../report/` (committed).
- The progress report for the supervisor, copied in `../notes/report_sources/progress_2026-11-18.md`.
- `../notes/paper_log.md`.

The progress report is older than the report. Where they differ, the report wins.

**From the progress report, never use:**
- its search-versus-planner counts ("185 / 53", "91% of wins over our planner"), which
  break D-107;
- its routing section (D-106);
- `test_s5-096` costs: that problem is used for scale only (D-107).

**21 content slides** plus the title, four dividers and the thank-you slide, for a
15-minute talk (about 40 s a slide; dividers take 5 s). Trimmed from 33 by merging (user,
2026-12-08). What a merge drops from a slide goes into that slide's notes under IF ASKED.
Questions for Q&A go in the notes of the slide they belong to, not on backup slides.

### Part 0. Opening

| # | Question it answers · title | Layout and visual | Content on the slide (sources) |
|---|---|---|---|
| 1 | What is this talk in one slide? · "The project in one slide" | L5, four blocks + the method strip | **Problem**: many target mixtures, several droplets each, scarce sample, few storage slots. **Built**: one general planner + tree search, checked by an exact simulator. **Found**: a valid plan for 4,075 of 4,075 problems; cheaper than 12 of 16 published methods on their own goal (E-91). **Did not work**: a learned network; it never beat equal preferences at equal time (E-36, E-51). |

### Part 1. Problem (divider 01)

| # | Question · title | Layout and visual | Content |
|---|---|---|---|
| 2 | What is MEDA? · "MEDA: a lab on a chip where droplets take any size" | L1: electrode grid with droplets; small icons for the operations (dispense, move, mix, split, detect) | Electrodes move droplets, so a protocol becomes a program. MEDA adds k:l mixing (k + l ≤ M) and partial withdrawal: 3/10 needs one 3:2 mix on MEDA, which 1:1 mixing (DMFB) can only approximate. One small line under it: "DMFB: equal halves only, so 1/2, 1/4, 3/8 … MEDA: any k:l up to the mixer size." |
| 3 | Where does sample preparation sit? · "Sample preparation is planned once, before the chip runs" | L3 stage strip: sample preparation (teal) → scheduling, placement, routing, washing (grey, "high-level synthesis") | Before loading: mixes, ratios and order → a mixing graph. After loading: synthesis runs it in real time. So minutes of planning are affordable. |
| 4 | What is being decided? · "A leftover droplet can make the next delivery" | L1 droplet example (as now) | Half and quarter strength: one sample unit serves two deliveries instead of two units. The leftover holds a storage slot until used. |
| 5 | How big and hard does it get? · "Real assays: dozens of droplets, hundreds of moves per step" | Left: `test_s5-096` as 9 target cards (composition bars over 6 fluids, × count) + a chip box (mixer 9, storage 7). Right: L4 big numbers. | From `benchmarks/test_s5_v1.json`: 6 fluids, 9 targets, 27 droplets, mixer 9, 7 storage slots, step limit 584; no published method accepts it (E-91); no costs (D-107). Numbers: 200–800 legal moves per step; random play solved 2 of 1,200 dilutions (report Table 5.x, E-9–E-11). One line: storage makes order matter, since a droplet kept for later blocks a slot now. |
| 6 | What exists already? · "Sixteen published methods, each covering part of the problem" | L6 coverage table, grouped by family (chip mixing, fluids, targets, demand, storage), ours highlighted | Each fixes something in advance: two fluids, 1:1 mixing, one droplet per target, no storage limit. |
| 7 | What does our method take? · "One method, everything an input" | L3 hub: inputs around "planner + search" → "checked mixing graph" | Ranges tested (SPEC 1.3, report Ch 4): fluids 2–6; mixer 3–10 (2 for the 1:1 check); targets 1–10; 1–4 droplets each; storage 2–16 (32 = loose); exact or within 1/200 or 1/1000. Costs in words with numbers: sample 64, reagent 8, buffer 1 per unit; mix 1; waste 1; goal = fluid, steps or waste first. |

### Part 2. Method (divider 02)

| # | Question · title | Layout and visual | Content |
|---|---|---|---|
| 8 | How does it fit together? · "The method at a glance" | **New full-width pipeline diagram (L3).** Inputs → exact simulator (three moves: mix k:l, deliver, discard; exact fractions; illegal moves are never offered) → first plan by the planner (milliseconds) → search loop (select → try a move → planner finishes → score → back up; ×256) → commit the most-tried move → repeat until done or 900 CPU s → cheapest plan seen → replay check → mixing graph. Teal for the loop, coral for commit. | One caption per box. Under it: the answer is never worse than the first plan and only improves with time. The next slides zoom in; each carries a small copy of this map with its box highlighted. |
| 9 | How does the planner make a recipe? · "The planner tries the simplest recipe first" | L1 as now (direct → one mix → backward chain, up to 3 mixes) | As now. One added line: targets are served one delivery at a time, leftovers kept; four target orders tried; when a slot is needed, the idle droplet farthest from open targets goes. |
| 10 | And when both inputs need making? · "Three recipes for the same target" | L3 trees as now, **with sample units and mix count under each** (split 3 sample / 2 mixes; chain 2 / 3; reactant-cost 1 / 4), report Fig 3.1 | Takeaway: fewer mixes is not always cheaper. |
| 11 | Why search on top? · "A mix no recipe asks for can pay off later" | L2 as now, plus a slim analogy row under it: move = one chip operation; playing it out = the planner finishing; score = total cost | As now; the analogy table merges in here. |
| 12 | What happens in one trial? · "One trial: pick, try, finish, score" | L1 as now (exemplar) | Add the budget: 256 trials, then commit the most-tried move (D-83). |
| 13 | How does the tree learn which move pays? · "After many trials, the tree knows which move pays" | **New L1: a tree after about 12 trials**, edges labelled with trial count (n) and average score (Q); one child heavily visited, a rarely tried one still explored; last click: commit it and keep its subtree. Mark "illustration". | In words: prefer high average score, plus a bonus that shrinks as a move is tried more. The rule once, small: Q + c·√N/(1+n), c = 1.5, equal preference for every legal move (D-79). |

### Part 3. Results (divider 03)

| # | Question · title | Layout and visual | Content |
|---|---|---|---|
| 14 | Does it always find a plan? · "4,075 problems from four sources, all planned" | Top: four blocks sized by count (B1 605, B2a 132, B2b 2,847, B3 491; MTDA 564 aside). Bottom: the coverage chart as now. | Test sets frozen before comparisons. Published methods planned 9 (Dong) to 213 (Fukui) of the 605; ours all (E-91). |
| 15 | Is it cheaper? · "Cheaper than 12 of 16 methods on their own goal" | **New forest plot** (`figs/make_forest.py` from `paper/tables/specialists.tex`): mean cost ratio with 95% interval per method, a line at 1, colour by verdict, goal per row | Left of 1 = ours cheaper. Highlight DDMT 0.419 (steps) and MTMD 0.475 (waste); NFSP on 1. Rule in one line: interval below 1, at most 10% losses (D-69). |
| 16 | How good on their home ground? · "On the papers' own problems, and near the optimum" | Left: L4 stats. Right: horizontal bars of the mean gap to the proved optimum per set. | B2a: 108 of 108 certified cases at the minimum step count (E-85). B2b: 0.802 of e-MRCM's fluid cost on 863 cases (E-96). B3: matches NFSP at precisions 4–6, 5% dearer at 8 (E-86). Gaps: s1 6.0%, s2 2.5%, s3 0.4%, s5 6.6%, B2a 1.6%, B2b 12.7%, B3 7.3% (optimum table). |
| 17 | Where does the saving come from? · "Mixtures no other method makes" | L4 as now | 904 of 1,012; 46 of 59 (E-100, E-80). Ablation numbers go in the notes: without the split tree 77 of 110 unplanned; chain +6.1%; reactant-cost tree +13.4%. |
| 18 | Show me one. · "One problem, two plans" | L2 as now | As now (E-126). |

### Part 4. Learning (divider 04)

| # | Question · title | Layout and visual | Content |
|---|---|---|---|
| 19 | What did we try? · "Eight roles for a network, September to November" | L1 timeline in three phases, with dates and one number per role (report Table 5.x) | Random play 2 of 1,200; imitation + PPO peaked 97.5%, ended 85%; learned vs uniform prior 85 vs 83 of 99; value head alone left 47 of 99 unfinished; 1 of 4 expert-iteration rounds passed; ranking 52% vs a 55% bar; 3,000 → 100,000 examples cut error only 28%; pruning would cut 99 of 147 chosen moves. |
| 20 | Why did it fail? · "The ruler was coarser than the gap it had to measure" | **New picture:** two bars on one scale, value error 142 units against a 16-unit gap between the best two moves (E-46) | Choosing a move means telling two close plans apart; the error was about 9× the gap, so equal preferences plus a real finished plan did better. The one success, small: the imitation curve (`e22.pdf`). |

### Part 5. Close

| # | Question · title | Layout and visual | Content |
|---|---|---|---|
| 21 | What stands, what is missing, what next? · "Conclusion, limits and next steps" | L5, three columns + stage strip | **Settled**: one general, checked planner with search. **Limits**: level with NFSP, not ahead; 3–5% dearer on some deep 1:1 dilutions; 12.7% above the optimum on 4–5-fluid mixtures; search decides only the first few moves of long plans. **Next**: faster finishing for deeper search; then scheduling, placement, routing and washing on our graphs. |
| – | Thank you | Dark | As now. |

**Build order for Codex:** dividers and Part 1 → slide 8 (the map) → Part 2 → Part 3 (forest
plot script first) → Part 4 → Part 5. Render and check each part before the next.

## What to fix in the current draft

- Title bar style, tiles with two words, and the bare coverage figure: replace with the
  layout above.
- Draft titles are fine as messages but too abstract ("Build the recipe from the droplets
  available"); name the concrete thing.
- Slides 1, 4, 6, 8 and 9 (summary, history, inputs, contributions, planner build-up start)
  are missing.
- Draft method slide lists "Deliver a stored droplet … Try a reactant-cost tree" as bullets
  over an unlabelled dot diagram: draw the half/quarter-strength droplets instead, with
  compositions written on them.
- Notes are good material: move their key sentences onto the slides as card text, then
  rewrite the notes in the WHAT TO SAY / IF ASKED format.
