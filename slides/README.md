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
3. **Numbers and formulas only in Results (user, 2026-12-08).** No formula on any main slide.
   No result number outside the four Results slides. Small quantities inside a worked example
   (one unit of sample, half strength) are fine: they are the example, not a result. Cost
   weights, the search formula and all tables go to backup slides.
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

## Slide-by-slide plan

Seventeen main slides plus title and thanks, roughly 50 seconds each. Do not cut slides or
explanation text to save time; add a slide if an idea needs one more step to be clear. Same arc as the mid-sem deck: summary,
introduction, history, problem and example, gap, method, results, learning, conclusion.

| # | Kicker · sentence title (suggested) | Visual | On-slide explanation | Source |
|---|---|---|---|---|
| 0 | Title | Dark slide, grid motif, NSUT logo | Title, subtitle "B.Tech. Project-I End-Semester Evaluation", three names with roll numbers, "Supervisor: Dr. Ankur Gupta", department | `main.tex` now |
| 1 | SUMMARY · The project in one slide | Four cards in a 2×2 grid | **The problem**: an assay needs several mixtures, several copies each, from scarce fluids, before the chip runs. **What we built**: one general planner that takes every chip and assay parameter as input, plus a search that tries mixes before any recipe asks for them. **What we found**: it plans every test problem and is cheaper than most published methods on their own objectives (no numbers here). **What did not work**: learning a network to guide the search; we explain why. | Abstract, Ch 1.2 |
| 2 | INTRODUCTION · MEDA moves droplets of any size on a grid of micro-electrodes | `chip.pdf` or a TikZ grid with two droplets of different sizes | Three cards: droplets of any size; **k:l mixing**, unequal parts; **partial withdrawal**: take part of a droplet and keep the rest. Takeaway: the leftover is what makes reuse possible. | Ch 1.1, mid-sem slides 3–4 |
| 3 | INTRODUCTION · Sample preparation happens once, before the chip runs | Pipeline strip: sample preparation (teal, "this project") → scheduling → placement → routing → washing (grey, "high-level synthesis, future work") | Under the strip: sample prep decides what to mix, in which ratio and order, and outputs a mixing graph; synthesis then runs it on the chip in real time. Takeaway: planning time before loading is cheap, so a slower, better plan is worth it. | Abstract, Ch 1, D-106 |
| 4 | HOW WE GOT HERE · From an RL pipeline to search over a planner | Timeline, Sep to Dec | Sep: plan was RL for every design stage (mid-sem). Oct: built the exact simulator; narrowed to sample preparation; RL agent rarely succeeded; imitation of a hand-built planner; that planner already beat its pupil. Late Oct–Nov: search on top of the planner; tested many roles for a network; reimplemented 16 published methods. Dec: report. One line each, no numbers. | `notes/plan.md`, paper log D-/E- entries, Ch 5.5 |
| 5 | THE PROBLEM · WORKED EXAMPLE · A leftover droplet can make the next delivery | Overlay diagram, three clicks: (1) sample + buffer → half-strength droplet; (2) deliver part of it; (3) mix the rest with buffer → quarter strength | Click text: reuse saved a fresh sample draw; but the leftover sits in a storage slot until it is used. Takeaway: choices for one target change what is cheap or even possible for the next. | Ch 1.1, Ch 3.1 |
| 6 | THE PROBLEM · What the user gives, what we return | Inputs → box "our method" → output "checked mixing graph" | Input cards: **fluids** and how precious each is; **targets**: mixture, volume, how many copies, tolerance; **chip**: largest mix, storage slots; **what to minimise** (fluid, steps or waste first). Output: a plan the simulator replays and checks. No cost formula; say "sample is dearest, buffer cheapest" in words. | Ch 3.1–3.2 |
| 7 | THE GAP · Each published method fixes some choices in advance | Coverage table as ticks and dashes (Table 2.3, five columns), our row highlighted teal | Two lines: methods assume two fluids, equal-volume mixing, or one delivery per target; none handles all five together. Coral takeaway: we wanted one method with all of them as inputs. | Ch 2.3, Table 2.3 |
| 8 | AIM AND CONTRIBUTIONS · One general method, checked against sixteen | Four numbered cards | The four contributions of Ch 1.2 in words: general method; search tries mixes early, planner finishes; what learning could and could not do; 16 published methods reimplemented in one exact simulator. No counts. | Ch 1.2 |
| 9 | METHOD · PLANNER · Start simple, add a recipe only when the simpler one fails | Overlay build-up on the quarter-strength example, one recipe per click: **direct** (a stored droplet already matches) → **one mix** (two available droplets make it) → **backward chain** (work back from the last mix, up to three mixes) | Click text says what the recipe does and when it is needed. Text on the last click: the planner tries every recipe on a copy of the chip and keeps the cheapest per delivery; fluid already drawn is free. | Ch 3.3, `notes/method_explained.md` |
| 10 | METHOD · PLANNER · Two trees for when both inputs need making | `recipes.pdf` (three recipes for the same target) | Reading guide: each box is one mix; arrows carry units. Cards: **split tree** splits the target until every part is a reservoir or a stored droplet (always finds a plan); **reactant-cost tree** joins sub-mixtures so as to draw less of the dear fluid. Takeaway: the cheapest recipe depends on what is already stored. | Ch 3.3, Fig 3.1 |
| 11 | METHOD · SEARCH · The planner looks one delivery ahead; search looks further | Two paths side by side: planner's greedy path vs a path that makes an extra mix early and is cheaper at the end | Chess or Go analogy: a strong player tries a move, plays the game out in the head, and judges the move by the result. Here the move is one chip operation and our planner plays out the rest of the plan. Coral takeaway: a mix no recipe asks for can pay off several deliveries later. | Ch 3.4 |
| 12 | METHOD · SEARCH · One trial: pick, try, finish, score, remember | Overlay tree, four clicks: (1) **pick** a branch, balancing moves that led to cheap plans with moves rarely tried; (2) **try** one new legal operation; (3) **finish** with the planner; (4) **score** the whole plan and pass it back up the path | Side card: keep the cheapest finished plan seen anywhere, so the answer is never worse than the planner's own plan. After many trials commit the most-tried move and repeat. No formula: "balance" in words; the formula is in backup. | Ch 3.4, Alg 3.1 |
| 13 | RESULTS · It plans every problem, and costs less than most published methods | `benchmark-coverage.pdf` + reading guide + stat callouts | Callouts: 4,075 of 4,075 problems planned; lower cost than 12 of 16 methods on their own objectives (3 mixed, 1 too few cases). Reading guide: each bar is how many of 605 problems a method could plan at all. | Ch 5.1, E-91 |
| 14 | RESULTS · Where the gap is largest, and where the specialist holds | Two or three stat callouts | Largest savings: DDMT on steps first (about 58% lower), MTMD on waste first (about 53% lower), partly because MEDA allows unequal mixing. With the mixer restricted to equal parts the same method matches the optimal NFSP at precisions 4–6, 5% dearer at 8. Reached the proved minimum steps on all 108 certified published examples. | Ch 5.1, E-85, E-86, E-91 |
| 15 | RESULTS · The saving comes from mixtures no other method makes | Small diagram: one early droplet feeding two later mixes, plus two callouts | 904 of 1,012 qualifying wins use a reused mixture absent from every published plan examined; on 46 of 59 selected cases one mix gave at least half the saving. Takeaway: search finds intermediates no recipe asks for. | Ch 5.3, E-100, E-80 |
| 16 | LEARNING · Eight roles for a network, and why each fell short | Ladder or loop of eight cards (as `learning.tex` but readable), each with an amber mark | One line each, intuition then reason, no numbers: learn by trial (successes too rare); imitate the planner (needed hand-made hints, faded); guide the search (the finishing planner, not the network, made the gain); judge unfinished plans (gives a score, not a finished plan); learn from search (no lasting gain); rank moves (errors larger than the gaps between moves); more data (improves too slowly); prune moves (would cut moves search needed). Takeaway: the final method uses no network. | Ch 5.5, Table 5.x |
| 17 | CONCLUSION · What we leave behind | Three cards + future-work strip | **Settled**: one general, checked planner with search; published methods reimplemented in one simulator. **Learned**: early mixes pay; learning did not help here. **Next**: faster finishing so search can look deeper on long plans; then scheduling, placement, routing and washing on the plan. | Ch 6 |
| 18 | Thank you | Dark slide, grid motif | "Thank you. Questions?" and one tagline line. | — |

Slides 13–15 are the **only** slides with result numbers.

**Backup** (after `\appendix`, kicker `BACKUP`): problem model and cost weights; the search
selection rule with each symbol explained in words; benchmark sources (suites table); the
published-method table; what search adds over the planner (numbers allowed here); removal
ablations; learning numbers (Table of roles); MTDA comparison; computation time. Keep the
existing backup frames, restyled.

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
