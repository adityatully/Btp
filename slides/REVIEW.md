# Review log

Claude's reviews of each drafted slide section, newest first: date, section, what was
checked (against which evidence), what was changed and why, and anything left for the user.

| Date | Section | Status |
|---|---|---|
| 2026-12-08 | Design | User asked Claude to set the design. Design system v2 in README; global styles and three exemplar slides built by Claude; Codex restyles the rest. |
| 2026-12-08 | All (S2–S10 round) | All approved items built and pass. S2 data re-run (E-126 script) and checked by hand. Claude retitled the coverage slide. Suggestions T1–T6 proposed. |
| 2026-12-08 | All (diagram round) | Items a–f done and pass; recipe trees checked by hand. Claude retitled the planner build-up. S2–S10 approved, S1 rejected (user). |
| 2026-12-08 | All (second draft) | Structure, flow, notes and numbers pass. Claude fixed scale and overflows. Diagram redraws a–f below are for Codex. |
| 2026-12-08 | All | Codex's first draft reviewed by the user and Claude: bare figures, two-word tiles, explanation only in notes. Redraft every main slide by README's design system and slide-by-slide plan (modelled on the mid-sem deck, D-109 amendment). |
| 2026-12-08 | All | Skeleton set up; nothing drafted yet. |

## 2026-12-08: second draft (Codex), reviewed by Claude

**Passes.** The draft follows the README: mid-sem flow, a kicker and a sentence title on every slide,
explanation cards, takeaway bars, WHAT TO SAY / IF ASKED notes, and numbers only in Results and
backup. All result numbers were checked against the report (E-85, E-86, E-91, E-100, E-80).
"Mix, delivery or discard" was checked against `src/meda/core/rules.py` (Discard is a legal action).

**Fixed by Claude.**
- Page size: 20.8 x 11.7 cm made every font and diagram about 25% smaller than Beamer's
  16 x 9 cm default, and left the lower third of most slides empty. Now 18.4 x 10.35 cm: text is
  13% larger and slides fill. Do not enlarge the page again; fix density per slide.
- Overflows at the new size:
  - MEDA slide: panel text shortened, the second electrode thumbnail removed;
  - gap table: tightened;
  - trees slide: figure on the left, cards on the right;
  - learning slide: title and reason on one line per role;
  - coverage slide: chart full width with the stats below, takeaway bar dropped.
- Titles that wrapped: "MEDA mixes unequal volumes and keeps the rest"; "Eight roles for a
  network, and why each fell short".

**For Codex (next round: diagrams only, keep the text).**
- a. Worked example (slide 6) and planner build-up (slide 10): draw droplets, not labelled
  boxes. Use circles whose fill shade shows strength (sample dark, half medium, quarter light,
  buffer white). Write the volume on each ("1 unit") and show the delivered droplet leaving
  the chip.
- b. Trees slide (11): `recipes.pdf` is unreadable at slide size, and its costs (242, 160, 91)
  are numbers outside Results. Redraw it as TikZ with readable boxes and no costs. Say
  "draws the most sample" / "draws the least sample" instead.
- c. Search trial (slide 13): draw a real tree. Show a root, three children and one deeper
  highlighted path. Draw the planner completion as a dashed chain ending in a "finished plan"
  tag, and the score arrow running back up the same path. Keep the four overlay steps.
- d. Coverage chart (slide 14): make a slide version, `figs/make_coverage.py`, from the same
  data, with fonts readable from the back of the room and short method labels.
- e. Summary (2) and contributions (9) have no visual. Add a small one, such as the strip
  "assay and chip inputs → planner + search → checked mixing graph".
- f. MEDA slide (3): `chip.pdf` is too small to read. Draw a TikZ electrode grid with a small
  and a large droplet, and one droplet being partly withdrawn.
- Check: `make` builds with no overfull boxes, and each redrawn slide is viewed as a PNG
  (`pdftoppm -r 80 -png`) before handing back.

## 2026-12-08: diagram round (Codex), reviewed by Claude

**Passes.**
- a: droplets are drawn with volumes, and shade shows strength.
- b: the recipe trees are redrawn in TikZ with no costs. Checked by hand: the chain
  3(1/2,1/2,0) + R gives (3,5,0)/8; the reactant-cost tree 3C + D gives (3,5,8)/16; it draws one
  unit of sample against three for the split tree.
- c: the search tree has a highlighted path, the planner completion and the score passed back.
- d: `figs/make_coverage.py` reads `paper/tables/specialists.tex`. Its pair counts equal
  coverage only because our method plans all 605.
- e, f: done.

**Fixed by Claude.** The planner build-up title read "The simplest recipe…" on all three
clicks. Now "The planner tries the simplest recipe first".

## Suggestions for content and presentation (Claude, 2026-12-08)

Status: proposed → approved / rejected by the user. Codex builds approved rows only.

| # | Slide | Suggestion | Why | Status |
|---|---|---|---|---|
| S1 | New, after the history slide (5) | **Mid-sem promises against what we delivered.** List the mid-sem objectives 1–6 with a status each. 1: exact simulator and certified optima on small cases, done. 2: first sample-preparation agent, done differently (planner and search; RL is a negative result). 3: execution harness, not in this work. 4–6: future. | The evaluators saw the mid-sem deck, which promised "every stage a learned agent". The first question will be "where is the RL?". Answer it before it is asked. | rejected (user: new evaluators, no mid-sem context) |
| S2 | New Results slide, after 23 | **One problem, two plans.** Our plan beside the best published plan (MTWM) on the 29:414:69 example (E-126). Draw the four-unit 1:2:1 droplet and the three later mixes that draw from it; costs 147 against 178. Do not say no other method makes 1:2:1: MTMD makes it but never reuses it. | One concrete case makes "search finds useful intermediates" visible; the aggregate counts on slide 23 then read as "this happens often". The example ratio is large, so the slide shows the structure (one droplet, three uses), not the arithmetic. | approved |
| S3 | 16 (why search) | Replace the abstract box diagram with **two small plans drawn as droplets**: the planner path draws sample for each target separately (several dark droplets); the search path makes one shared droplet first (one dark droplet). No digits; count by picture. | "An extra mix can lower later cost" is the key idea of the talk and is now the most abstract slide. | approved |
| S4 | 16 or a new slide before 17 | **Game analogy as a mapping**, as in mid-sem slide 20: position = droplets on the chip; move = one mix, delivery or discard; playing the game out = the planner finishing the plan; win or loss = total cost. Add where it differs: our playout is exact and gives a real plan, so no network is needed to judge. | The analogy now sits in one card sentence. As a mapping it explains search to a non-expert in one look and sets up the learning slide. | approved |
| S5 | 24 (learning) | Group the eight roles into **three phases on a timeline**: the network plays alone (trial, imitate) → the network helps search (guide, judge, learn from search) → sharpening the network (rank, more data, prune). Mark the one success in teal: imitation learned single dilutions. | It is now an even wall of eight amber items. Phases tell it as the history you wanted, and the teal mark shows that not everything failed. | approved |
| S6 | 25 (conclusion) | Use the mid-sem layout: **Settled / Limits / Next**. Limits: on long plans search decides only the first few moves; mix counts depend on the mixer hardware; some benchmarks are rebuilt from papers. Under the cards, reuse the pipeline strip from slide 4 with the next stages highlighted. | Honest limits pre-empt hard questions, and the strip closes the loop with slide 4. The slide is half empty now. | approved |
| S7 | 9, 10, 11 | Shorten the titles that wrap: "Inputs in, a checked mixing graph out"; "No published method covers all five needs"; "One method, built and checked end to end". On 9, draw the four inputs around a central "planner + search" box. | Two-line titles crowd the slide, and slide 9 is the only problem slide without a picture. | approved |
| S8 | 23 | Draw the early droplet as a **shaded droplet feeding two later mixes**, in the style of slides 6–14, not as boxes. | Keeps one visual language for droplets. | approved |
| S9 | Backup | Add Q&A slides: why the title and scope moved from RL; why not an exact solver (ILP); which chip limits the benchmarks use (largest mix, storage). | These are likely questions; each needs a prepared answer with numbers. | approved |
| S10 | 6–14 | Polish: arrowheads overlap the droplet labels on slides 8 and 12; show a droplet key once on slide 6 (dark = sample, white = buffer, shade = strength). | Readability. | approved |

**Instructions for Codex (approved S2–S10).** Build in this order, one section file at a time,
and view each changed slide as a PNG before handing back.
- S3, S4 (method, `02_method.tex`): redraw slide 16 as two droplet plans, with no digits.
  Add the game mapping as a two-column table (game | our search) on a new slide before the
  search-trial slide; its last row says where the analogy differs.
- S2 (results, `03_results.tex`): add "One problem, two plans" after the reuse slide.
  - Data: E-126 in `notes/paper_log.md`, and the search plan in `paper/figs/paired-plans.pdf`
    (panel b). Our plan costs 147; MTWM's costs 178.
  - Draw our plan with the 1:2:1 droplet (M2) highlighted and its three later uses. Draw
    MTWM's plan beside it, simplified.
  - Get MTWM's mixes from `uv run python scripts/example_published.py`.
  - Comment each number `% E-126`. Do not claim the 1:2:1 droplet is unique.
- S8: slide 23's diagram in the droplet style.
- S5 (`04_learning.tex`): three phases on a timeline; teal mark on imitation's success with
  single dilutions; the other roles amber.
- S6 (`05_close.tex`): Settled / Limits / Next cards, then the stage strip from slide 4.
  - Limits, from report Ch 6.2: search decides only the first few moves on long plans; mix
    counts depend on the mixer hardware; some benchmarks are rebuilt from papers.
- S7: the three shorter titles; a hub picture on the inputs slide.
- S9 (`99_backup.tex`): three Q&A slides.
  - Why the project uses search rather than RL: one line per learning role, with the numbers
    from report Table 5.x.
  - Why not an exact solver: the state grows too fast; exact checks are used only to certify
    optima on small cases (E-85, optimum table).
  - The benchmarks' chip limits, from report Ch 4.
- S10: fix the arrowheads that overlap droplet labels; add a droplet key on slide 6.
- Done: `make` builds clean; `grep -rn 'pending\|todo' sections main.tex` finds nothing.

## 2026-12-08: S2–S10 round (Codex), reviewed by Claude

**Passes.**
- S2, "One problem, two plans". `scripts/example_published.py` re-run: MTWM costs 178
  (S1 R12 B2, 5 mixes, waste 11); intermediates (1,6,0)/7, (1,6,1)/8, (0,6,1)/7, (1,54,9)/64.
  By hand, (3B + 5D)/8 gives (29,414,69)/512. Search side as `paired-plans.pdf` panel b: M2 gives
  1, 2 and 1 units to M4, M6, M7. Takeaway (same sample, four fewer reagent units, three more
  mixes) matches E-126.
- S3–S8, S10: built as asked.
- S9: the backup chip-limit table matches report Ch 4; the optimum counts (37, 10, 14, 14)
  match the optimum table.

**Fixed by Claude.** Coverage slide retitled "Every problem planned, cheaper than most methods"
(the old title covered only half the slide).

## Further suggestions, round 2 (Claude, 2026-12-08)

| # | Slide | Suggestion | Why | Status |
|---|---|---|---|---|
| T1 | 24, 25 | Put **"One problem, two plans" before "Search finds mixtures that later operations reuse"**. Enlarge both plans to fill the slide and draw MTWM's side in the same droplet style. Label the costs "fluid cost". | Concrete first, then general, as in the mid-sem deck: the example shows the effect, the counts then say it is common. The slide is half empty now and its two halves use different styles. | proposed |
| T2 | 5 (history) | **Move the history slide to open the Learning part**, just before slide 26. Reword it as the bridge "RL → planner as teacher → search". | The new evaluators have no mid-sem context. At slide 5 it mentions a planner and a teacher before either is explained; before Learning it explains why the network was tried and dropped. | proposed |
| T3 | All | **One name for our method.** The slides say "Ours", "This method", "our method" and "Planner + search". Use "our method" in text and "Ours" only on chart axes. | Consistency; the evaluators should not wonder whether these are different things. | proposed |
| T4 | 2 (summary) | Add a **one-line roadmap** under the four cards: Problem → Method → Results → Learning, with the slide kickers matching. | With 20 main slides and no prior context, the audience needs to know where the talk goes. | proposed |
| T5 | 23 | Put the comparator in the big number: **"58% below DDMT"** and **"53% below MTMD"**, objective underneath. | Now the big number reads as a bare "58% lower" until one reads the small label. | proposed |
| T6 | 27 (conclusion) | End the takeaway bar with the **one-sentence claim** of the work: "Trying a mix early and letting our planner finish the plan prices that mix exactly, and that is where the savings come from." | The conclusion lists facts but no single line to remember; the thank-you tagline carries it now. | proposed |

## 2026-12-08: design system v2 (Claude)

The user does not like the look and asked Claude to guide the design.
- **Done in `main.tex`, applies to every slide:**
  - Fira Sans only, with SemiBold titles;
  - colour roles: ink text, grey arrows, coral for one thing per slide;
  - text blocks with a left rule instead of grey boxes; badges only on numbers;
  - takeaway with a coral edge;
  - new helpers `\Compare`, `\StepItem`, `\Divider`.
- **Exemplars in `sections/02_method.tex`:**
  - the "02 Method" divider;
  - "A mix no recipe asks for can pay off later" (L2, comparison);
  - "Each trial tests a move against a finished plan" (L1, hero figure and steps).
- **Codex next:** restyle every other main slide by the README's "Slide → layout" table; add
  the other three dividers; fix the two remaining small overflows (`01_context` line 103,
  `03_results` line 6). T1–T6 are still awaiting the user and are separate from this.
