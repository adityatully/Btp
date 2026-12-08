# Review log

Claude's reviews of each drafted slide section, newest first: date, section, what was
checked (against which evidence), what was changed and why, and anything left for the user.

| Date | Section | Status |
|---|---|---|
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
