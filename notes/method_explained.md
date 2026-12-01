# Our sample-preparation method, explained and justified

*Written 2026-12-01 from the code at commit `4e8738c` (method-v3, frozen in D-83, SPEC 0.44) and
from `notes/paper_log.md` up to E-119. Every number here has an ID (E-xx for an experiment,
D-xx for a decision, Q-xx for a question) that points to its full record in the paper log.
Code names are given in `this font` so any statement can be checked against the source.*

**How to read this.** Part A explains the problem. Part B builds the method from the bottom up,
one layer at a time, each with the intuition for it. Part C walks one run from start to end.
Part D explains why the method works. Part E is the history: what we tried, in what order, and
why each piece is there. Part F justifies every decision, small ones included, with the
evidence. Part G lists what a reviewer could still question. A glossary closes the document.

**The method in one sentence.** *A tree search that tries the first moves of a plan one mixing
step at a time, and judges each partial plan by letting a fast greedy planner finish it; the
answer is the cheapest finished plan seen anywhere in the search.*

---

## Part A. The problem

### A.1 What sample preparation is

A lab protocol needs droplets of certain **mixtures**. A mixture is a ratio of base fluids,
for example 3/16 sample + 5/16 reagent + 1/2 buffer. The chip holds a **reservoir** of each pure
fluid. The only way to make a mixture is to mix droplets together, step by step, until the
right ratio appears. Sample preparation is choosing those mixing steps.

On a **MEDA** biochip (micro-electrode-dot-array) a mix is flexible:
- **k:l mixing.** Take k units of one droplet and l units of another (k + l ≤ M, the chip's
  largest mix). The result has volume k + l and composition (k·a + l·b)/(k + l).
- **Partial takes.** You may take only part of a droplet. The rest stays on the chip and can be
  used later.
- **Storage.** Every droplet waiting on the chip takes room. The chip holds at most S of them.

### A.2 What one problem looks like (SPEC 1.3, 5.1-5.3)

| Input | Meaning | Range in our sets |
|---|---|---|
| Fluids F | Each fluid is a sample, a reagent or a buffer | 2-6 (more in the scale checks) |
| Targets T | Each target is a composition, plus a tolerance (0 = exact) | 1-10 (40 in the scale check) |
| Demand | How many droplets of that target are needed | 1-4 |
| Droplet volume | Units in each delivered droplet | 1 to M |
| M | Largest mix, k + l ≤ M | 3-10 |
| Storage S | Droplets allowed on chip at once | 2-16, or 32 (≈ unbounded) |
| Accuracy | Denominator of the target (exact targets), or a tolerance of 1/200 or 1/1000 | up to 256 (1/512 on e-MRCM's protocol) |
| Step limit | Most actions a plan may take | From the problem (A.4) |

**Compositions are exact fractions.** A composition is stored as integer numerators over one
denominator, such as (3, 5, 8)/16. No floats are used anywhere in the engine (rule 2). A
composition whose denominator has a prime factor above M can never be made, because a mix of
k + l ≤ M units only brings prime factors up to M into a denominator. A mix whose result is too
fine (denominator over `max_denominator`) is illegal, never rounded (D-1).

### A.3 The cost of a plan (SPEC 6.3)

```
cost = 64 · (sample units) + 8 · (reagent units) + 1 · (buffer units)
     + 1 · (number of mixes) + 1 · (units sent to waste)
```

The weights follow e-MRCM's geometric scheme: the sample is the scarcest and dearest fluid. The
buffer is kept above 0, because a free fluid gives degenerate plans. Waste includes droplets
discarded on the way and every droplet left on the chip at the end. Two more goals are used
only for comparisons with published methods: **steps** (mixes first) and **waste** (waste
first) (D-69).

### A.4 The actions (SPEC 5.5, 5.6)

A plan is a sequence of three kinds of action:
1. **Mix(a, k, b, l)**: k units from source a with l units from source b. A source is a
   reservoir or a droplet on the chip.
2. **Output(droplet, target)**: deliver one droplet of the target's volume. This is legal only
   if the droplet's composition is within the target's tolerance.
3. **Discard(droplet)**: send a whole droplet to waste. This is used only to free storage.

The engine (`meda.core.rules`) lists every legal action of a state **in a fixed order**:
outputs first, then mixes, then discards, each group sorted by a canonical key. Two identical
droplets give one action, not two. This order matters later, because the search breaks ties
by it (F, S15).

The **step limit** caps the plan length. It is set per problem from the problem itself: per
delivery, a bound on the mixes its target needs plus one output, times 4, and never below twice
the length of a known valid plan (the "witness"). It exists for the RL agent (SPEC 8.1) and
bounds every plan, ours included.

### A.5 A worked example: why sharing matters

M = 3, sample S and buffer B. We need 2 units of 3/4 S, and 3 units of 1/6 S (E-5, example 1).

**Each target built on its own** (what most published methods do):

| Target | Steps | Sample | Buffer | Mixes | Waste | Cost |
|---|---|---|---|---|---|---|
| 3/4 S × 2 | 1 S + 1 B → 1/2 (2 units). 1 of 1/2 + 1 S → 3/4 (2 units). 1 unit of 1/2 wasted | 2 | 1 | 2 | 1 | 132 |
| 1/6 S × 3 | 1 S + 1 B → 1/2. 1 of 1/2 + 2 B → 1/6 (3 units). 1 unit of 1/2 wasted | 1 | 3 | 2 | 1 | 70 |
| **Total** | | 3 | 4 | 4 | 2 | **202** |

**Shared** (the proved optimum): make one 1/2 droplet of 2 units. Use 1 unit for the 3/4
target and 1 unit for the 1/6 target.

| Steps | Sample | Buffer | Mixes | Waste | Cost |
|---|---|---|---|---|---|
| 1 S + 1 B → 1/2 (2 units); 1 of 1/2 + 1 S → 3/4 (2 units); 1 of 1/2 + 2 B → 1/6 (3 units) | 2 | 3 | 3 | 0 | **134** |

One shared intermediate saves a third of the cost. On small multi-target problems the optimum
is typically 33-57% cheaper than building each target alone (E-5). **The whole problem is about
finding which intermediate droplets to make so that several targets can use them.** Storage
makes this harder: every intermediate you keep blocks space that a later mix may need.

### A.6 The benchmark sets

| Set | What it holds | Used for |
|---|---|---|
| `val_s1_v2` | one dilution target (2 fluids), demand 1 | development |
| `val_s2_v2` | one mixture target (3-6 fluids) | development |
| `val_s3_v2` | one target, demand 2-4 | development |
| `val_s4_v2` | 2-10 targets (MTMD scale) | development |
| `val_s5_v2` | the cells above with limited storage (2-16) | development |
| `val_emrcm_v1` | e-MRCM's setting: 3-5 reactants at 1/512, single and multiple targets | development |
| `heldout_combo_v2` | dilution, many targets, multi-demand, limited storage | never trained or tuned on |
| `test_s1_v1` … `test_s5_v1`, `test_heldout_v1` | fresh draws of the same cells, 100 per set | final results only (D-68) |
| `litbench_paper_v1`, `test_emrcm_v1`, `test_mtda_v2` | the published papers' own experiments | final results (D-70, D-97) |
| Dev subset (`notes/ablation/subset_v1.json`) | 110 val problems: s1 10, s2 10, s3 20, s4 20, s5 20, emrcm 30 | every ablation in Part F (D-98) |

Nothing in this document was tuned on a test set. Every ablation ran on the dev subset or on
the val sets.

---

## Part B. The method, built from the bottom up

The method has four layers. Each one uses the layer below it:

```mermaid
flowchart TB
    A["Layer 1: the engine (meda.core)<br/>exact arithmetic, legal actions, cost"]
    B["Layer 2: recipes<br/>ways to make ONE droplet:<br/>direct, one mix, chain, split tree, MRCM tree"]
    C["Layer 3: the sharing pass (greedy planner)<br/>target by target, picks the cheapest recipe per delivery,<br/>keeps every leftover in a pool for later targets"]
    D["Layer 4: the search (MCTS)<br/>tries the first moves one action at a time;<br/>judges each partial plan by letting layer 3 finish it"]
    A --> B --> C --> D
```

### B.1 Layer 1: the engine

The engine (`meda.core.rules`) is the referee. It never guesses or rounds.
- `legal_actions(state)` lists every legal action in the fixed order of A.4.
- `apply(state, action)` returns the next state and the exact cost of the step.
- A plan is valid only if the engine accepts every action. Every plan any part of our method
  produces is replayed through the engine, and its mixing DAG is validated (rule 7).

**Why this matters for the method.** Every layer above builds plans by calling `apply`, so no
layer can produce an illegal plan. A weak decision costs more, but it never breaks a chip rule.

### B.2 Layer 2: recipes, the ways to make one droplet

A **delivery group** is one droplet made to serve one or more deliveries of the same target
(for example 1 droplet of 4 units serving 4 deliveries of 1 unit). For each delivery group the
planner prices up to five recipes (`share._candidates`). Each recipe may use the **pool**: the
idle droplets already on the chip, left over from earlier work.

#### Recipe 1: direct
A pool droplet already within tolerance of the target is output as it is. Cost: nothing new.

*Intuition:* the cheapest possible case. A leftover made for an earlier target happens to fit.

#### Recipe 2: one mix
One mix of a pool droplet with a reservoir, or with another pool droplet, k:l with k + l ≤ M,
that lands within tolerance. For each number of deliveries served, the cheapest fluid draw is
kept (`_one_mix`).

*Intuition:* the leftover is close; one correction finishes it. A quick test prunes pairs that
cannot work: a mix is a weighted average, so the target's share of each fluid must lie between
the two inputs' shares (`_pair_could_reach`).

#### Recipe 3: chain (dilute-up chain)
Up to **3 mixes** (`CHAIN_DEPTH = 3`) worked **backwards** from the target. Each step asks: "what
droplet x, mixed with l units of fluid f (or l units of an idle droplet), gives the composition
I need?" (`dilute_up_input`, `_unmix`). The chain stops at a pure fluid or a pool droplet. At
the last level the input must already be pure or in the pool (P7). Besides pure fluids, each
step may blend with one of the **4 idle droplets nearest the target** (`BLEND_PARTNERS = 4`).
The chain with the least fluid + mix cost wins (`_chain`).

*Intuition:* most targets are a short distance from something you already have. Working
backwards from the target finds cheap ways to get there through 1-3 intermediate droplets, and
the intermediates stay in the pool for later targets. This is also a cheaper single-target
recipe than the split tree: it often uses a buffer-heavy start that saves sample (E-17, E-19).

Example: 2 units of 1/16 S on M = 4, from an empty pool. Work back from the target: 1/16 = 1
unit of x with 3 units of buffer, so x = 1/4; and 1/4 = 1 unit of S with 3 of buffer, which is
pure at the bottom. The chain is S 1 + B 3 → 1/4 (4 units), then 1 unit of 1/4 + B 3 → 1/16 (4
units). Cost 64 + 6 + 2 mixes = 72. The 3 units of 1/4 left over stay in the pool, where a
later target near 1/4 can use them.

#### Recipe 4: split tree
The classical construction (`tree.build`): for a denominator D = e₁·e₂·…, split the target into
an equal-parts blend of e pieces, each with denominator D/e, and build each piece recursively.
For example 3/16 S + 5/16 R + 1/2 B at M = 8: pieces (3, 5, 0)/8 and pure B; mix S 3 + R 5,
then mix that 1:1 with B. When a split cannot hold the volume needed, a **dilute-up** step (one
mix of a built droplet with a pure fluid) or a **blend** of two built droplets is used instead,
with up to `MAX_EXTRA_STEPS = 4` such steps (iterative deepening, so the shortest is found
first). Any piece already in the pool is taken from there (`PlanBuilder.reuse`). The search for
a recipe has a budget of `SEARCH_BUDGET = 20,000` expansions.

*Intuition:* this is the recipe that **always works**. It builds any reachable composition from
pure fluids only. It is the safety net: without it, the method has no plan at all on 77 of 110
dev problems (E-114).

#### Recipe 5: MRCM tree
MRCM's search (Liang et al., ASP-DAC 2019) over mixing trees for the exact aim, with each pool
droplet offered as a free child, the way e-MRCM shares droplets (`mrcm_droplet`). Each mix can
blend several pure fluids and up to two intermediate children in one T-unit model. The cheapest
tree is chosen by fluid cost, then mixes, then waste. If the tree would take more from a pool
droplet than it holds, that offer is withdrawn and MRCM searches again (`_overdrawn`). The
recipe is absent when the target's denominator has a prime factor above M, when more than M
units are needed, or when MRCM's search runs over its budget (`mrcm.SEARCH_BUDGET =
2,000,000` candidate children).

*Intuition:* MRCM optimises the fluid cost of one droplet's whole tree at once, which the
chain (3 steps) and the split tree (fixed structure) cannot. It is strongest on multi-fluid
mixtures. Adding it to the planner made the planner 11% cheaper and removed every win MRCM and
e-MRCM had over us (E-57).

#### How the five fit together
| Recipe | Uses the pool? | Always applies? | Strength |
|---|---|---|---|
| direct | yes | no | free when a leftover fits |
| one mix | yes | no | one cheap correction |
| chain | yes | no | short, cheap paths; intermediates stay for later |
| split tree | pieces only | **yes** (any reachable target) | the safety net |
| MRCM tree | yes (as free children) | no (smooth denominators, budget) | best fluid cost on mixtures |

**How often each recipe is used** (the planner alone on all 322 val problems, 978 delivery
groups; plain base / with MRCM; E-113):

| Recipe | Legal in | Wins when legal | Median saving over the next best |
|---|---|---|---|
| direct | 0% | – | – |
| one mix | 5% | 87% / 78% | 0.0% (a depth-1 chain ties it) |
| chain | 47% / 46% | 89% / 78% | 37% |
| split tree | 100% (the only legal recipe in 511 / 241 groups) | most of the rest | – |
| MRCM tree | 73% | 43% | 43% |

**Tolerant targets.** For a target with tolerance ε, the recipes aim at the composition within
ε with the **smallest reachable denominator** (`tree.aim`, FacDA's ratio transformation). A
smaller denominator means a shallower recipe. "Direct" and "one mix" still accept anything
within ε.

### B.3 Layer 3: the sharing pass (our greedy planner)

The sharing pass (`share._run`) builds the plan **one target at a time, one delivery group at a
time**, on one chip:

```mermaid
flowchart TB
    S["Start: a state (empty chip, or any mid-plan state)<br/>pool = every droplet on the chip"]
    O["Pick the next target in the chosen order"]
    G["Next delivery group of that target:<br/>build every recipe on a COPY of the plan"]
    P["Price each copy: marginal cost per delivery<br/>= (cost after - cost before) / deliveries served"]
    K["Keep the cheapest copy.<br/>Ties: more deliveries, then fewer actions"]
    L["Leftovers join the pool"]
    D{"Target done?"}
    E{"All targets done?"}
    F["Finished plan"]
    S --> O --> G --> P --> K --> L --> D
    D -- no --> G
    D -- yes --> E
    E -- no --> O
    E -- yes --> F
```

The details, each a decision justified in Part F:
- **Marginal cost per delivery** (P8). A recipe is priced by everything it adds (fluids, mixes,
  forced discards), divided by the deliveries it serves. This makes a big droplet serving 4
  deliveries comparable with a small one serving 1.
- **Deliveries per droplet** (P9). Each recipe is tried at the most deliveries one droplet can
  serve (min(demand left, ⌊M / droplet volume⌋)) and at 1. Nothing in between is tried.
- **Leftovers stay** in the pool while storage allows. They are not wasted, which is the source
  of sharing.
- **Eviction** (P11). When a mix needs room and the chip is full, the idle droplet **furthest
  from every open target** (L∞ distance), then the smallest, goes to waste first. So a recipe
  that fits an empty chip always fits.
- **Target orders** (P1, P2). Greedy choices depend on which target goes first. The pass runs
  up to **4 orders** and keeps the cheapest plan: *given* (as listed), *dear* (highest fluid
  cost per unit first), *cheap* (lowest first), and *near* (nearest neighbour from the dearest,
  by L∞ distance). Identical orders run once.

**Two ways it is used:**
- `share_plan(instance)`: from the empty chip. Never dearer than the classical constructions,
  which it also tries (P17). This is our planner baseline.
- `finish_from(state)`: from **any** state, with every droplet on the chip in its pool, on a
  relaxed step limit (100,000) because it answers "what would finishing cost from here?" (F7).
  This is what the search calls at every leaf.

**With or without the MRCM recipe.** The **plain pass** has recipes 1-4. The **greedy MRCM
pass** (`share_mrcm`) has all 5. MRCM's mixing models are cached per problem, so the first call
fills the cache and is slow, and later calls are fast (`_CachedSearch`).

**Why the planner alone is not enough.** It is greedy: it prices one delivery group at a time
and cannot see that a dearer droplet now would serve three targets later. It also only knows
its five recipes, so it cannot invent an intermediate that is not a step of some target's own
recipe. Both weaknesses are what the search fixes (Part D).

### B.4 The leaf finisher: which pass the search uses, per problem

The search needs a finisher at every leaf. Two are available, with different strengths:

| Finisher | Quality | Speed |
|---|---|---|
| greedy MRCM pass (5 recipes) | better (E-61: 10.0% below our best planner on set C inside the search) | usually under 1 s per leaf, but 9-400 s on 4-5-fluid mixtures (E-67, E-69) |
| plain pass (4 recipes) | worse | milliseconds to seconds |

Method-v3 uses the **switch** finisher (`search_check.SwitchFinish`, D-75), one finisher per
problem:
1. Every leaf is finished by **greedy MRCM**.
2. The root's finish is left out of the timing, because it fills MRCM's cache and is always
   slow (F6).
3. If MRCM's leaf finishes take more than **20 s on average**, counted over at least **3
   leaves**, the problem switches for good to the **tiered** finisher (F3, F4). The test is
   `leaf_seconds > 20 × max(leaves − 1, 3)`. One finish over 60 s therefore switches at once.
4. **Tiered** (`TieredFinish`): every leaf gets the plain pass, and also greedy MRCM while MRCM
   has used at most **half** of the time since the switch (F5). The cheaper answer counts.

*Intuition:* on most problems MRCM is fast, and the search should see only MRCM-valued leaves.
Mixing two finishers in one tree makes the values inconsistent and the search worse (E-72). On
the few problems where MRCM takes tens of seconds a leaf, the search would see only a handful of
leaves in 900 s (34 leaves on average at N 4-5, E-69). There, the plain pass keeps the search
fed with thousands of leaves, and MRCM still checks some of them.

### B.5 Layer 4: the search

The search is Monte Carlo tree search in the PUCT form (AlphaZero's), adapted to a
deterministic, one-player problem that minimises cost (`search_check.Search`).

#### The tree
- A **node** is a state of the chip partway through a plan: the actions so far, the droplets on
  the chip, the demand left.
- An **edge** is one legal engine action (a Mix, an Output or a Discard). The search moves in
  single actions, not in recipes (S20).
- Each node keeps, per child: the visit count N(i), the total value W(i), and its prior P(i).

#### What a leaf is worth
When the search reaches a node it has not seen, it **expands** it with one call to the leaf
finisher (`Search.leaf`):

```
finish = finisher(state)                      # the sharing pass from this state
cost   = (cost of the actions so far) + (cost of the finish)
value  = max(−1, (c0 − cost) / c0)            # c0 = cost of the root's own finish
```

- The value is positive if this partial plan plus its finish is cheaper than finishing at the
  root, 0 if equal, negative if dearer. A value of +0.1 means "10% cheaper than the root's
  finish" (S6).
- The value is floored at −1 (S7). This matters only for plans more than twice as dear as the
  root's.
- If the finish is a complete plan that fits the step limit, it is **offered as an answer**
  (`_offer`). The search keeps the cheapest plan seen anywhere, at any leaf (S13). A finish
  that does not fit the step limit still sets the leaf's value but is not offered (S14).
- A node whose state is finished (all demand met) is worth its own cost's score and is
  offered too. A dead end (no finish found, or the episode cut off) is worth −1 (S8).

#### Choosing which child to try: PUCT
At a node with children i = 1…n, the search picks the child with the highest

```
score(i) = Q(i) + C_PUCT · P(i) · √(N + 1) / (1 + N(i))
```

- Q(i) = W(i)/N(i), the **mean** value of the leaves below child i (S9). For a child not yet
  visited, Q(i) = the node's own value, that is "as good as finishing from here" (S10).
- **P(i) = 1/n**, a flat prior (S4). We have no network: every legal action is equally likely
  a priori.
- N = the visits of the node. **C_PUCT = 1.5** (S3).
- **Ties** go to the first action in the engine's order: outputs, then mixes, then discards
  (S15). With a flat prior, every unvisited child ties, so this order decides what is tried
  first.

*Intuition:* the first term exploits (go where the finishes were cheap). The second explores
(try children that were tried little). With a flat prior, exploration is spread evenly, and
C_PUCT sets how much it weighs against the values.

#### One simulation
```mermaid
flowchart LR
    R["Root"] --> S1["Select the child with the highest score<br/>(repeat down the tree)"]
    S1 --> X{"Child seen before?"}
    X -- yes --> S1
    X -- "no" --> E["Expand: apply the action in the engine,<br/>finish the plan with the leaf finisher,<br/>value = (c0 − cost) / c0, offer the plan"]
    E --> B["Back up: add the value to W and 1 to N<br/>on every edge of the path"]
```

Each simulation makes exactly one new node and one leaf finish. The time of a search is almost
all leaf finishes.

#### Committing moves
After **256 simulations** (S2), the search **commits** the most-visited child of the root as
the plan's next action (S12). That child becomes the new root, the tree below it is kept and
everything else is dropped. The search then runs 256 more simulations from there, and so on,
until the root is a finished plan or the time runs out.

*Intuition:* the search spends its effort where it matters most, the first decisions, and
moves on. Later decisions are left to the finisher at first, and come under search as the root
moves down. On large problems the tree commits only a few moves in 900 s (a median of 5 on
s4-s5, E-106). There the method is "a few searched moves plus the finisher's plan", and that is
enough to beat the planner on most problems (Part D).

#### The answer
The answer is the **cheapest whole plan seen anywhere**: at any leaf finish, at any point in
time (S13). It is never dearer than the first plan or the root's finish. The search records a
**trace**: (CPU second, cost) each time the best plan improves, so its cost at any earlier
budget can be read off one run.

#### Start, budget and stop
1. **First plan** (S19). Before the root, the plain pass from the empty chip gives a whole plan
   in milliseconds (seconds on 7-10 targets). So a plan exists at once.
2. **Root.** The root is expanded with the switch finisher, which is greedy MRCM from the empty
   chip. Its cost sets **c0**, the scale of every value (S6). The first plan does not change
   the scale, so it does not change the search itself.
3. **Budget: 900 s of CPU time** (S16, S17). CPU time used by this process, not wall time, so a
   busy shared machine does not change the result (D-78). The deadline is checked between
   simulations, so a single long finish can run past it (S18).
4. **Stop** when the committed plan is complete or the time is up. Leftover time is not used
   (S23).

### B.6 Everything in one table: method-v3

| Part | Setting | Where |
|---|---|---|
| Search | PUCT MCTS, flat prior, ties in the engine's order | `search_check.Search`, `kind="uniform"` |
| Simulations per committed move | 256 | `bench.METHOD["sims"]` |
| Exploration constant | C_PUCT = 1.5 | `search_check.C_PUCT` |
| Leaf value | (c0 − cost)/c0, floor −1; dead end −1 | `Search.leaf`, `Search.score` |
| Backup | mean of leaf values | `Search.simulate` |
| Move played | most-visited child; tree below kept | `Search._descend` |
| Answer | cheapest whole plan seen anywhere | `Search._offer` |
| First plan | plain pass from the empty chip, before the root | `first_plan=True` |
| Leaf finisher | switch: greedy MRCM, then tiered if MRCM averages > 20 s over ≥ 3 leaves; MRCM time share 0.5 | `SwitchFinish`, `SWITCH_MEAN`, `SWITCH_MIN_LEAVES`, `TIER_SHARE` |
| Planner (inside every finish) | sharing pass, 4 target orders, greedy (no lookahead) | `share.finish_from` |
| Recipes | direct, one mix, chain (depth 3, 4 blend partners), split tree (4 extra steps, budget 20,000), MRCM tree (budget 2,000,000) | `share._candidates`, `tree`, `mrcm` |
| Budget | 900 s CPU per problem | `bench.METHOD["seconds"]`, `CLOCK = time.process_time` |
| No network, no portfolio, no restarts | | `search="uniform"`, `portfolio=False`, `grow=1` |

---

## Part C. One run, start to finish

Take a problem with 4 targets on M = 8, storage 10.

| CPU time | What happens |
|---|---|
| 0.01 s | **First plan:** the plain pass from the empty chip. Best plan = its cost, say 1,000. Trace: (0.01, 1000). |
| 0.5 s | **Root:** greedy MRCM finishes from the empty chip (fills MRCM's cache). Its cost, say 920, becomes c0 and the best plan. Root value = 0. |
| 0.5-30 s | **Simulations 1-256 at the root.** The untried first actions (say 150 mixes and outputs) all score the same (Q = 0, the root's value, plus the same exploration term), so they are tried in the engine's order. Each try = apply the action + one MRCM finish. A child whose finish is cheaper than 920 gets a positive value, and the search goes back into it before trying the rest, expanding its children in turn. Each cheaper finish found anywhere becomes the new best plan. |
| 30 s | **Commit:** the most-visited first action is played. Its subtree is kept. |
| 30-900 s | The same for the 2nd action, the 3rd, … The switch finisher watches MRCM's speed; on this problem it stays fast, so every leaf is MRCM-valued. |
| 900 s | **Stop.** The answer is the cheapest plan seen, say 840 found at 210 s. Trace e.g. (0.01, 1000), (0.5, 920), (4.2, 880), (210, 840). |

Typical numbers from the final runs (E-101): the search first beats our best planner after a
median of 9 s, and finds its final plan after a median of 71 s. On many-target problems the
final plan comes later (median 367 s on s4, 313 s on held-out), which is why the budget is
900 s and not 60 s.

---

## Part D. Why it works

### D.1 The planner's weakness is myopia, not its building blocks
With a flat prior and planner finishes, lookahead found a cheaper plan than our best planner on
20 of 23 small problems where the planner was more than 2% above the proved optimum, and reached
the optimum on 13 (E-33). At full size (stages 3-5) it was below the best planner on 85 of 99
problems, 16% cheaper on average (E-36).

### D.2 The gain is lookahead, not just more time
Given the same 900 s, restarting the planner with random choices gains only 1-2%, while the
search stays about 14% cheaper (E-37). So the search finds plans that a planner cannot find by
trying harder.

### D.3 The search invents shared intermediates the planner cannot make
On the val sets the search was cheaper than every planner run and its own root finish on 211 of
322 problems (method-v2, E-78). **192 of
those 211 wins (91%) reuse a "novel" intermediate**, a droplet that none of the planner runs
nor the root's finish makes. Only 2 of 98 ties have one (E-78). Of 253 novel intermediates, 247
(98%) are made by no target's own recipe (E-80). So they are droplets built for several
targets at once. And they **cause** the gains: finishing just after one novel move instead of
just before explains at least half of the search's gain on 46 of 59 problems (78%) (E-80).
Example: on `val_emrcm-0007` the search makes (1, 2, 1)/4 ×4 units and uses it in 3 later
mixes, for a plan of 147 against 734 for every planner run (E-78).

Why the planner cannot find these: it builds one delivery group at a time from its five
recipes. A droplet that is not a step of any one target's recipe is outside its space by
construction. The search moves in single engine actions, so any mix is reachable, and the
finisher tells it at once whether that mix pays off later.

### D.4 A better finisher makes the search better, not redundant
- Swapping our plain pass for MRCM at the leaves took the search on MRCM's own best problems
  from 0.674 to 0.522 of our planner (E-55).
- Over a stronger planner, the search added more, not less: 8.4% below it vs 3.7% before (E-59,
  E-60).
- The greedy MRCM finisher beat the lookahead finisher inside the search (0.900 vs 0.916 of the
  new best planner), because each greedy finish is 2.5× faster, so the search sees more leaves
  and its own branching covers what lookahead would roll out (E-61).

### D.5 A network does not help here
Every attempt to guide the search with a learned network failed or added nothing:
- A network prior trained on the planner steers the search back towards the planner's moves
  (E-33: 16 vs 20 below the planner).
- At full size the prior gives no speed gain on stages 3-5 (E-39).
- A value head cannot judge full-size problems or dead ends, even after four rounds of expert
  iteration and an AlphaZero-style loop (E-40, E-42, E-43, E-45 to E-50).
- The network cannot narrow the search's moves (E-82).

The planner's finish is a much better judge than any network we trained, so the method uses it
and a flat prior.

---

## Part E. How we got here

| Version | What it was | Why it changed | Evidence |
|---|---|---|---|
| RL agent (PPO) | A learned policy that picks one action at a time | It learned to give up, then plateaued; it could copy the planner but not beat it | E-9 to E-27 |
| Planner | Sharing pass: chain + split tree, then + MRCM recipe | Myopic; misses cheap shared intermediates | E-17, E-28, E-57 |
| Search over planner finishes | MCTS, finishes at the leaves | Beat the planner (lookahead is real) | E-33, E-36, E-37 |
| + network | Prior and value from a trained net | No help, or worse | E-33 to E-54, E-82 |
| method-v1 | Flat-prior search, greedy MRCM finisher, plus the best of 4 planner runs | The "best of 5" read as a portfolio trick (user); MRCM finishes starve on 4-5-fluid mixtures | E-61, E-64, E-67 |
| Pilots A, A2 | Switch finisher on one slow leaf / both finishers in one tree | Too eager / mixing finishers loses quality | E-69, E-72 |
| method-v2 (pilot A3) | Switch per problem on MRCM's average leaf time | Passed | E-73, E-74 |
| **method-v3** | v2's search **alone** (no planner runs), a plain-pass first plan, CPU-time budget | The search alone carries every published-method verdict; the first plan removes the "no plan yet" gap | E-75, E-76, D-78, D-79 |
| Frozen | D-83 | Remaining s4-s5 losses are depth (0-2 searched moves on 22-174-step plans), not time or the finisher | E-79, E-81, D-83 |

**Tried and dropped** (each is a negative result the paper can report):
- **Planner jumps** (the planner's next recipes as single search moves): no gain, slower (E-70).
- **Leftover time** (search again with more sims when finished early): 8 of 120 cheaper, below
  its bar (E-95).
- **Lookahead finisher** inside the search: slower and dearer than greedy (E-61).
- **More target orders** inside the search: no gain, dearer on mixtures (E-111).
- **The 4 planner runs as part of the method**: not needed for any published-method verdict
  (E-75). They stay as baselines.

---

## Part F. Every decision, justified

**How a number is justified (D-101).** A number is swept well past its value and read in one
of three ways:
- **(a) converged / flat optimum:** the curve flattens at or before our value, or our value
  sits at the bottom of a flat region.
- **(b) time trade:** a larger value is still cheaper somewhere, but inside the full method at
  the same 900 s it gains nothing, or it costs plans.
- **(c) argued or cited:** a choice that is part of the task, or standard practice, or not
  tunable.

**Reading rules (D-98, D-101).**
- Every run is compared per problem with method-v3 run in the same file. The ratio is the cost
  of the run divided by v3's cost, as a mean and a 95% bootstrap CI.
- *Level* means the CI contains 1, or the mean lies inside the noise band. Otherwise the run
  is *better* or *worse*.
- The noise band (D-98) is per group: s1-s2 6.3%, s3 0.25%, s4-s5 1.6%, emrcm 6.3%. It comes
  from J1's runs, random tie-breaking included.
- Saturation point = the smallest value from which no larger value is more than 0.5% cheaper.
- Identical runs agree within 0.2% (E-106), so one run per problem is enough.

### F.1 The search (S)

| ID | Decision | Ours | Why (intuition) | Evidence | Case |
|---|---|---|---|---|---|
| S1 | Use a tree search to spend the time | PUCT MCTS | Lookahead finds what the greedy planner cannot | Random restarts of the planner for 900 s: 1-2% gain; the search: 14% (E-37). Below the best planner on 85/99 full-size problems (E-36). **Beam search not compared (J4 not run)** | (a) vs restarts; open vs beam |
| S2 | Simulations per committed move | 256 | Enough to rank first moves; few enough to commit several moves in 900 s | Curve 32-2048 (E-110): 32 / 64 / 128 are 2.6 / 2.3 / 0.9% dearer (s4-s5 1.7-2.3%, CIs above 1); 512 / 1024 / 2048 are 1.7 / 0.5 / 0.3% dearer. 256 has the lowest mean | (a) flat optimum |
| S3 | Exploration constant | C_PUCT 1.5 | Balance between cheap finishes and untried moves | Curve 0.5-8 (E-117): 0.5 / 1 / 3 / 8 are 1.4 / 1.5 / 1.0 / 2.4% dearer, all level; 8 worse on s4-s5 (1.9%) | (a) flat optimum |
| S4 | Prior | flat (1/n) | No network helps; a trained prior steers back to the planner | E-33 (net 16 vs flat 20 below the planner), E-36 (85 vs 83, ratio 0.842 vs 0.832), E-39 (no speed gain on s3-s5), E-59, E-82 | (a) ablation |
| S5 | Leaf value from a planner finish | `finish_from` | The finish is a real plan, so its cost is an exact upper bound on what is reachable | Network value instead: 29/99 below the planner, 47 unfinished (E-36); value heads fail in E-40, E-43, E-45 to E-50 | (a) ablation |
| S6 | Value scale | (c0 − cost)/c0, c0 = root's finish | Relative to the best plan at the start; unit-free across problem sizes | Standard normalisation; not compared with another scale (J3) | (c) |
| S7 | Value floor | −1 | Very bad leaves should not dominate the means | Matters only for leaves over 2× the root's cost; not varied (J3) | (c) |
| S8 | Dead end value | −1 | A dead end is at least as bad as the worst finished plan | Not varied (J3) | (c) |
| S9 | Backup | mean | Standard PUCT; the mean rates a move by its typical finish, not one lucky leaf | Not compared with a max backup (J3). The answer is the cheapest plan seen in any case (S13), so a max would change which moves are committed, not which plans are kept | (c) open |
| S10 | Value of an unvisited child | the parent's value | "As good as finishing from here": unknown moves are neither favoured nor punished | Not varied (J3) | (c) |
| S11 | Root value | 0 | The root's finish has cost c0 by definition | Construction | (c) |
| S12 | Move committed | most-visited child, subtree kept | Standard; visits are robust to one noisy leaf | Not compared with "cheapest plan through it" (J3) | (c) |
| S13 | Answer | cheapest whole plan seen anywhere | Anytime: never worse than any plan found | Construction; the search is never dearer than its first plan | (c) |
| S14 | A finish over the step limit | value used, plan not offered | The plan must be legal; the value still says what finishing would cost | Counted in the records, not yet reported | (c) |
| S15 | Tie-breaking | engine order: outputs, mixes, discards | Outputs end deliveries early; discards are rarely useful | Random tie-breaking is 2.9-3.4% dearer (emrcm 5.5-6.3%) (E-106). Part of the method | (a) ablation |
| S16 | Time budget | 900 s CPU | Many-target problems need minutes to the final plan | Not converged: from 600 to 900 s s3-s5 are still 0.8-1.2% cheaper, the gain halving per doubling; s1 converged by 120 s, s2 by 300 s (E-112). 60 s also reported (Q-139) | (c) chosen budget |
| S17 | CPU time, not wall time | `time.process_time` | A shared machine must not change results | Identical runs within 0.2% (E-106); under load, CPU time keeps 395 leaves vs 119 on wall time (D-78) | (a) |
| S18 | Deadline checked between simulations | | A finish cannot be stopped midway | 32 of 1,815 final runs pass 990 s, max 2,442 s (E-112). Stated as a threat to validity | (c) stated |
| S19 | First plan before the root | plain pass | A plan at once; the root's MRCM finish can take minutes | Without it some s2-s3 problems had no plan for up to 300 s (E-76). It does not change the search (c0 comes from the root) | (a) |
| S20 | Moves = single engine actions | every legal Mix, Output, Discard | Any intermediate is reachable, so novel shared droplets can be found | Planner recipes as moves gave no gain (E-70). 91% of wins use a novel intermediate (E-78) | (a) ablation |
| S21 | No transpositions | each move order is its own node | Simplicity; deterministic tree | Not measured how often states repeat (J3) | (c) |
| S22 | No portfolio of planner runs | search alone | The method must not be "best of 5 heuristics" | The search alone carries every published-method verdict (E-75) | (a) |
| S23 | Leftover time not used | `grow=1` | | Searching again with more sims: 8/120 cheaper, below its bar (E-95) | (a) ablation |

### F.2 The leaf finisher (F)

| ID | Decision | Ours | Why | Evidence | Case |
|---|---|---|---|---|---|
| F1 | Greedy MRCM pass as the finisher | `share_mrcm`, k = 0 | Best quality per second | vs plain pass: 0.900 vs 0.963 of the best planner on set C; vs lookahead-3 + MRCM: 0.900 vs 0.916 (E-60, E-61) | (a) ablation |
| F2 | Switch to tiered where MRCM is slow | `switch` | Keep MRCM-valued trees where MRCM is fast; keep the search fed where it is slow | v1 had 34 leaves at N 4-5; A3 0.927 of v1 there [0.904, 0.949], level elsewhere (E-74). Switching on one slow finish (A) or mixing finishers (A2) loses on N3 and s5 (E-69, E-72) | (a) ablation |
| F3 | Switch threshold | 20 s mean | Separates N 4-5 (24+ s a leaf) from the rest (mostly < 5 s) | 5 s 1.001, 10 s 0.998, 40 s 1.028 (emrcm 1.053) of v3, all level, on the 42 problems where it fires (E-116); offline 10-20 s keep the whole gain (E-73) | (a) flat optimum |
| F4 | Leaves before the switch can fire | 3 | One slow finish must not decide | 1 leaf 0.994, 10 leaves 0.999, level (E-116) | (a) flat |
| F5 | MRCM's time share after the switch | 0.5 | Half for quality, half for leaves | 0.25: 0.995, 0.75: 1.017, level (E-116) | (a) flat |
| F6 | Root's finish left out of the average | | It fills MRCM's cache and is always slow | Argued (N3: 37 s at the root, then ~0.5 s a leaf, D-72) | (c) |
| F7 | Finish on a relaxed step limit | 100,000 | It answers "what would finishing cost"; legality is checked when the plan is offered | Argued; linked to S14 | (c) |
| F8 | The finisher's cost is the engine's | | | Equal on 210 of 210 finishes; regression test (E-103) | (a) check |

### F.3 The planner (P)

| ID | Decision | Ours | Why | Evidence | Case |
|---|---|---|---|---|---|
| P1 | Target orders | 4 rules, cheapest plan kept | Greedy choices depend on the order | Planner alone: best of 36 orders is 4.2% cheaper on > 4 targets (E-109). Inside the method +4 / +12 orders are 0.8 / 1.0% dearer (fewer leaves; emrcm 2.6-3.6% dearer) (E-111). The search makes up the order gap | (b) |
| P2 | Which rules | given, dear, cheap, near | Cheap, diverse heuristics: problem order, value order both ways, similarity chain | Fewer is worse: best single rule 5.7-8.1% dearer, best pair 2.4-5.3% (E-109). Other rules not compared | (c) + partial |
| P3 | One target at a time | | Keeps the pass simple and fast | Not compared with interleaving. The search moves in single actions and can interleave targets itself | (c) |
| P4 | Recipe set | direct, one mix, chain, split tree, MRCM | Each covers a case the others miss (B.2) | Planner drop-one: no chain 12.9%, no split tree 19.1%, no MRCM 20.9% dearer (E-113). **In the method:** no chain 6.1%, no MRCM 13.4% dearer, **no split tree = no plan on 77/110** (E-114). Direct is never legal on these sets; one mix always ties a chain (both 1.000, E-113): argued as the 0- and 1-mix cases | (a) + (c) |
| P5 | Chain depth | 3 | Short chains are fast; deeper ones are much slower | Planner: 1 / 2 / 4 / 5 / 6 = 1.129 / 1.067 / 0.953 / 0.891 / 0.834 at 0.07 / 0.14 / 10 / 84 / 320× the time (E-113). **In the method at equal time (900 s):** 1 / 2 / 4 / 5 = 1.062 / 1.039 / 0.983 / 0.979; depth 4 level; depth 5 has no plan by 900 s on 12/110, first plan 23.7 s on s4-s5, runs up to 25,727 s. Depth 3 is the deepest that always plans in under 1 s (E-115). User kept 3 (2026-11-21) | (b) |
| P6 | Blend partners per chain step | 4 nearest | Each partner branches at every step | Planner: within 0.8% of every droplet; saturates at 4 (MRCM base). In the method: 2 is 1.9% dearer on s4-s5; 8 is 1.3% dearer, level (E-118, E-119) | (a) flat |
| P7 | A chain's last input is pure or in the pool | | Pruning: an unbuilt input would need its own recipe | Not ablated | (c) |
| P8 | Greedy rule | least marginal cost per delivery; ties: more deliveries, fewer actions | Makes droplets of different sizes comparable | Not compared with total cost or cost per unit | (c) |
| P9 | Deliveries per droplet tried | the most and 1 | The extremes cover sharing and flexibility | Counts in between not tried | (c) |
| P10 | One-mix ranking | least fluid drawn | Fluid is the dominant cost | Mixes and waste are counted later in the marginal cost; not compared | (c) |
| P11 | Eviction | furthest idle droplet, then smallest | Keep what later targets can use | Not compared with another rule | (c) |
| P12 | Lookahead | none in the finisher (k = 0) | Faster finishes give more leaves | k = 2-10 within 0.04% in the planner, k = 1 0.6% dearer (E-109); inside the search greedy beats lookahead (E-61) | (a) |
| P13 | Tolerant targets aim at the coarsest reachable composition | | Shallower recipes; FacDA's transform | Argued (cited) | (c) |
| P14 | Split tree extra steps | 4 | Room for mixtures and tight storage | 1-8 give identical plans on all 322 val problems (E-118) | (a) flat |
| P15 | Split tree budget | 20,000 | Deterministic stop | Never runs out on 322 val problems (E-109) | (a) non-binding |
| P16 | MRCM budget | 2,000,000 | Bounds MRCM's search | Binds on 114/120 mixtures. Planner alone: 4× 5.6%, 16× 8.3% cheaper (mixtures 20%), at 2.5× / 8.5× the time on mixtures (E-118). **In the method at 900 s:** 4× 1.003, 16× 0.991, level; 16× runs to 8,382 s; s3 3.4% cheaper at both (E-119) | (b) |
| P17 | `share_plan` never dearer than the constructions | | Safety | Construction (`finish_from` does not need it: the search keeps the first plan) | (c) |

### F.4 The problem and the engine (E): fixed before the method

| ID | Decision | Ours | Why | Evidence | Case |
|---|---|---|---|---|---|
| E1 | Two-input k:l mixes, k + l ≤ M | SPEC 1.3 | The MEDA operation; n-input published mixes are replayed as chains (D-29) | Task definition | (c) |
| E2 | Cost weights | 64 / 8 / 1, mix 1, waste 1 | e-MRCM's geometric scheme; buffer > 0 avoids degenerate plans | Fluid weights cited (e-MRCM). Mix = 1 and waste = 1 are our choice. Results are also reported under steps-first and waste-first goals (E-91). **Weight sensitivity (J8) not run** | (c) open |
| E3 | Step limit | depth rule, floor 2× witness | Set for the RL agent | Not checked whether it cuts off cheaper plans (J8 has ×0.75 and ×2, not run) | (c) open |
| E4 | No merging of two droplets of the same composition | default | A merge changes no composition | Default, not argued further | (c) |
| E5 | Partial takes, min mix 2, min droplet 1 | chip config | MEDA platform assumptions | Cite the MEDA papers (SPEC 15) | (c) |
| E6 | Every droplet on chip counts toward storage | SPEC 5.6 | The mix result needs a cell too | Task definition; the literature's "k storage units" ≈ our k + 2 | (c) |
| — | Exact arithmetic, illegal instead of rounded | D-1, D-3 | Exact targets need exact compositions; exact search needs exact costs | Rule 2 | (c) |

### F.5 Evaluation (V)

| ID | Decision | Ours | Evidence | Case |
|---|---|---|---|---|
| V1 | Set sizes | 40 per val set, 100 per test set | At n = 20 the verdict matches the full set in most cells; MTMD s2-s3 is fragile (E-112) | (c) |
| V2 | Verdict rule | beats = CI of the mean ratio below 1 **and** ≤ 10% losses; ≥ 10 problems | At 5% / 10% / 20% loss thresholds no cell becomes a loss; 13 of 46 move between level and beats (E-112) | (c), robust |
| V3 | Each published method judged on its own goal | D-69 | Fairness, argued | (c) |
| V4 | Answer key | exact search 60 s / 1M nodes, counted only when proved | Proved optima are exact | (c) |
| V7 | One run per problem | | Identical runs within 0.2% (E-106) | (a) |
| V8 | Time | ours at 900 s and 60 s, others at their own time | Reported, not a bar; the search is slower than every baseline and trades CPU minutes for cost (E-101) | (c) |

### F.6 The curves at a glance

**Simulations per move** (dev subset, 900 s, mean cost / v3; E-110):

| sims | 32 | 64 | 128 | **256** | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|
| all | 1.026 | 1.023 | 1.009 | **1** | 1.017 | 1.005 | 1.003 |
| moves committed (median) | 18 | 13 | 10 | 6 | 3 | 1 | 1 |

**C_PUCT** at 256 sims (E-117):

| C_PUCT | 0.5 | 1 | **1.5** | 3 | 8 |
|---|---|---|---|---|---|
| all | 1.014 | 1.015 | **1** | 1.010 | 1.024 |

**Chain depth inside the method, cost at the same 900 s** (E-115):

| depth | 1 | 2 | **3** | 4 | 5 |
|---|---|---|---|---|---|
| all | 1.062 | 1.039 | **1** | 0.983 | 0.979 (98 of 110 have a plan) |
| first plan, s4-s5 (median s) | 0.1 | 0.1 | 0.2 | 3.0 | 23.7 |

**Recipes taken out of the whole method** (E-114):

| removed | chain | MRCM tree | split tree |
|---|---|---|---|
| mean cost / v3 | 1.061 | 1.134 | no plan on 77 of 110 |

**MRCM budget and blend partners inside the method, cost at 900 s** (E-119):

| setting | MRCM 4× | MRCM 16× | blend 2 | blend 8 |
|---|---|---|---|---|
| all | 1.003 | 0.991 | 1.010 | 1.012 |

**Finisher switch**, on the 42 problems where it fires (E-116):

| Switch at (mean s per leaf) | 5 | 10 | **20** | 40 |
|---|---|---|---|---|
| all 42 | 1.001 | 0.998 | **1** | 1.028 |

| Leaves before it can fire | 1 | **3** | 10 |
|---|---|---|---|
| all 42 | 0.994 | **1** | 0.999 |

| MRCM's time share after it | 0.25 | **0.5** | 0.75 |
|---|---|---|---|
| all 42 | 0.995 | **1** | 1.017 |

**Time budget** (final B1 records, cost(t) / cost(900 s), fluid goal; E-112):

| | 300 s | 600 s | 900 s |
|---|---|---|---|
| s3 | 1.012 | 1.008 | 1 |
| s4 | 1.026 | 1.009 | 1 |
| s5 | 1.030 | 1.012 | 1 |

### F.7 What the method achieves (final runs, test sets, nothing tuned on them)

- **Against our own best planner** (best of 4 runs; E-91): s1-s3 never dearer under fluid or
  steps (fluid 0.868 / 0.880 / 0.926). On s4 the method is cheaper on 68 of 100 problems, level
  on 14 and dearer on 18 (fluid, 0.954). On s5 it is cheaper on 58 of 105, level on 38, dearer on
  9 (0.921). On held-out it is cheaper on 59 of 100, level on 15, dearer on 26 (0.975).
- **Against 16 published methods, each on its own goal** (E-91): beats 12, level with 3 (NFSP,
  MTWM, SIMOP), too few problems for 1 (Dong). Against MTDA: never dearer on 1,494 problems and
  on all 564 of its own protocol (E-107, E-108).
- **Distance to proved optima** (fluid): s1 6.0%, s2 2.5%, s3 0.4%, s5 6.6% above, where
  proved (E-91).

---

## Part G. What a reviewer could still question

**Not run (the runs are built in `scripts/ablation.py`):**
1. **"Why MCTS and not beam search?"** (S1). J4 (`beam1`, `beam4`, `beam16`, the same finisher
   and time) is built but not run. Today the only comparison is random restarts (E-37).
2. **"Why a mean backup for a min-cost problem?"** (S6-S10, S12, S21). J3 (max backup, value
   scale, floor, dead-end value, first-play value, which move to commit, no Discard) is built,
   not run. These are cited as standard PUCT today.
3. **"Do the wins depend on the cost weights or the step limit?"** (E2, E3). J8 (fluid weights
   16 / 256, mix 0 / 4, waste 0 / 4, step limit ×0.75 / ×2) is built, not run.

**Stated, not run:**
- Every number was swept **one at a time** at v3's other values (for example C_PUCT only at 256
  sims), not jointly.
- Dev groups are small (n = 20 per group, 30 for emrcm).
- **900 s is a chosen budget**, not a converged one (E-112), and runs overshoot it (S18).
- On long plans the tree commits only a few moves; there the method is "a few searched moves
  plus one planner variant", and up to ~2% dearer than the best planner variant on a few s4-s5
  problems (E-81, D-83).
- The CPU-time result was checked on one machine only (S17).
- The planner's small rules (P2, P3, P7-P11) are design choices, not swept.
- **Q-162 (the user's call):** the noise band. D-98's band includes the random-tie runs (up to
  6.3%); the repeats alone give 0.2%. With the tighter band a few "level" cells would read
  "better" (for example chain depth 4, E-110).

---

## Glossary

| Term | Meaning |
|---|---|
| Composition | A ratio of fluids as exact integers over one denominator, e.g. (3, 5, 8)/16 |
| Delivery group | One droplet made to serve one or more deliveries of one target |
| Pool | The idle droplets on the chip that later recipes may use |
| Recipe | One way to make one droplet (direct, one mix, chain, split tree, MRCM tree) |
| Sharing pass | Our greedy planner: target by target, cheapest recipe per delivery, leftovers kept |
| Plain pass / greedy MRCM pass | The sharing pass without / with the MRCM recipe |
| Finish, finisher | The sharing pass started from a mid-plan state; the one the search calls at leaves |
| Leaf | A node the search has just expanded; its value comes from one finish |
| c0 | Cost of the root's own finish; the scale of every value |
| PUCT | The selection rule Q + C·P·√N/(1+n) |
| Commit | Play the most-visited move at the root after 256 simulations |
| Novel intermediate | A droplet in our plan that no planner run or root finish makes, and that a later mix reuses |
| Switch / tiered | The finisher rule: greedy MRCM until it is slow on average, then plain pass + some MRCM |
| v3 / method-v3 | The frozen method (D-83) described here |
| Dev subset | The 110 val problems every ablation ran on |
| Level / better / worse | The verdict of an ablation against v3 (Part F) |
| s1-s5, emrcm, held-out | The stage sets (A.6) |
