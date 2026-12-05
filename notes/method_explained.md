# SAMPLE PREPARATION ALGORITHM 



**The method in one sentence.** *A tree search that tries the first moves of a plan one mixing
step at a time, and judges each partial plan by letting a fast greedy planner finish it; the
answer is the cheapest finished plan seen anywhere in the search.*

---

## Part A. The problem

### A.1 The problem in simple terms 

A lab protocol needs droplets of certain **mixtures**. A mixture is a ratio of base fluids,
for example 3/16 sample + 5/16 reagent + 1/2 buffer. The chip holds a **reservoir** of each pure
fluid. The only way to make a mixture is to mix droplets together, step by step, until the
right ratio appears. 

Considering a **MEDA** biochip (micro-electrode-dot-array) a mix is flexible:
- **k:l mixing.** Take k units of one droplet and l units of another (k + l ≤ M, the chip's
  largest mix). The result has volume k + l and composition (k·a + l·b)/(k + l).
- **Partial takes.** You may take only part of a droplet. The rest stays on the chip and can be
  used later.
- **Storage.** Every droplet waiting on the chip takes room. The chip holds at most S of them.

### A.2 What are the various parameters being considered per problem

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



### A.3 The cost of a sample preparation plan 

```
cost = 64 · (sample units) + 8 · (reagent units) + 1 · (buffer units)
     + 1 · (number of mixes) + 1 · (units sent to waste)
```

The weights follow a geometric scheme: the sample is the scarcest and dearest fluid. The
buffer is kept above 0, because a free fluid gives degenerate plans. Waste includes droplets
discarded on the way and every droplet left on the chip at the end. Two more goals are used
only for comparisons with published methods: **steps** (mixes first) and **waste** (waste
first)

### A.4 The actions 

A plan is a sequence of three kinds of action:
1. **Mix(a, k, b, l)**: k units from source a with l units from source b. A source is a
   reservoir or a droplet on the chip.
2. **Output(droplet, target)**: deliver one droplet of the target's volume. This is legal only
   if the droplet's composition is within the target's tolerance.
3. **Discard(droplet)**: send a whole droplet to waste. This is used only to free storage.





### A.5 The benchmark sets

| Set | What it holds | Used for |
|---|---|---|
| `val_s1_v2` | one dilution target (2 fluids), demand 1 | development |
| `val_s2_v2` | one mixture target (3-6 fluids) | development |
| `val_s3_v2` | one target, demand 2-4 | development |
| `val_s4_v2` | 2-10 targets (MTMD scale) | development |
| `val_s5_v2` | the cells above with limited storage (2-16) | development |
| `heldout_combo_v2` | dilution, many targets, multi-demand, limited storage | never trained or tuned on |
| `test_s1_v1` … `test_s5_v1`, `test_heldout_v1` | fresh draws of the same cells, 100 per set | final results only|
| `litbench_paper_v1`, `test_emrcm_v1`, `test_mtda_v2` | the published papers' own experiments (for comparison) | final results |



---

## Part B. The methodology

The method has four layers. Each one uses the layer below it:

```mermaid
flowchart TB
    A["Layer 1: the engine <br/> used for exact arithmetic, legal actions, cost"]
    B["Layer 2: recipes<br/>ways to make ONE droplet:<br/>direct, one mix, chain, split tree, MRCM tree"]
    C["Layer 3: the sharing pass (greedy planner)<br/>target by target, picks the cheapest recipe per delivery,<br/>keeps every leftover in a pool for later targets"]
    D["Layer 4: the search (MCTS)<br/>tries the first moves one action at a time;<br/>judges each partial plan by letting layer 3 finish it"]
    A --> B --> C --> D
```

### B.1 Layer 1: the engine

The engine lists every legal action of a state in a fixed order (outputs,
then mixes, then discards), applies an action, and returns the next state with the exact cost
of that step. A plan is valid only if the engine accepts every action, so every plan any part
of the method produces is replayed through it and its mixing DAG validated. No layer above it
can produce an illegal plan.

### B.2 Layer 2: recipes, the ways to make one droplet

**What a recipe is.** Before the planner can deliver a droplet, it must decide how to make it:
which fluids to draw, which mixes to do, and in what order. One such answer is a **recipe**. A
recipe is a small mixing graph: pure fluids at the top, mixes in the middle, the droplet we
want at the bottom. The planner knows **five recipes**. For every droplet it builds all five,
prices each one and keeps the cheapest (B.3).

The planner makes droplets in **delivery groups**: one droplet that serves one or more
deliveries of the same target, for example 4 units serving 4 deliveries of 1 unit. Each recipe
may also use the **pool**, the droplets already on the chip that were left over from earlier
work.

**How to read the diagrams.**
- Round boxes are pure fluids from a reservoir: S (sample), R (reagent), B (buffer).
- Square boxes are droplets made by a mix, with their composition and volume.
- The number on an arrow is how many units go into the mix.
- Dashed boxes are leftovers.
- Prices per unit: S 64, R 8, B 1. Each mix costs 1, and each unit wasted costs 1. The
  sample is by far the dearest, so **a good recipe is mostly one that draws little sample.**

**The running example.** We want **2 units of 3/16 S + 5/16 R + 1/2 B**, on a chip where one
mix holds at most M = 8 units, with nothing in the pool yet. Below, the same droplet is built
by the split tree, the chain and the MRCM tree, exactly as our code builds them.

#### Recipe 1: direct
A droplet in the pool already matches the target (within its tolerance), so it is delivered
as it is. Nothing new is made.

#### Recipe 2: one mix
A pool droplet is close to the target, and one mix with a fluid (or with another pool
droplet) corrects it. For example, if the pool holds 4 units of 1/4 S, then 1 unit of it with
3 units of B gives 1/16 S.

#### Recipe 3: split tree 

```mermaid
flowchart TB
    S(["S"]):::fluid
    R(["R"]):::fluid
    B(["B"]):::fluid
    X["3/8 S + 5/8 R<br/>8 units"]:::drop
    T["TARGET<br/>3/16 S + 5/16 R + 1/2 B<br/>2 units"]:::target
    W["7 units left over"]:::left
    S -- "3" --> X
    R -- "5" --> X
    X -- "1" --> T
    B -- "1" --> T
    X -.-> W
    classDef fluid fill:#e8f0fe,stroke:#3c6bc4
    classDef drop fill:#ffffff,stroke:#555
    classDef target fill:#e6f4ea,stroke:#2e7d32,stroke-width:2px
    classDef left fill:#fafafa,stroke:#999,stroke-dasharray:4 3,color:#777
```

**How it is built.** The target is written in sixteenths, and 16 = 2 × 8. So the last mix is
a 1:1 mix of two halves, each written in eighths:

> target = ½ × (3/8 S + 5/8 R) + ½ × (pure B)

The first half is made straight from fluids: 3 units of S with 5 units of R. Then 1 unit of
that droplet with 1 unit of B is the target. In general the split tree factors the
denominator into mix sizes of at most M, splits the target into equal pieces, and builds each
piece the same way, down to pure fluids. When a split cannot hold the volume needed, it uses a
"dilute-up" step instead (a built droplet plus a pure fluid), or a blend of two built droplets,
with up to 4 such steps.

**Cost:** 3 S + 5 R + 1 B + 2 mixes + 7 units wasted = **242**.

- **Why we keep it:** it can build **every** target the chip can make at all, so it never
  fails. It is the safety net: without it, 77 of 110 problems get no plan at all (E-114).
- **Why it is not enough:** it follows the arithmetic of the denominator, not the prices.
  Here it draws 3 units of the dearest fluid and throws away 7 of the 8 units it made.

#### Recipe 4: chain (work backwards from the target)

```mermaid
flowchart TB
    S(["S"]):::fluid
    R(["R"]):::fluid
    B(["B"]):::fluid
    X2["1/2 S + 1/2 R<br/>4 units"]:::drop
    X1["3/8 S + 5/8 R<br/>4 units"]:::drop
    T["TARGET<br/>3/16 S + 5/16 R + 1/2 B<br/>2 units"]:::target
    L2["1 unit left over"]:::left
    L1["3 units left over"]:::left
    S -- "2" --> X2
    R -- "2" --> X2
    X2 -- "3" --> X1
    R -- "1" --> X1
    X1 -- "1" --> T
    B -- "1" --> T
    X2 -.-> L2
    X1 -.-> L1
    classDef fluid fill:#e8f0fe,stroke:#3c6bc4
    classDef drop fill:#ffffff,stroke:#555
    classDef target fill:#e6f4ea,stroke:#2e7d32,stroke-width:2px
    classDef left fill:#fafafa,stroke:#999,stroke-dasharray:4 3,color:#777
```

**How it is built.** The chain is three mixes in a row (mix 1 at the top, mix 3 at the
bottom). The first mix joins two fluids; each later mix adds one fluid to the droplet from the
mix before. The chain finds them
**backwards**, from the target up, asking the same question at every step:

> *"Which droplet x, mixed with a few units of one fluid, gives the droplet I need?"*

| Step back | I need | Found |
|---|---|---|
| 1 | 2 units of 3/16 S + 5/16 R + 1/2 B | 1 unit of x = **3/8 S + 5/8 R**, plus 1 unit of B |
| 2 | 3/8 S + 5/8 R (made as 4 units) | 3 units of x = **1/2 S + 1/2 R**, plus 1 unit of R |
| 3 | 1/2 S + 1/2 R (made as 4 units) | 2 units of S plus 2 units of R: pure fluids, stop |

Then the mixes run forwards, top to bottom in the diagram. At each step back the chain tries
every fluid, every amount and every mix size up to M, and keeps the cheapest whole chain. It
goes at most **3 mixes** deep. A step may also use a pool droplet instead of a fluid (one of the
4 pool droplets nearest the target), and a chain may end at a pool droplet instead of at pure
fluids.

**Cost:** 2 S + 3 R + 1 B + 3 mixes + 4 units wasted = **160**, against 242 for the split tree.
The chain reaches the reagent-rich middle droplet by adding R to a 1:1 droplet. The split tree
mixed 3 S with 5 R to get there.

**Ending at a leftover.** A chain is cheapest when it ends at a pool droplet. Suppose an earlier
target left 4 units of 1/4 S on the chip, and we now need 1 unit of 1/16 S:

```mermaid
flowchart TB
    P["from the pool:<br/>1/4 S<br/>4 units"]:::pool
    B(["B"]):::fluid
    Y["1/8 S<br/>2 units"]:::drop
    T["TARGET<br/>1/16 S<br/>made as 2 units, 1 used"]:::target
    P -- "1" --> Y
    B -- "1" --> Y
    Y -- "1" --> T
    B -- "1" --> T
    classDef fluid fill:#e8f0fe,stroke:#3c6bc4
    classDef pool fill:#fff4e5,stroke:#e08a00
    classDef drop fill:#ffffff,stroke:#555
    classDef target fill:#e6f4ea,stroke:#2e7d32,stroke-width:2px
```

Two cheap dilutions with buffer and no new sample at all: cost **9** (2 B, 2 mixes, and the
leftovers wasted at the end). The same droplet from an
empty chip costs 77, because it needs 1 unit of sample.

- **Why we keep it:** most targets are a few mixes away from something cheap, either a pure
  fluid or a leftover. Working backwards finds that short path, and its own leftovers stay in
  the pool for later targets.
- **Why only 3 mixes deep:** each extra level makes the planner about 8-10 times slower
  (Part F, P5).

#### Recipe 5: MRCM tree (search over whole trees)

```mermaid
flowchart TB
    S(["S"]):::fluid
    R(["R"]):::fluid
    B(["B"]):::fluid
    A["1/2 S + 1/2 R<br/>2 units"]:::drop
    C["1/4 S + 1/4 R + 1/2 B<br/>4 units"]:::drop
    D["1/2 R + 1/2 B<br/>2 units"]:::drop
    T["TARGET<br/>3/16 S + 5/16 R + 1/2 B<br/>made as 4 units, 2 used"]:::target
    S -- "1" --> A
    R -- "1" --> A
    A -- "2" --> C
    B -- "2" --> C
    R -- "1" --> D
    B -- "1" --> D
    C -- "3" --> T
    D -- "1" --> T
    classDef fluid fill:#e8f0fe,stroke:#3c6bc4
    classDef drop fill:#ffffff,stroke:#555
    classDef target fill:#e6f4ea,stroke:#2e7d32,stroke-width:2px
```

**How it is built.** MRCM (Liang et al., 2019) designs the whole tree at once. Unlike the
chain, a mix may join **two droplets that were each built for the purpose**, not only a droplet
and a fluid. MRCM searches over such trees and keeps the one with the least fluid cost, then
the fewest mixes, then the least waste. Here it finds a tree with a single unit of sample:
1. Make 1/2 S + 1/2 R from 1 unit of S and 1 unit of R.
2. Dilute it with the same amount of buffer: 1/4 S + 1/4 R + 1/2 B.
3. Separately, make 1/2 R + 1/2 B from 1 unit of each.
4. Mix 3 units of the first droplet with 1 unit of the second:
   (3 × (1/4, 1/4, 1/2) + 1 × (0, 1/2, 1/2)) / 4 = (3/16, 5/16, 1/2), exactly the target.

**Cost:** 1 S + 2 R + 3 B + 4 mixes + 4 units wasted = **91**.

- **Why we keep it:** for one droplet it finds the least fluid use, which the chain (one fluid
  per step, 3 steps) and the split tree (fixed by the denominator) cannot. Droplets in the pool
  are offered to it as free inputs, the way e-MRCM shares droplets. Adding it made the planner
  11% cheaper (E-57).
- **Why it is not alone:** it applies only when every prime factor of the target's denominator
  is at most M and the droplet holds at most M units. Its search can also run out of budget
  (2,000,000 steps; it does on most 4-5-fluid mixtures, E-113), and it is slow there. The chain
  and the split tree cover what it cannot.

#### The three side by side

| Recipe | Sample | Reagent | Buffer | Mixes | Wasted | **Cost** |
|---|---|---|---|---|---|---|
| split tree | 3 | 5 | 1 | 2 | 7 | **242** |
| chain | 2 | 3 | 1 | 3 | 4 | **160** |
| MRCM tree | 1 | 2 | 3 | 4 | 4 | **91** |

The planner builds every recipe that applies and keeps the cheapest, here the MRCM tree. These
costs are for this one droplet made alone. Inside a plan, the leftovers are not wasted: they
stay in the pool, where a later target may use them through a direct, one-mix or chain recipe.

#### How the five fit together
| Recipe | Uses the pool? | Always applies? | Strength |
|---|---|---|---|
| direct | yes | no | free when a leftover fits |
| one mix | yes | no | one cheap correction |
| split tree | pieces only | **yes** (any target the chip can make) | the safety net |
| chain | yes | no | short, cheap paths; its intermediates stay for later |
| MRCM tree | yes (as free inputs) | no (denominator, volume, budget) | least fluid on mixtures |


### B.3 Layer 3: the sharing pass 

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
- **Marginal cost per delivery**. A recipe is priced by everything it adds (fluids, mixes,
  forced discards), divided by the deliveries it serves. This makes a big droplet serving 4
  deliveries comparable with a small one serving 1.
- **Deliveries per droplet** . Each recipe is tried at the most deliveries one droplet can
  serve (min(demand left, ⌊M / droplet volume⌋)) and at 1. Nothing in between is tried.
- **Leftovers stay** in the pool while storage allows. They are not wasted, which is the source
  of sharing.
- **Eviction** . When a mix needs room and the chip is full, the idle droplet **furthest
  from every open target** (L∞ distance), then the smallest, goes to waste first. So a recipe
  that fits an empty chip always fits.
- **Target orders**. Greedy choices depend on which target goes first. The pass runs
  up to **4 orders** and keeps the cheapest plan: *given* (as listed), *dear* (highest fluid
  cost per unit first), *cheap* (lowest first), and *near* (nearest neighbour from the dearest,
  by L∞ distance). Identical orders run once.


**Why the planner alone is not enough.** It is greedy: it prices one delivery group at a time
and cannot see that a dearer droplet now would serve three targets later. It also only knows
its five recipes, so it cannot invent an intermediate that is not a step of some target's own
recipe. Both weaknesses are what the search fixes (Part D).


### B.4 Layer 4: the search

The search is Monte Carlo tree search in the PUCT form (AlphaZero's), adapted to a
deterministic, one-player problem that minimises cost 

#### The tree
- A **node** is a state of the chip partway through a plan: the actions so far, the droplets on
  the chip, the demand left.
- An **edge** is one legal engine action (a Mix, an Output or a Discard). The search moves in
  single actions, not in recipes (S20).
- Each node keeps, per child: the visit count N(i), the total value W(i), and its prior P(i).

#### What a leaf is worth
When the search reaches a node it has not seen, it **expands** it with one call to the leaf
finisher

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
- If the finish is a complete plan that fits the step limit, it is **offered as an answer**. The search keeps the cheapest plan seen anywhere, at any leaf (S13). A finish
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
moves down. On large problems the tree commits only a few moves in 900 s. There the method is "a few searched moves plus the finisher's plan", and that is
enough to beat the planner on most problems (Part D).

#### The answer
The answer is the **cheapest whole plan seen anywhere**: at any leaf finish, at any point in
time. 


### B.5 Everything in one table

| Part | Setting |
|---|---|
| Search | PUCT MCTS, flat prior, ties in the engine's order |
| Simulations per committed move | 256 |
| Exploration constant | C_PUCT = 1.5 |
| Leaf value | (c0 − cost)/c0, floor −1; dead end −1 |
| Backup | mean of leaf values |
| Move played | most-visited child; tree below kept |
| Answer | cheapest whole plan seen anywhere |
| First plan | plain pass from the empty chip, before the root |
| Leaf finisher | greedy MRCM pass; if its finishes average > 20 s over ≥ 3 leaves, the plain pass at every leaf plus MRCM for half the time |
| Planner (inside every finish) | sharing pass, 4 target orders, greedy (no lookahead) |
| Recipes | direct, one mix, split tree (4 extra steps, budget 20,000), chain (depth 3, 4 pool partners), MRCM tree (budget 2,000,000) |
| Budget | 900 s CPU per problem |
| Not used | no network, no portfolio of planner runs, no restarts |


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



---

## Part D. Why it works


### D.1 The gain is lookahead provided by the MCTS
Given the same 900 s, restarting the planner with random choices gains only 1-2%, while the
search stays about 14% cheaper (E-37). So the search finds plans that a planner cannot find by
trying harder.

### D.2 The search invents shared intermediates the planner cannot make
On the val sets the search was cheaper than every planner run and its own root finish on 211 of
322 problems (method-v2, E-78). **192 of
those 211 wins (91%) reuse a "novel" intermediate**, a droplet that none of the planner runs
nor the root's finish makes. So they are droplets built for several
targets at once. And they **cause** the gains: finishing just after one novel move instead of
just before explains at least half of the search's gain on 46 of 59 problems (78%) (E-80).
Example: on `val_emrcm-0007` the search makes (1, 2, 1)/4 ×4 units and uses it in 3 later
mixes, for a plan of 147 against 734 for every planner run (E-78).

Why the planner cannot find these: it builds one delivery group at a time from its five
recipes. A droplet that is not a step of any one target's recipe is outside its space by
construction. The search moves in single engine actions, so any mix is reachable, and the
finisher tells it at once whether that mix pays off later.


### D.3 A network does not help here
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

| Version | What it was | Why it changed |
|---|---|---|
| RL agent (PPO) | A learned policy that picks one action at a time | It learned to give up, then plateaued; it could copy the planner but not beat it |
| Planner | Sharing pass: chain + split tree, then + MRCM recipe | Myopic; misses cheap shared intermediates |
| Search over planner finishes | MCTS, finishes at the leaves | Beat the planner (lookahead is real) |
| + network | Prior and value from a trained net | No help, or worse |
| method-v1 | Flat-prior search, greedy MRCM finisher, plus the best of 4 planner runs | The "best of 5" read as a portfolio trick; MRCM finishes starve on 4-5-fluid mixtures |
| Pilots A, A2 | Switch finisher on one slow leaf / both finishers in one tree | Too eager / mixing finishers loses quality |
| method-v2 | Switch per problem on MRCM's average leaf time | Passed |
| **method-v3** | v2's search **alone** (no planner runs), a plain-pass first plan, CPU-time budget | The search alone carries every published-method verdict; the first plan removes the "no plan yet" gap |
| Frozen | | Remaining s4-s5 losses are depth (0-2 searched moves on 22-174-step plans), not time or the finisher |

**Tried and dropped** (each is a negative result the paper can report):
- **Planner jumps** (the planner's next recipes as single search moves): no gain, slower (E-70).
- **Leftover time** (search again with more sims when finished early): 8 of 120 cheaper, below
  its bar (E-95).
- **Lookahead finisher** inside the search: slower and dearer than greedy (E-61).
- **More target orders** inside the search: no gain, dearer on mixtures (E-111).
- **The 4 planner runs as part of the method**: not needed for any published-method verdict
  (E-75). They stay as baselines.

---

## Part F. ABLATIONS/JUSTIFICATIONS

**How a number is justified.** A number is swept well past its value and read in one
of three ways:
- **(a) converged / flat optimum:** the curve flattens at or before our value, or our value
  sits at the bottom of a flat region.
- **(b) time trade:** a larger value is still cheaper somewhere, but inside the full method at
  the same 900 s it gains nothing, or it costs plans.
- **(c) argued or cited:** a choice that is part of the task, or standard practice, or not
  tunable.

**Reading rules.**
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
| S1 | Use a tree search to spend the time | PUCT MCTS | Lookahead finds what the greedy planner cannot | Same 900 s: random planner restarts gain 1-2%, the search 14% (E-37). **Beam search not compared (J4 not run)** | (a) vs restarts; open vs beam |
| S2 | Simulations per committed move | 256 | Enough to rank first moves; few enough to commit several moves in 900 s | Lowest mean on 32-2048; fewer is up to 2.6% dearer, more up to 1.7% (E-110, curve in F.6) | (a) flat optimum |
| S3 | Exploration constant | C_PUCT 1.5 | Balance between cheap finishes and untried moves | Lowest mean on 0.5-8; the others 1.0-2.4% dearer (E-117, curve in F.6) | (a) flat optimum |
| S4 | Prior | flat (1/n) | No network helps; a trained prior steers back to the planner | A trained prior is no better, or worse (E-33, E-36, E-39, E-82) | (a) ablation |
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
| F2 | Switch to tiered where MRCM is slow | `switch` | Keep MRCM-valued trees where MRCM is fast; keep the search fed where it is slow | 7% cheaper on 4-5-fluid mixtures, level elsewhere (E-74); the simpler rules lose on N3 and s5 (E-69, E-72) | (a) ablation |
| F3 | Switch threshold | 20 s mean | Separates N 4-5 (24+ s a leaf) from the rest (mostly < 5 s) | 5 s 1.001, 10 s 0.998, 40 s 1.028 (emrcm 1.053) of v3, all level, on the 42 problems where it fires (E-116); offline 10-20 s keep the whole gain (E-73) | (a) flat optimum |
| F4 | Leaves before the switch can fire | 3 | One slow finish must not decide | 1 leaf 0.994, 10 leaves 0.999, level (E-116) | (a) flat |
| F5 | MRCM's time share after the switch | 0.5 | Half for quality, half for leaves | 0.25: 0.995, 0.75: 1.017, level (E-116) | (a) flat |
| F6 | Root's finish left out of the average | | It fills MRCM's cache and is always slow | Argued (N3: 37 s at the root, then ~0.5 s a leaf, D-72) | (c) |
| F7 | Finish on a relaxed step limit | 100,000 | It answers "what would finishing cost"; legality is checked when the plan is offered | Argued; linked to S14 | (c) |
| F8 | The finisher's cost is the engine's | | | Equal on 210 of 210 finishes; regression test (E-103) | (a) check |

### F.3 The planner (P)

| ID | Decision | Ours | Why | Evidence | Case |
|---|---|---|---|---|---|
| P1 | Target orders | 4 rules, cheapest plan kept | Greedy choices depend on the order | Planner alone: 36 orders are 4.2% cheaper on > 4 targets (E-109). In the method, +4 / +12 orders are 0.8 / 1.0% dearer: the search makes up the gap (E-111) | (b) |
| P2 | Which rules | given, dear, cheap, near | Cheap, diverse heuristics: problem order, value order both ways, similarity chain | Fewer is worse: best single rule 5.7-8.1% dearer, best pair 2.4-5.3% (E-109). Other rules not compared | (c) + partial |
| P3 | One target at a time | | Keeps the pass simple and fast | Not compared with interleaving. The search moves in single actions and can interleave targets itself | (c) |
| P4 | Recipe set | direct, one mix, chain, split tree, MRCM | Each covers a case the others miss (B.2) | In the method: no chain 6.1%, no MRCM 13.4% dearer, **no split tree = no plan on 77/110** (E-114). Direct and one mix: argued as the 0- and 1-mix cases (E-113) | (a) + (c) |
| P5 | Chain depth | 3 | Short chains are fast; deeper ones are much slower | Planner alone: deeper is cheaper but 8-10× slower per level (E-113). In the method at 900 s: 4 is level (1.7% cheaper); 5 has no plan by 900 s on 12/110. 3 is the deepest that always plans in under 1 s (E-115, curve in F.6) | (b) |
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
| P16 | MRCM budget | 2,000,000 | Bounds MRCM's search | Planner alone: 4× / 16× are 5.6 / 8.3% cheaper at 2.5× / 8.5× the time on mixtures (E-118). In the method at 900 s both level (1.003, 0.991); 16× runs to 8,382 s (E-119) | (b) |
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



---


