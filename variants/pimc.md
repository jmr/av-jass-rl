# PIMC — Perfect Information Monte Carlo

## Relevant files

| File | Role |
|---|---|
| `jass/agents/pimc.py` | Full PIMC implementation: world sampling, MCTS primitives, `PIMC` agent |
| `jass/environment/engine.py` | `JassEngine` — game logic, `clone()`, `void_suits` tracking |
| `jass/environment/trump_heuristic.py` | `best_trump_suit()` — approximates partner's forced trump in Schieben worlds |
| `jass/evaluation/evaluation_agents.py` | `PIMCPlayer` — wraps `PIMC` for tournament evaluation |
| `configs/tournament.yaml` | Parameters `K`, `n_sims`, `c` for evaluation runs |

---

## Overview

PIMC is a **search-based agent** — it performs no gradient-based training and has no learnable parameters. At each decision point it reasons by:

1. Sampling $K$ plausible completions of the hidden information (the other players' hands).
2. Running MCTS on each sampled world as if it were a perfect-information game.
3. Aggregating Q-values across worlds and picking the action with the highest average.

This technique is called **determinisation**: the agent temporarily assumes full information, solves that easier problem with tree search, and repeats over many samples to account for uncertainty about the true hidden state.

---

## World sampling

**`jass/agents/pimc.py` — `sample_world(engine, player_idx)`**

Constructs a `JassEngine` clone where the three unknown hands are filled with a random but constraint-consistent card assignment.

**Constraints respected:**
1. The known player's hand and all played cards are excluded from the pool.
2. Each unknown player receives exactly as many cards as they currently hold.
3. **Void-suit flags** (`engine.void_suits[p, suit]`) are respected: a player known to be void in a suit is never assigned a card of that suit.

**Assignment order — most-constrained first:**

```python
# jass/agents/pimc.py:93
ordered = sorted(
    other_players,
    key=lambda p: (
        len([c for c in pool if engine.void_suits[p, c.color.value] == 0]) - sizes[p]
    ),
)
```

The player with the fewest valid cards relative to their hand size is assigned first. This avoids over-allocating constrained cards to unconstrained players. If constraints still cannot be fully satisfied late in the game, the shortfall is filled with unconstrained cards — one inconsistent world has negligible impact when averaging over $K$ samples.

---

## MCTS

**`jass/agents/pimc.py` — `_run_mcts(engine, n_sims, c)`**

Runs `n_sims` simulations of the standard four-phase MCTS on one fully-observed world.

### Selection

Walk down the tree from the root, always picking the child with the highest **UCB1** score:

$$\text{UCB1}(v) = \underbrace{\frac{W(v)}{N(v)}}_{\text{exploitation}} + c \cdot \underbrace{\sqrt{\frac{\ln N(\text{parent})}{N(v)}}}_{\text{exploration}}$$

where $W(v)$ is the total accumulated value and $N(v)$ is the visit count. $c = 1.41 \approx \sqrt{2}$ is the theoretically motivated exploration constant. The walk continues until a node with untried actions or a terminal state is reached.

### Expansion

One untried action is picked at random and added as a new child node. The tree grows by exactly one node per simulation.

### Rollout

From the newly expanded node, the game is played to completion with uniform-random play:

$$V = \frac{\text{team\_scores}[0] - \text{team\_scores}[1]}{157} \in [-1, +1]$$

In AlphaZero this step is replaced by a learned value network.

### Backpropagation

Every node on the path from root to the expanded leaf accumulates $N(v) \mathrel{+}= 1$ and $W(v) \mathrel{+}= V$.

---

## Card action selection

**`jass/agents/pimc.py` — `PIMC.card_action()`**

```python
worlds = [sample_world(engine, player) for _ in range(K)]
results = pool.map(_card_worker, [(w, n_sims, c) for w in worlds])
```

`_card_worker` returns $\{a : Q(a)\}$ for all visited children of the root after MCTS. Q-values are averaged across all $K$ worlds:

$$a^* = \arg\max_a \frac{\sum_{k=1}^{K} Q_k(a)}{\sum_{k=1}^{K} \mathbf{1}[a \text{ visited in world } k]}$$

Team 1 (seats 1 and 3) minimises rather than maximises (sign flip), since the value is always expressed from Team 0's perspective.

---

## Trump action selection

**`jass/agents/pimc.py` — `PIMC.trump_action()`**

Each valid trump option (including Schieben) is evaluated over $K$ independent worlds. The world is prepared by committing that trump choice before MCTS runs, so the search explores the full card-play phase under that trump.

**Schieben** gets $4K$ worlds so that each of the four possible resulting suits receives approximately $K$ evaluations — matching the budget of any direct trump option and equalising variance:

$$K_\text{schieben} = 4K, \quad K_\text{direct} = K$$

When Schieben is selected, the partner's forced trump choice is approximated with `best_trump_suit()` (the suit with the highest power score in their hand) rather than a second level of MCTS. All worlds for all options are dispatched in one flat parallel batch, then aggregated by option.

---

## Parallelism

All $K$ world evaluations per decision are independent and dispatched to a `ProcessPoolExecutor`. Worker functions (`_card_worker`, `_trump_worker`) are module-level to be picklable on all platforms. The pool is lazily created on first use and kept alive across decisions within a game.

---

## Key parameters

| Parameter | Default | Notes |
|---|---|---|
| $K$ | 20 | Worlds sampled per decision — more worlds = lower variance, higher latency |
| `n_sims` | 50 | MCTS simulations per world — more sims = deeper search, higher latency |
| $c$ | 1.41 | UCB1 exploration constant ($\approx \sqrt{2}$, theoretically motivated) |
| `n_workers` | cpu_count | Worker processes for parallel world evaluation |

Unlike the learned agents, PIMC has no training phase. $K$ and `n_sims` trade off decision quality against latency linearly.
