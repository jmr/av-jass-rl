# AlphaZero PIMC

## Relevant files

| File | Role |
|---|---|
| `jass/agents/pimc.py` | `_MCTSNode`, `_run_mcts_az`, `AlphaZeroPIMC` — MCTS guided by a network |
| `jass/networks/alpha_zero.py` | `AlphaZeroNetwork` — shared trunk + policy head + value head |
| `jass/buffers/az_buffer.py` | `AZBuffer`, `AZTransition` — replay buffer for self-play data |
| `jass/training/train_az.py` | Self-play collection loop + training loop |
| `jass/config/agent.py` | `AlphaZeroAgentConfig` — MCTS budget, optimiser, schedule |
| `jass/evaluation/evaluation_agents.py` | `AlphaZeroPlayer` — wraps `AlphaZeroPIMC` for tournaments |

---

## Overview

AlphaZero PIMC combines three ideas:

1. **A neural network** that, given a game state, outputs both a *policy* (which moves look promising) and a *value* (how good is this position overall).
2. **MCTS** that uses the network to guide the search rather than random rollouts, achieving much stronger play with far fewer simulations.
3. **Self-play** that generates training data: the agent plays against itself, the MCTS search produces better-than-network move recommendations, and the network is trained to imitate them.

The key insight: **the network and the MCTS improve each other**. The network makes MCTS smarter (better priors, no rollouts needed). MCTS makes the network's training targets smarter (visit counts are stronger than raw policy logits). This feedback loop is what made AlphaGo Zero reach superhuman strength with no human data.

Jass is an **imperfect information game** — players cannot see opponents' hands. To apply AlphaZero-style MCTS, we use **PIMC** (Perfect Information Monte Carlo): sample $K$ plausible completions of the hidden cards, run MCTS on each as a fully-observed game, and aggregate the results. This is inherited from the plain PIMC agent; the only change is replacing random rollouts with network value estimates and UCB1 with PUCT.

---

## The Network

**`jass/networks/alpha_zero.py` — `AlphaZeroNetwork`**

The network has two independent heads (trump and card), each with the same internal structure:

```
obs (37 or 1681 dims)
    │
[shared MLP trunk]      ← feature extraction; layers from QNetworkConfig
    ├── policy head     ← Linear → raw logits (B, n_actions)
    └── value head      ← Linear → Tanh → scalar (B,)
```

### Policy head

Raw logits $\ell_a$ for each action $a$. During MCTS inference, illegal actions are masked to $-\infty$ before softmax:

$$P(s, a) = \frac{e^{\ell_a} \cdot \mathbf{1}[\text{legal}(a)]}{\sum_{a'} e^{\ell_{a'}} \cdot \mathbf{1}[\text{legal}(a')]}$$

This gives a probability distribution over legal actions, used as **prior probabilities** for MCTS exploration. During training, raw logits are used directly (cross-entropy loss handles the softmax internally).

### Value head

A scalar $V(s) \in [-1, +1]$ produced by a Tanh activation:

$$V(s) \approx \frac{\text{team\_0\_score} - \text{team\_1\_score}}{157}$$

**Value convention (important):** The value always represents *team-0 advantage*, regardless of whose turn it is. This matches the `_rollout_value` convention in the plain PIMC agent. During training, labels are sign-flipped per team:
- Seats 0, 2 (team 0): $z = +\text{score\_diff} / 157$
- Seats 1, 3 (team 1): $z = -\text{score\_diff} / 157$

This is consistent with the relative encoding of the observation: each player always sees themselves as "player 0" in their observation, so the network should always predict "my team's advantage" from their own perspective.

---

## MCTS with PUCT

**`jass/agents/pimc.py` — `_run_mcts_az(engine, n_sims, c, net, device)`**

Two changes from plain MCTS:

1. **UCB1 → PUCT** for the selection score.
2. **Random rollout → network value** at leaf nodes.

### PUCT selection score

When traversing the tree, the child selected at each node is:

$$a^* = \arg\max_a \left[ Q(s, a) + c \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]$$

where:
- $Q(s, a) = W(s,a) / N(s,a)$ — mean backed-up value from past simulations
- $P(s, a)$ — the network's policy prior for action $a$ from state $s$ (set at node creation)
- $N(s)$ — visit count of the parent node
- $N(s, a)$ — visit count of the child node
- $c$ — exploration constant (default 1.0)

Compare with UCB1:
$$\text{UCB1} = Q + c \cdot \sqrt{\frac{\ln N(\text{parent})}{N(\text{child})}}$$

The key difference is $P(s, a)$: PUCT steers exploration towards moves the network already thinks are promising, making early simulations far more efficient. An unvisited action with a high prior is explored before an unvisited action with a low prior — plain UCB1 treats all unvisited actions the same.

The $\sqrt{N(s)}$ numerator (rather than $\ln N(s)$) keeps the exploration bonus from decaying too quickly: as the parent accumulates visits, the agent keeps re-exploring promising-but-unvisited children rather than prematurely committing to the most-visited one.

### Network value at leaves

In standard MCTS, a newly expanded leaf is evaluated by playing the game to the end with random moves (*rollout*). This is cheap but very noisy — a single random game is a poor estimate of the true value.

In AlphaZero, the rollout is replaced by a single network forward pass:

$$V_\text{leaf} = \text{net.value}(\text{obs}_\text{leaf})$$

This is far more accurate (the network has learned from millions of game outcomes) and faster (one forward pass vs. up to 36 random card plays).

The observation at the leaf is always computed from the perspective of the player whose turn it is:
```python
obs = engine.get_state_for_choice(engine.current_player)
```

Since the value convention is always team-0 advantage, no sign flip is needed in backpropagation — the same value is added to every node on the path.

### Priors at node creation

Every time a new node is added to the tree, the network is evaluated at that state:

```
(policy_logits, value) = net(obs, phase)
priors = masked_softmax(policy_logits)
```

The `priors` are stored in `node.child_priors` — a dict mapping each legal `Card` to its probability. When a child is later created for action $a$, it receives `prior = child_priors[a]`, which is then used in its PUCT score.

This means the network is called **once per expanded node** rather than once per simulation. In a budget of $n_\text{sims}$ simulations, at most $n_\text{sims}$ network calls are made (one per expansion), not one per selection step.

### Full simulation loop

Each of the $n_\text{sims}$ simulations follows:

```
1. Selection   Walk down the tree using PUCT until a node with
               untried actions or a terminal state is reached.
               path = [root, ..., leaf_parent]

2. Expansion   Pick one untried action from leaf_parent.
               Create a new child node.
               Evaluate (priors, value) = net(obs_at_child).
               Store priors in child.child_priors.
               path.append(child)

3. Value       If terminal: V = (scores[0] - scores[1]) / 157
               Otherwise:  V = net.value(obs_at_child)   [from step 2]

4. Backprop    For every node n in path:
                   N(n) += 1
                   W(n) += V
```

Note that steps 2 and 3 share the same network call — the value comes free with the policy evaluation.

---

## PIMC aggregation

**`jass/agents/pimc.py` — `AlphaZeroPIMC.get_policy()`**

For card play:

```
for k = 1 … K:
    world_k = sample_world(engine, player)   # determinise hidden cards
    root_k  = _run_mcts_az(world_k, n_sims, c, net, device)
    for each child c of root_k:
        visit_counts[action(c)] += N(root_k, c)

π = visit_counts / sum(visit_counts)   # normalise over legal actions
action = argmax(π)                     # or sample(π) during training
```

The visit counts (not Q-values) are aggregated because they are a more robust measure of how much the search favoured each action. An action with high Q but low visits is uncertain; high visits implies the search repeatedly returned to that subtree.

**Note: no `ProcessPoolExecutor`.**  The existing plain PIMC uses multiprocessing to run $K$ worlds in parallel. `AlphaZeroPIMC` runs them sequentially because PyTorch models cannot be pickled across process boundaries without extra infrastructure. This is acceptable because each world evaluation is much cheaper — one network call per expanded node vs. a full random game rollout per simulation.

For trump, the network's policy head is used directly (no MCTS). With only 5 actions and no sequential structure to exploit before any cards are played, MCTS adds little over the raw prior.

---

## Self-play training

**`jass/training/train_az.py`**

### Data collection

Each self-play game produces training transitions. At every decision point:
1. Run `AlphaZeroPIMC.get_policy()` to get the visit-count policy $\pi$.
2. Sample the action from $\pi$ (temperature = 1 during training).
3. Store `(obs, π, mask, phase, player)` — note $z$ is not yet known.

At game end, $z$ is filled in retroactively for all stored transitions:

$$z_p = \text{sign}(p) \cdot \frac{\text{score}[0] - \text{score}[1]}{157}, \quad \text{sign}(p) = \begin{cases} +1 & p \in \{0, 2\} \\ -1 & p \in \{1, 3\} \end{cases}$$

All 4 players contribute transitions because the network is trained to play from any seat (enabled by the relative observation encoding).

### Training objective

Given a mini-batch of transitions $(s_i, \pi_i, z_i)$, the network minimises a combined loss:

$$\mathcal{L} = \underbrace{-\sum_a \pi_i(a) \log P_\theta(a \mid s_i)}_{\text{policy loss}} + \underbrace{(V_\theta(s_i) - z_i)^2}_{\text{value loss}}$$

- **Policy loss** is cross-entropy between the MCTS visit-count vector $\pi_i$ and the network's log-softmax. Using $\pi$ rather than a one-hot label is a form of *soft target* training — the network learns to reproduce the full distribution of MCTS confidence, not just the selected action.
- **Value loss** is MSE between the scalar value prediction and the game outcome $z_i$.

Card and trump transitions are grouped separately because they pass through different network heads.

### The training loop

```
for each iteration:
    1. Self-play:  play games_per_iter games → add transitions to buffer
    2. Train:      if buffer ≥ min_buffer_size:
                       for train_steps_per_iter steps:
                           sample batch → compute loss → gradient step
    3. Checkpoint: save network weights periodically
```

There is no explicit opponent pool or target network. The replay buffer already provides temporal decorrelation between data collection and gradient updates.

### Why MCTS targets are better than raw policy targets

The policy head starts with random weights. Its initial $P(s, a)$ is nearly uniform. But even with a bad prior, MCTS with a *good value function* will eventually find strong moves — it just needs more simulations. As the network trains:

- The value head improves → leaf evaluations are more accurate → MCTS needs fewer simulations to find the strong action.
- The policy head improves → MCTS is guided towards strong moves from the first simulation → the visit counts become even more peaked → the policy target $\pi$ becomes sharper.

This positive feedback loop is what AlphaZero relies on, and it is why training from scratch can work even though the first few iterations produce near-random play.

---

## Key parameters

| Parameter | Default | Notes |
|---|---|---|
| $K$ | 8 | Worlds per card decision. Lower than plain PIMC because network value > random rollout. |
| `n_sims` | 100 | MCTS simulations per world. |
| $c$ | 1.0 | PUCT constant. Smaller than UCB1's $\sqrt{2}$ because the prior already guides exploration. |
| `games_per_iter` | 50 | Self-play games between each training phase. |
| `train_steps_per_iter` | 200 | Gradient steps per training phase. |
| `min_buffer_size` | 5 000 | Buffer must reach this size before training begins. |
| `buffer_capacity` | 500 000 | Oldest transitions are evicted when full. |

---

## Differences from plain PIMC

| Aspect | Plain PIMC | AlphaZero PIMC |
|---|---|---|
| Leaf evaluation | Random rollout to terminal | `net.value(obs)` — one forward pass |
| Selection score | UCB1 — uniform exploration | PUCT — prior-guided exploration |
| Parallelism | `ProcessPoolExecutor` ($K$ worlds in parallel) | Sequential ($K$ worlds one by one) |
| Trump | Full MCTS | Network policy head only |
| Training | None (search only) | Self-play + cross-entropy + MSE |
| Strength vs. budget | Needs large $n_\text{sims}$ to converge | Converges with small $n_\text{sims}$ once network is trained |
