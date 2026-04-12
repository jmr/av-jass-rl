# Prioritized Experience Replay (PER)

This document explains how PER is implemented in this codebase, covering the sum-tree data structure, the sampling and weighting maths, and how it integrates with the DQN and Rainbow training loops.

**Relevant files:**

| File | Role |
|---|---|
| `jass/buffers/types.py` | `Transition` dataclass and `SumTree` |
| `jass/buffers/per.py` | `PERBuffer` — the public buffer API |
| `jass/buffers/uniform.py` | Drop-in uniform baseline (same interface) |
| `jass/buffers/dqn.py` | `DQNBuffers` — groups trump + card buffers |
| `jass/config/replay_buffer.py` | Config dataclass (`alpha`, `beta_start`, …) |

---

## Why PER?

Uniform experience replay samples every stored transition with equal probability, regardless of how much the agent can still learn from it. PER biases sampling towards transitions with high TD-error (or C51 cross-entropy loss for Rainbow) — the ones the network is currently most wrong about — accelerating learning while still revisiting older transitions occasionally.

---

## The Sum-Tree

The core data structure is a **binary sum-tree** (`SumTree` in `types.py`). It lets us both update a single priority and draw a priority-weighted sample in $O(\log N)$ time, instead of the $O(N)$ required by a plain sorted array.

### Layout

The tree has `capacity` leaves and `2 × capacity` nodes total, stored in a flat array using 1-based indexing (root at index 1):

```
index:    1
         / \
        2   3
       / \ / \
      4  5 6  7   ← internal nodes store subtree sums
     / \...
  cap  cap+1 ...  ← leaves store individual priorities
```

Leaves occupy indices `[capacity, 2×capacity)`. Each internal node holds the **sum of all priorities in its subtree**, so the root always holds the total priority sum $S = \sum_i p_i$.

### Priority-weighted sampling

To draw a sample with probability proportional to priority, we pick a value $v \sim \text{Uniform}(0, S)$ and **traverse the tree from root to leaf**:

```
node = root
while node is not a leaf:
    if v ≤ tree[left_child]:
        go left
    else:
        v -= tree[left_child]
        go right
```

Because each internal node stores the sum of its subtree, this traversal finds the leaf whose cumulative priority interval contains $v$ — exactly proportional sampling. See `SumTree.sample_one` in `types.py:119`.

### Update

When a priority changes by $\Delta$, we update the leaf and propagate $\Delta$ up to the root in $O(\log N)$ steps (`SumTree._propagate`).

---

## Sampling Probability and Priority

Each transition $i$ is stored with a scalar priority $p_i$. The probability of sampling it is:

$$P(i) = \frac{p_i}{\sum_j p_j}$$

The priority itself is derived from the TD-error (DQN) or C51 element-wise cross-entropy loss (Rainbow):

$$p_i = \left(|\delta_i| + \varepsilon\right)^\alpha$$

| Parameter | Role |
|---|---|
| $\varepsilon$ | Small floor so every transition has $P(i) > 0$ |
| $\alpha \in [0,1]$ | Interpolates between uniform ($\alpha=0$) and fully prioritised ($\alpha=1$) |

**New transitions** always receive `max_priority` (the highest seen so far), guaranteeing they are sampled at least once before their actual TD-error is known. See `PERBuffer.add` in `per.py:51`.

---

## Importance Sampling Correction

Non-uniform sampling introduces a bias in the gradient update: high-priority transitions are seen more often than their true frequency warrants, which can skew the value estimates. Importance-sampling (IS) weights correct for this.

The raw IS weight for transition $i$ in a buffer of size $N$ is:

$$w_i = \left(\frac{1}{N \cdot P(i)}\right)^\beta$$

To keep the update scale stable, weights are normalised by the maximum weight in the batch:

$$\hat{w}_i = \frac{w_i}{\max_j w_j}$$

$\beta$ starts below 1.0 (allowing some bias early in training when variance is high) and is linearly annealed to 1.0 over `beta_steps` sampling calls, at which point the correction is exact:

$$\beta(t) = \beta_{\text{start}} + \frac{t}{\text{beta\_steps}} \cdot (1 - \beta_{\text{start}})$$

The final loss used for backpropagation is therefore:

$$\mathcal{L} = \frac{1}{B} \sum_{i=1}^{B} \hat{w}_i \cdot \ell_i$$

where $\ell_i$ is the per-sample loss (Huber for DQN, C51 cross-entropy for Rainbow). See `PERBuffer.sample` in `per.py:105`.

---

## Priority Updates

After each gradient step, the agent calls `buf.update_priority(pos, new_loss)` for every transition in the batch. This re-ranks transitions so the ones the network is now more accurate on drift towards lower sampling probability. See `DQNAgent.learn` and `RainbowDQNAgent.learn` in the agents.

---

## Retroactive Trump Reward

Trump transitions are stored with `reward=0.0` immediately (the trump choice has no observable consequence until card play ends). When the episode terminates, `buf.update_reward(pos, r_final)` overwrites the reward in-place and `update_priority(pos, max_priority)` re-raises the priority so the corrected transition is sampled soon. See `PERBuffer.update_reward` in `per.py:79` and `assign_trump_reward` in the agent classes.

---

## Two Buffers per Agent

`DQNBuffers` (`dqn.py`) groups two independent `PERBuffer` instances:

| Buffer | Phases | Obs dim | Actions |
|---|---|---|---|
| `trump` | `TRUMP_0A` + `TRUMP_0B` | 37 | 5 (4 suits + SCHIEBEN) |
| `card` | `CARD` | 1681 | 36 |

The two phases share one trump buffer because they use the same 37-dim observation layout and the same network head, which gives that head more diverse training data. The card buffer is kept separate because its observation space, action space, and loss dynamics are entirely different.

Both buffers implement the same interface (`add` / `sample` / `update_reward` / `update_priority`), so the training loop is identical whether using `PERBuffer` or the plain `UniformBuffer`.
