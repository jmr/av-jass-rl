# DQN with Prioritized Experience Replay

## Relevant files

| File | Role |
|---|---|
| `jass/agents/dqn.py` | Agent: ε-greedy selection, Double DQN learn step, trump reward patching |
| `jass/networks/q_network.py` | Two-headed Q-network (trump head + card head) |
| `jass/networks/helper.py` | `_HeadLayer` (Linear + optional LayerNorm + optional residual), `build_head` |
| `jass/buffers/per.py` | Prioritized Experience Replay backed by a sum tree |
| `jass/buffers/types.py` | `Transition` namedtuple, `SumTree` |
| `jass/training/train_dqn.py` | Vectorized self-play training loop |
| `configs/dqn_per.yaml` | Default hyperparameters |

---

## Network architecture

**`jass/networks/q_network.py` — `QNetwork`**

Two independent MLP heads, sharing no weights:

```
trump head : obs (37,)   → hidden layers → Q-values (5,)
             Actions: {SPADE, HEART, CLUB, DIAMOND, SCHIEBEN}
             Used for both TRUMP_0A and TRUMP_0B.

card head  : obs (1681,) → hidden layers → Q-values (36,)
             One Q-value per card; invalid cards masked to −∞ externally.
```

Each head is built from `HeadConfig` via `build_head()`, which stacks `_HeadLayer` blocks (Linear → optional LayerNorm → ReLU → optional residual skip) followed by a plain `Linear` output. Architecture is fully controlled by `configs/dqn_per.yaml` under `network:`.

---

## Buffer

**`jass/buffers/per.py` — `PERBuffer`**

A standard replay buffer where each transition is assigned a priority and sampling probability is proportional to:

$$P(i) = \frac{p_i^\alpha}{\sum_j p_j^\alpha}$$

- New transitions receive `max_priority` so they are sampled at least once before their TD-error is known.
- After each gradient step, priority is updated to $(|\delta_i| + \varepsilon)^\alpha$ where $\delta_i$ is the TD-error.
- **Importance-sampling (IS) weights** correct the gradient bias from non-uniform sampling:

$$w_i = \left(\frac{1}{N \cdot P(i)}\right)^\beta, \quad \text{normalised so } \max_i w_i = 1$$

- $\beta$ is linearly annealed from `beta_start` (0.4) to 1.0 over `beta_steps` sample calls.

The sum tree (`SumTree` in `jass/buffers/types.py`) enables $O(\log N)$ sampling and priority update.

**Two separate buffers** are maintained — one for trump transitions and one for card transitions — because their reward scales, frequencies, and optimal capacities differ:

```python
# jass/buffers/dqn.py
buffers.trump  # capacity_trump = 30_000
buffers.card   # capacity_card  = 300_000
```

---

## Action selection

**`jass/agents/dqn.py` — `DQNAgent.select_actions_batch()`**

$\varepsilon$-greedy with **independent per-phase decay**:

$$\varepsilon_t = \varepsilon_\text{start} + \frac{\min(t,\, T_\text{decay})}{T_\text{decay}} \cdot (\varepsilon_\text{end} - \varepsilon_\text{start})$$

With probability $\varepsilon$ a random valid action is sampled; with probability $1 - \varepsilon$ the greedy action $\arg\max_a Q(s, a)$ is taken.

Card play generates ~18 actions per episode; trump generates ~1. The two phases need very different exploration horizons, controlled separately by `eps_decay_steps_trump` and `eps_decay_steps_card`. Both map to a canonical key (`"trump"` / `"card"`) via `_PHASE_KEY` so that `TRUMP_0A` and `TRUMP_0B` share the same counter.

Frozen opponents (seats 1 and 3) use `select_actions_frozen_batch()`, which calls the opponent pool snapshot in pure greedy mode (no $\varepsilon$, no step counter increment).

---

## Training loop

**`jass/training/train_dqn.py`**

**Self-play setup:** Seats 0 and 2 ("live") are controlled by the agent being trained. Seats 1 and 3 ("frozen") use a randomly sampled snapshot from the opponent pool — a rolling deque of past network weights.

**Vectorized collection:** `num_envs` environments run in lock-step. At each iteration all live-seat observations are batched into one forward pass per phase, and all frozen-seat observations into another.

**Transition buffering — trump:** The trump head makes a single decision per episode. The reward (±0.5 win/loss bonus) is only known at episode end, so it is stored with `reward=0.0` initially and patched retroactively via `assign_trump_reward()`:

```python
# jass/agents/dqn.py — assign_trump_reward()
buf.update_reward(buf_position, r_final)
buf.update_priority(buf_position, buf.max_priority)
```

**Transition buffering — cards (two-level):** A card play's `next_obs` is not available until that seat's next turn.

```
pending_trick[seat]     = (obs, action)           # stored when card is played
waiting_next_turn[seat] = (obs, action, reward)   # stored after trick resolves
# When seat's turn arrives again:
buffers.card.add(obs=s, action=a, reward=r, next_obs=current_obs, done=False)
```

Terminal transitions skip `waiting_next_turn` and are added immediately with `done=True`.

**Learning:** After each batch of completed episodes, `learn_per_episode × newly_completed` gradient steps are performed alternating between trump and card buffers.

---

## Loss function

**`jass/agents/dqn.py` — `DQNAgent.learn()`**

**Double DQN target:**

$$a^* = \arg\max_a\, Q_\text{live}(s', a)$$

$$y = r + \gamma \cdot Q_\text{target}(s', a^*) \cdot (1 - \text{done})$$

Decoupling selection from evaluation reduces the overestimation bias of vanilla DQN.

**IS-weighted Huber loss:**

$$\mathcal{L} = \frac{1}{B} \sum_{i=1}^{B} w_i \cdot \mathcal{L}_\delta\!\left(Q_\text{live}(s_i, a_i),\; y_i\right)$$

where $\mathcal{L}_\delta$ is the Huber loss (quadratic near zero, linear for large errors):

$$\mathcal{L}_\delta(x, y) = \begin{cases} \tfrac{1}{2}(x - y)^2 & \text{if } |x - y| \le 1 \\ |x - y| - \tfrac{1}{2} & \text{otherwise} \end{cases}$$

**Priority update** after each gradient step:

$$p_i \leftarrow |\delta_i| + \varepsilon, \quad \delta_i = y_i - Q_\text{live}(s_i, a_i)$$

**Target network hard update:** Every `target_update` gradient steps the target network weights are overwritten with the live network weights.

---

## Key hyperparameters (`configs/dqn_per.yaml`)

| Parameter | Value | Notes |
|---|---|---|
| $\gamma$ | 0.99 | Discount factor |
| $\varepsilon_\text{start}$ / $\varepsilon_\text{end}$ | 1.0 → 0.05 | ε-greedy exploration range |
| `eps_decay_steps_trump` | 30 000 | ~30k trump decisions |
| `eps_decay_steps_card` | 500 000 | ~500k card plays |
| `lr` | 1e-4 | Adam learning rate |
| `batch_size` | 256 | Transitions per gradient step |
| `target_update` | 200 | Gradient steps between target copies |
| $\alpha$ | 0.6 | PER priority exponent |
| $\beta_\text{start}$ | 0.4 | Initial IS weight exponent |
| `num_envs` | 32 | Parallel environments |
| `learn_per_episode` | 4 | Gradient steps per completed episode |
