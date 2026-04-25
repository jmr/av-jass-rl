# Rainbow DQN

## Relevant files

| File | Role |
|---|---|
| `jass/agents/rainbow_dqn.py` | Agent: greedy action selection, C51 learn step, trump reward patching |
| `jass/networks/rainbow_q_network.py` | `RainbowQNetwork`: two `_DuelingHead`s with NoisyLinear throughout |
| `jass/networks/helper.py` | `_HeadLayer` with `noisy=True` support |
| `jass/buffers/per.py` | PER buffer (same as DQN but C51 loss used as priority) |
| `jass/buffers/types.py` | `Transition` namedtuple, `SumTree` |
| `jass/training/train_rainbow.py` | Vectorized self-play with n-step sliding deques |
| `configs/rainbow_dqn.yaml` | Default hyperparameters |

---

## Rainbow components

| Component | Where implemented |
|---|---|
| Double DQN | `rainbow_dqn.py` — live net selects action, target net evaluates |
| PER | `buffers/per.py` — C51 element-loss used as priority signal |
| Dueling networks | `rainbow_q_network.py` — `_DuelingHead` value + advantage streams |
| NoisyNet | `helper.py` `_HeadLayer(noisy=True)` + output streams in `_DuelingHead` |
| C51 (distributional RL) | `rainbow_dqn.py` — L2 projection + cross-entropy loss |
| n-step returns | `train_rainbow.py` — per-seat sliding deques |

---

## Network architecture

**`jass/networks/rainbow_q_network.py` — `RainbowQNetwork`**

Two independent `_DuelingHead`s:

```
trump head : obs (37,)   → log-prob distributions (5,  n_atoms)
card head  : obs (1681,) → log-prob distributions (36, n_atoms)
```

A fixed support $\mathbf{z} = \{z_0, \ldots, z_{N-1}\}$ of $N = 51$ atoms uniformly spaced over $[v_\text{min}, v_\text{max}]$ is registered as a buffer. The bounds are derived analytically from the game and are not hyperparameters (see below).

**`_DuelingHead`:**

Hidden layers use `_HeadLayer(noisy=True)`, followed by two NoisyLinear output streams:

$$V(s) \in \mathbb{R}^{N}, \quad A(s, a) \in \mathbb{R}^{|A| \times N}$$

This allows us to have a base value for each state and then only compute the advantage for a specific action. This way we do not need to relearn the base value of the state for each action. Combined per-atom (dueling):

$$Q(s, a)_j = V(s)_j + A(s, a)_j - \frac{1}{|A|} \sum_{a'} A(s, a')_j$$

Output:

$$\log p(z_j \mid s, a) = \log\text{softmax}_j\!\left(Q(s, a)\right) \quad \in \mathbb{R}^{|A| \times N}$$

`log_softmax` is used (rather than `softmax`) because the primary consumer — the C51 cross-entropy loss — needs $\log p$. This avoids a redundant $\log(\text{softmax}(\cdot))$ computation and is numerically more stable. The `.exp()` in `q_values()` converts back to probabilities only for action selection.

**Expected Q-values for greedy selection** (`rainbow_q_network.py:119`):

$$Q(s, a) = \sum_{j=0}^{N-1} z_j \cdot p(z_j \mid s, a) = \sum_{j} z_j \cdot \exp\!\left(\log p(z_j \mid s, a)\right)$$

---

## NoisyNet

**`torchrl.modules.NoisyLinear`** (factorized Gaussian noise):

$$W = \mu_W + \sigma_W \odot \varepsilon_W, \quad \varepsilon_W = f(\varepsilon_i) \otimes f(\varepsilon_j)$$

$$b = \mu_b + \sigma_b \odot \varepsilon_b, \quad \varepsilon_b = f(\varepsilon_j)$$

$$f(x) = \text{sgn}(x)\sqrt{|x|}$$

$\sigma_W$ and $\sigma_b$ are learnable parameters — the network learns how much noise to inject per layer. In eval mode noise is zeroed, so opponent pool snapshots play deterministically using the mean weights $\mu$.

NoisyLinear is applied to **all** linear layers (hidden and output streams). Noise in the hidden layers propagates through the full feature representation, providing richer exploration signal than noising only the output. The residual skip projection stays a plain `Linear` — it carries no action signal.

`reset_noise()` resamples $\varepsilon$ before every gradient step:

```python
# rainbow_dqn.py
self.live_net.reset_noise()
self.target_net.reset_noise()
```

---

## C51 support bounds

$v_\text{min} = -1.5$, $v_\text{max} = 1.5$ — derived analytically, not tuned:

- All 157 points in a Jass round are distributed across 9 tricks. Each reward is $\frac{\text{trick\_pts}}{157}$, so:

$$\sum_{t=1}^{9} \left| r_t \right| = \frac{157}{157} = 1.0$$

- Terminal win/loss bonus: $\pm 0.5$.
- Maximum undiscounted return from any state: $1.0 + 0.5 = 1.5$.

With $\gamma = 0.99$ and at most 9 remaining tricks, the discounted sum is slightly smaller ($0.99^8 \approx 0.92$), so the bounds are conservatively tight.

---

## Buffer

**`jass/buffers/per.py` — `PERBuffer`** (same structure as DQN-PER)

The key difference: the **C51 element-wise cross-entropy loss** replaces the TD-error as the priority signal:

$$p_i \leftarrow \left(\mathcal{L}_i^\text{C51} + \varepsilon\right)^\alpha, \quad \mathcal{L}_i^\text{C51} = -\sum_j m_j \log p(z_j \mid s_i, a_i)$$

Cross-entropy is non-negative and scales with how surprising the transition is under the current distribution, making it a natural priority proxy. `alpha=0.5` (slightly lower than DQN's 0.6) because the C51 loss is already better shaped than a raw TD-error.

---

## n-step returns

**`jass/training/train_rainbow.py`**

Each live seat (0 and 2) maintains an independent sliding deque of up to $n$ entries of $(s, a, r)$:

```python
nstep_deque = [[deque() for _ in range(4)] for _ in range(num_envs)]
```

**n-step return accumulated in the deque:**

$$G_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k}$$

`enumerate(deque)` yields oldest→newest so `j=0` for $r_t$, giving the correct discount ordering.

**Commit timing:** At the start of seat $k$'s turn, if the deque has $n$ entries, the oldest $(s_t, a_t)$ is committed. The current observation is exactly $s_{t+n}$:

```python
# train_rainbow.py:192
if is_live and len(nstep_deque[i][current]) == n_step:
    s0, a0, _ = nstep_deque[i][current][0]
    G = sum(r * (gamma**j) for j, (_, _, r) in enumerate(nstep_deque[i][current]))
    buffers.card.add(obs=s0, action=a0, reward=G, next_obs=obs, done=False, ...)
    nstep_deque[i][current].popleft()
```

**Terminal flush:** All remaining entries are flushed with `done=True` and progressively shorter partial returns. Each `popleft()` shortens the remaining deque, so each subsequent commit naturally covers fewer rewards.

Trump transitions are unaffected — they are always `done=True`, so $(1 - \text{done}) \cdot \gamma^n = 0$.

---

## Action selection

**`jass/agents/rainbow_dqn.py` — `RainbowDQNAgent.select_actions_batch()`**

No $\varepsilon$-greedy — exploration comes entirely from NoisyNet:

$$a^* = \arg\max_a Q(s, a) = \arg\max_a \sum_j z_j \cdot p(z_j \mid s, a)$$

Frozen opponents call `select_actions_frozen_batch()` using a snapshot in eval mode — noise is zeroed, so the opponent plays deterministically with mean weights $\mu$.

---

## Learning step

**`jass/agents/rainbow_dqn.py` — `RainbowDQNAgent.learn()`**

### Step 1 — Current log-probabilities

$$\log p(z_j \mid s_i, a_i) \quad \text{from live\_net forward pass, indexed at taken action}$$

### Step 2 — Build projected target distribution (no gradient)

**Double DQN action selection (live net):**

$$a^* = \arg\max_a \sum_j \underbrace{z_j \cdot p_\text{live}(z_j \mid s', a)}_{\text{Compute expected value for each action}}$$

**Distribution evaluation (target net):**

$$p^*(z_j) = p_\text{target}(z_j \mid s', a^*)$$

**Bellman operator on the support ($n$-step):**

$$\widetilde{T}z_j = \text{clip}\!\left(r + (1 - d) \cdot \gamma^n \cdot z_j,\; v_\text{min},\; v_\text{max}\right)$$

**L2 projection onto the fixed grid:**

Each projected atom $\widetilde{T}z_j$ generally falls between two grid atoms at indices $l_j = \lfloor b_j \rfloor$ and $u_j = \lceil b_j \rceil$, where:

$$b_j = \frac{\widetilde{T}z_j - v_\text{min}}{\Delta z}$$

Mass is distributed proportionally by distance:

$$m_{l_j} \mathrel{+}= p^*(z_j) \cdot (u_j - b_j)$$

$$m_{u_j} \mathrel{+}= p^*(z_j) \cdot (b_j - l_j)$$

### Step 3 — Cross-entropy loss

$$\mathcal{L}_i = -\sum_j m_j \cdot \log p_\text{live}(z_j \mid s_i, a_i)$$

Minimising $\mathcal{L}_i$ is equivalent to minimising $\text{KL}(m \,\|\, p_\text{live})$ since $m$ is a fixed target.

IS-weighted mean loss:

$$\mathcal{L} = \frac{1}{B} \sum_{i=1}^B w_i \cdot \mathcal{L}_i$$

### Step 4 — PER priority update

$$p_i \leftarrow \left(\mathcal{L}_i + \varepsilon\right)^\alpha$$

### Step 5 — Hard target update

Every `target_update` gradient steps:

$$\theta_\text{target} \leftarrow \theta_\text{live}$$

---

## Key hyperparameters (`configs/rainbow_dqn.yaml`)

| Parameter | Value | Notes |
|---|---|---|
| $\gamma$ | 0.99 | Discount factor |
| $n$ | 3 | Tricks ahead for multi-step returns |
| $N$ | 51 | C51 number of atoms |
| $v_\text{min}$ / $v_\text{max}$ | −1.5 / 1.5 | Derived from game structure — not a hyperparameter |
| `lr` | 6.25e-5 | Adam LR (from the Rainbow paper) |
| `gradient_clip` | 10.0 | Gradient norm clipping |
| `batch_size` | 256 | Transitions per gradient step |
| `target_update` | 8 000 | Gradient steps between target copies |
| $\alpha$ | 0.5 | PER priority exponent (lower than DQN; C51 loss is already well-shaped) |
| $\beta_\text{start}$ | 0.4 | Initial IS weight exponent, annealed to 1.0 |
| `num_envs` | 8 | Parallel environments |
| `learn_per_episode` | 4 | Gradient steps per completed episode |
