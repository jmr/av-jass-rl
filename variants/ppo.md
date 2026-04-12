# PPO — Proximal Policy Optimisation

## Relevant files

| File | Role |
|---|---|
| `jass/networks/actor_critic.py` | Actor (policy) + centralized critic network |
| `jass/networks/helper.py` | `_HeadLayer`, `build_head` — shared MLP building blocks |
| `jass/buffers/ppo_card.py` | Card rollout buffer with GAE computation |
| `jass/buffers/ppo_trump.py` | Trump rollout buffer with Monte-Carlo advantage |
| `jass/training/train_ppo.py` | Rollout collection + PPO update loop |
| `jass/training/ppo_rollout.py` | `RolloutCollector` — vectorized environment stepping |
| `configs/ppo.yaml` | Default hyperparameters |

---

## Network architecture

**`jass/networks/actor_critic.py` — `ActorCritic`**

Four independent heads, sharing no weights:

```
Actor (deployed at inference):
  trump_actor : obs (37,)   → logits (5,)   — policy over {SPADE, HEART, CLUB, DIAMOND, SCHIEBEN}
  card_actor  : obs (1681,) → logits (36,)  — policy over cards

Critic (training only — centralized, never deployed):
  trump_critic : critic_obs (149,)  → scalar value
                 149 = 4×hand(36) + chooser_one_hot(4) + schieben_flag(1)
  card_critic  : critic_obs (1789,) → scalar value
                 1789 = 4×hand(144) + game_state_no_hand(1645)
```

The critic sees all four hands plus the full game state — information hidden from the actor at inference. This is **Centralised Training, Decentralised Execution (CTDE)**: the critic uses privileged information to produce a better value baseline; the actor's policy uses only its own observation when deployed.

`snapshot()` returns a deepcopy in eval mode for the opponent pool. The full network is copied, but only actor heads are called on snapshots.

---

## Buffer

**`jass/buffers/ppo_card.py` — `CardRolloutBuffer`**

An on-policy rollout buffer. Transitions are collected under the current policy and discarded after one PPO update cycle. Each entry stores: `obs, critic_obs, action, log_prob, reward, done, value, mask`.

**GAE (Generalized Advantage Estimation):** Computed in a single backward pass per per-environment buffer after rollout collection:

$$\delta_t = r_t + \gamma \cdot V(s_{t+1}) \cdot (1 - d_t) - V(s_t)$$

$$A_t = \delta_t + \gamma \lambda (1 - d_t) \cdot A_{t+1}$$

$$\hat{R}_t = A_t + V(s_t) \quad \text{(critic regression target)}$$

The $(1 - d_t)$ mask zeroes out the bootstrap at episode boundaries so advantages from one episode never contaminate another.

$\lambda$ controls the bias-variance tradeoff:
- $\lambda = 0$: pure TD(0) — low variance, high bias
- $\lambda = 1$: full Monte-Carlo — no bias, high variance

Default `gae_lambda=0.95` sits close to the Monte-Carlo end.

Advantages are normalised to zero mean and unit variance before mini-batch splitting.

**`jass/buffers/ppo_trump.py` — `TrumpRolloutBuffer`**

Trump uses a simpler **Monte-Carlo advantage**: there is only one trump decision per episode, so GAE degenerates to a single step:

$$A_\text{trump} = r_\text{terminal} - V(s_\text{trump})$$

The reward is patched retroactively at episode end with the win/loss bonus.

---

## Action selection

**`jass/networks/actor_critic.py` — `ActorCritic.act()`**

The policy is **stochastic**: logits are computed by the actor head, invalid actions are masked to $-\infty$, and an action is sampled from the resulting Categorical distribution:

$$\pi(a \mid s) = \text{softmax}\!\left(\text{logits}(s)\right)_a, \quad \text{invalid } a \mapsto -\infty$$

`log_prob` and `entropy` are stored in the rollout buffer for use in the PPO update.

At evaluation time, frozen opponent snapshots call `act()` in eval mode — the policy is still stochastic, providing diversity during self-play.

---

## Training loop

**`jass/training/train_ppo.py`**

**Self-play setup:** Seats 0 and 2 are live; seats 1 and 3 use a frozen opponent snapshot.

**Two separate optimizers:** Actor and critic have independent Adam optimizers. The critic benefits from a higher LR since it only needs to fit a scalar; the actor must stay close to the old policy (PPO clipping).

**Rollout collection:** `RolloutCollector.fill()` steps all `num_envs` environments until `rollout_steps` live-player transitions have been accumulated. Rewards are attributed at trick resolution and patched retroactively.

**PPO update — `n_epochs` passes over the same rollout:**

```
for each epoch:
    for each card mini-batch:   → policy + value + entropy loss → optimizer step
    for each trump mini-batch:  → policy + value + entropy loss → optimizer step
```

---

## Loss function

**`jass/training/train_ppo.py` — PPO update**

**Clipped surrogate objective:**

$$r_t(\theta) = \frac{\pi_\theta(a \mid s)}{\pi_{\theta_\text{old}}(a \mid s)} = \exp\!\left(\log\pi_\theta - \log\pi_{\theta_\text{old}}\right)$$

$$\mathcal{L}^\text{policy} = -\mathbb{E}\!\left[\min\!\left(r_t(\theta)\, A_t,\; \text{clip}(r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon)\, A_t\right)\right]$$

The clip $[1-\varepsilon, 1+\varepsilon]$ (default $\varepsilon = 0.2$) prevents the policy from moving too far from the behaviour policy. `min` makes the objective pessimistic: for positive advantages the ratio is capped at $1+\varepsilon$; for negative advantages it is floored at $1-\varepsilon$.

**Value loss:**

$$\mathcal{L}^\text{value} = \mathbb{E}\!\left[\left(V(s) - \hat{R}\right)^2\right]$$

**Entropy bonus:**

$$\mathcal{L}^\text{entropy} = -\mathbb{E}\!\left[H\!\left[\pi(\cdot \mid s)\right]\right]$$

Encourages the policy to stay stochastic, preventing premature collapse.

**Combined loss:**

$$\mathcal{L} = \mathcal{L}^\text{policy} + c_v \cdot \mathcal{L}^\text{value} + c_e \cdot \mathcal{L}^\text{entropy}$$

Default: $c_v = 0.5$, $c_e = 0.01$.

Gradients are clipped to `max_grad_norm=0.5` before the optimizer step.

---

## Key hyperparameters (`configs/ppo.yaml`)

| Parameter | Value | Notes |
|---|---|---|
| $\gamma$ | 0.99 | Discount factor |
| $\lambda$ | 0.95 | GAE bias-variance tradeoff |
| $\varepsilon$ | 0.2 | PPO clipping range |
| $c_e$ | 0.01 | Entropy bonus coefficient |
| $c_v$ | 0.5 | Value loss coefficient |
| `n_epochs` | 4 | PPO update passes per rollout |
| `mini_batch_size` | 256 | Transitions per mini-batch |
| `rollout_steps` | 2048 | Live-player transitions per rollout collection |
| `lr_actor` | 3e-4 | Adam LR for actor heads |
| `lr_critic` | 3e-4 | Adam LR for critic heads |
| `max_grad_norm` | 0.5 | Gradient clipping threshold |
| `num_envs` | 8 | Parallel environments |
