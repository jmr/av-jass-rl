# Jass — Reinforcement Learning

An ongoing personal project exploring reinforcement learning through the lens of **Jass**, the most popular card game in Switzerland. The goal is to implement, compare, and progressively improve a family of RL agents — from simple baselines up to AlphaZero-style self-play — and understand what each algorithmic family contributes in a hidden-information setting.

---

## What is Jass?

Jass is a trick-taking card game played with a 36-card deck, four players split into two teams of two. Each round, one player selects a trump suit, and players take turns playing cards to win tricks. Points are scored based on which cards are captured; the total per round is fixed at 157. The team that reaches the target score first wins the match.

## Why Jass is an interesting RL problem

Games like chess or Go are landmark RL environments, but they share a key simplification: **perfect information**. Every player sees the full board state, which makes tree search (MCTS, minimax) straightforwardly applicable.

Jass is a **hidden-information game**. Each player holds 9 cards that no one else can see. The agent must reason under uncertainty about a distribution of possible worlds consistent with the observations it has so far. This makes standard tree search either intractable or requires explicit handling of stochasticity and partial observability.

On top of hidden information, Jass has a **cooperative-competitive structure**: the agent must coordinate implicitly with its partner (no communication allowed) while competing against the opposing team. Combined with a delayed, sparse reward signal (points are only counted at the end of each round), this makes Jass a rich and challenging benchmark for modern RL methods.

---

## Project structure

```
jass/
├── agents/          # DQN and PIMC agent implementations
├── buffers/         # Replay buffers: uniform, PER (sum tree), PPO rollout
├── config/          # Pydantic config models
├── environment/     # Game engine, Gymnasium env wrapper, trump heuristic
├── evaluation/      # Rule-based agent, tournament runner
├── networks/        # Q-network and Actor-Critic architectures
└── training/        # Training loops for DQN and PPO

configs/             # YAML config files for each agent and the tournament
results/tournament/  # JSON files with tournament outcomes
tests/               # Unit tests for engine, environment, and buffers
```

---

## Agents

### Random
Plays a uniformly random valid card at each step. Lower bound — any agent that cannot beat this consistently is not learning anything useful.

### Rule-based
Follows handcrafted heuristics encoding basic Jass strategy: play the highest trump when leading, avoid wasting high-value cards on already-won tricks, follow suit when forced. A strong baseline that captures common-sense knowledge without any learning.

### PIMC — Perfect Information Monte Carlo
A search-based agent for hidden-information games. At each decision point, PIMC samples many possible card distributions for the unseen hands (consistent with cards played so far), solves each sampled world as a perfect-information game using tree search, and aggregates the results. This is called **determinisation** — the agent temporarily assumes full information, searches that simpler problem, and repeats over many samples to account for uncertainty.

**World sampling** respects two constraints: cards already played are excluded, and void-suit information (inferred when a player failed to follow suit) limits which cards can be assigned to each player. To avoid over-allocating constrained cards to unconstrained players, sampling proceeds in order of most-constrained player first (fewest valid cards relative to hand size needed).

**MCTS per world** runs a standard UCB1 tree search — Selection → Expansion → Rollout → Backpropagation — with uniform-random rollouts to terminal. The value signal is `(team0_score − team1_score) / 157 ∈ [−1, +1]`. Card-play decisions average Q-values across all K worlds; trump decisions evaluate each valid option (including Schieben) over K independent worlds and pick the option with the highest mean root value.

**Schieben** is handled by approximating the partner's forced trump choice with a hand-strength heuristic (the suit with the highest power score in their hand), rather than a second level of MCTS. To compensate for the higher variance of this estimate, Schieben is evaluated on 4×K worlds so each of the four possible resulting suits receives approximately K evaluations — matching the budget of a direct trump option.

Key parameters (see `PIMCAgent`):
- `K = 20` — worlds sampled per decision
- `n_sims = 50` — MCTS simulations per world
- `c = 1.41` — UCB1 exploration constant (≈ √2, the theoretically motivated value)

### DQN with Prioritized Experience Replay (PER)
A Deep Q-Network with a **PER buffer**: transitions are sampled with probability proportional to their temporal-difference error rather than uniformly. Surprising transitions are revisited more frequently, focusing training on the most informative experiences.

The priority queue is implemented as a **sum tree** — a binary tree where each leaf stores a transition's priority and each internal node stores the sum of its children. This enables O(log n) sampling and priority updates instead of O(n) linear scans.

Key hyperparameters (see `configs/dqn_per.yaml`):
- `alpha = 0.6` — priority exponent
- `beta_start = 0.4` → 1.0 — importance-sampling correction annealing
- `target_update = 200` — hard target network update frequency
- `eps_decay_steps_card = 500_000` — ε-greedy decay over card-play decisions

### Rainbow DQN
Combines six improvements over vanilla DQN into a single agent:

| Component | What it adds |
|---|---|
| **Double DQN** | Live net selects the next action; target net evaluates it — decouples selection from evaluation to reduce overestimation bias |
| **Prioritized Experience Replay (PER)** | Transitions sampled proportional to C51 loss, so the most surprising experiences are revisited more often |
| **Dueling networks** | Splits the final hidden layer into a value stream V(s) and an advantage stream A(s,a), combined as `Q = V + A − mean(A)` per atom — improves value estimation for states where action choice barely matters |
| **NoisyNet** | Replaces ε-greedy with learned Gaussian noise in *all* linear layers (hidden and output). Noise magnitude is a trainable parameter, so exploration adapts automatically; ε-greedy schedules are eliminated entirely |
| **C51 (distributional RL)** | Instead of predicting the scalar expected return, the network outputs a probability distribution over a fixed set of 51 atoms. The Bellman update projects the target distribution onto the support and minimises cross-entropy — richer supervision signal per transition |
| **n-step returns** | Accumulates rewards over n=3 consecutive tricks before committing a transition to the buffer. This compresses the credit-assignment horizon and reduces the variance of the return estimate |

**C51 support bounds** (`v_min`, `v_max`) are derived analytically from the game structure, not tuned:
- All 157 points in a Jass round are distributed across 9 tricks, each reward normalised by 157. The absolute values of all trick rewards therefore sum to at most `157/157 = 1.0`.
- A terminal win/loss bonus of ±0.5 is added at game end.
- Maximum possible undiscounted return from any state: `1.0 + 0.5 = 1.5`.

So `v_min = −1.5`, `v_max = 1.5` is tight and exact — not a hyperparameter.

**Architecture**: Both the trump head (37 → 5 actions) and card head (1681 → 36 actions) are dueling heads whose hidden layers all use `NoisyLinear`. The skip-projection in residual connections remains a plain `Linear` (it carries no action signal and noising it would only add variance).

Key hyperparameters (see `configs/rainbow_dqn.yaml`):
- `n_step = 3` — tricks ahead for multi-step returns
- `n_atoms = 51` — C51 support size
- `lr = 6.25e-5` — Adam learning rate (from the Rainbow paper)
- `target_update = 8_000` — gradient steps between hard target copies
- `alpha = 0.5` — PER priority exponent (slightly lower than DQN-PER; C51 loss is already well-shaped)

### PPO — Proximal Policy Optimisation
An on-policy actor-critic method that directly learns a stochastic policy. PPO's clipped surrogate objective prevents the policy update from moving too far from the current policy in a single step, avoiding the catastrophic collapses that affect earlier policy gradient methods.

The implementation uses a **centralised critic (CTDE — Centralised Training, Decentralised Execution)**: during training the critic can observe team-level information; at inference the actor uses only the individual agent's observation.

Key hyperparameters (see `configs/ppo.yaml`):
- `clip_epsilon = 0.2`
- `gae_lambda = 0.95`
- `entropy_coef = 0.01`
- `rollout_steps = 2048`

---

## Installation

```bash
git clone https://github.com/AlessioVerardo/jass-reinforcement-learning
cd jass-reinforcement-learning
pip install -e .
```

Requirements: Python ≥ 3.8, PyTorch, Gymnasium, MLflow, Pydantic, NumPy (see `requirements.txt`).

---

## Training

All training is driven by YAML config files validated by Pydantic:

```bash
# DQN with PER
python -m jass.training.train configs/dqn_per.yaml

# PPO
python -m jass.training.train configs/ppo.yaml

# Rainbow DQN
python -m jass.training.train configs/rainbow_dqn.yaml
```

Or using the installed CLI entry point:

```bash
jass configs/ppo.yaml
```

Checkpoints are saved to the directory specified in `training.checkpoint_dir`. To resume from a checkpoint, set `training.checkpoint` to the `.pt` path in the config file.

Training metrics are logged to **MLflow**. Start the UI with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Tournament evaluation

Run a head-to-head matchup between any two agents:

```bash
python -m jass.evaluation.tournament configs/tournament.yaml
```

Edit `configs/tournament.yaml` to select agent types (`random`, `rule_based`, `dqn`, `ppo`, `pimc`), checkpoint paths, and number of games. Results are saved as JSON to `results/tournament/`.

---

## Results

All agents evaluated over 100–1 000 games. Win rate and average score differential are reported from the perspective of the first-named agent. With 157 points distributed per round, a +67 score diff means the winning agent is capturing on average 112 points per round versus ~45 for the opponent.

| Matchup | Win rate | Avg score diff | Games |
|---|---|---|---|
| **PPO** vs Random | **84.1%** | +67.1 | 1 000 |
| **PPO** vs Rule-based | **63.4%** | +29.1 | 1 000 |
| **PPO** vs DQN | **72.6%** | +49.7 | 1 000 |
| **PPO** vs PIMC | **50.0%** | +10.4 | 100 |
| **PIMC** vs Random | **78.0%** | +59.0 | 100 |
| **PIMC** vs Rule-based | **61.0%** | +16.3 | 100 |
| **Rule-based** vs Random | **74.5%** | +45.5 | 1 000 |
| **DQN** vs Random | **59.3%** | +17.7 | 1 000 |
| DQN vs **Rule-based** | 39.7% | −31.7 | 1 000 |

**Agent hierarchy: PPO ≈ PIMC > Rule-based > DQN > Random**

The PPO/PIMC 50% tie is notable: a purely learned policy with no lookahead at inference time matches a search-based agent that explicitly reasons over sampled game worlds. DQN beats the random baseline but falls short of the rule-based agent, suggesting it has learned basic card play without yet developing the strategic depth that hand-coded heuristics encode.

---

## Roadmap

- [x] **Rainbow DQN** — Double DQN + PER + Dueling + NoisyNet + C51 + n-step returns
- [ ] **Ablation study** — measure the contribution of each Rainbow component individually against the PER-DQN baseline
- [ ] **Improved MCTS** — move beyond determinisation toward tree search methods that reason directly over belief states rather than sampled perfect-information worlds
- [ ] **AlphaZero-style training** — combine MCTS-guided self-play with a learned policy-value network, adapted to the hidden-information setting of Jass

The goal is not only to push performance but to understand what each algorithmic family contributes and where the partial-observability structure of Jass creates hard limits for each approach.

---

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.)
- Schaul et al., [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952), ICLR 2016
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Silver et al., [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815), 2017
- Long et al., [Understanding the Success of Perfect Information Monte Carlo Sampling in Game Tree Search](https://cdn.aaai.org/ojs/7608/7608-13-11137-1-2-20201228.pdf), AAAI 2010
- Hessel et al., [Rainbow: Combining Improvements in Deep Reinforcement Learning](https://arxiv.org/abs/1710.02298), AAAI 2018
- Bellemare et al., [A Distributional Perspective on Reinforcement Learning](https://arxiv.org/abs/1707.06887), ICML 2017
- Fortunato et al., [Noisy Networks for Exploration](https://arxiv.org/abs/1706.10295), ICLR 2018
- Wang et al., [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581), ICML 2016
