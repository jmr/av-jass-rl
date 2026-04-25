# Jass — Reinforcement Learning

An ongoing personal project exploring reinforcement learning through the lens of **Jass**, the most popular card game in Switzerland. The goal is to implement, compare, and progressively improve a family of RL agents — from simple baselines up to AlphaZero-style self-play — and understand what each algorithmic family contributes in a hidden-information setting.

---

## What is Jass?

Jass is a trick-taking card game played with a 36-card deck, four players split into two teams of two. Each round, one player selects a trump suit, and players take turns playing cards to win tricks. Points are scored based on which cards are captured; the total per round is fixed at 157. The team that reaches the target score first wins the match.

## Why Jass is an interesting RL problem

Games like chess or Go are landmark RL environments, but they share a key simplification: **perfect information**. Every player sees the full board state, which makes tree search (MCTS, minimax) straightforwardly applicable.

Jass is a **hidden-information game**. Each player holds 9 cards that no one else can see. The agent must reason under uncertainty about a distribution of possible worlds consistent with the observations it has so far. This makes standard tree search either intractable or requires explicit handling of stochasticity and partial observability.

On top of hidden information, Jass has a **cooperative-competitive structure**: the agent must coordinate implicitly with its partner (no communication allowed) while competing against the opposing team. Combined with a delayed, sparse reward signal (points are only counted at the end of each round), this makes Jass a rich and challenging benchmark for modern RL methods.

For a detailed breakdown of the game's design choices and observation/action encoding, see [`variants/game_design.md`](variants/game_design.md).

---

## Project structure

```
jass/
├── agents/
│   ├── pimc.py          # World sampling, _MCTSNode, plain MCTS, PIMC agent
│   └── az_pimc.py       # AlphaZero batched MCTS, AlphaZeroPIMC agent
├── buffers/
│   ├── uniform.py       # Uniform replay buffer
│   ├── per.py           # Prioritized Experience Replay (sum-tree)
│   ├── dqn.py           # DQN transition type
│   ├── az_buffer.py     # AlphaZero self-play replay buffer
│   ├── ppo_card.py      # PPO card-play rollout buffer
│   └── ppo_trump.py     # PPO trump rollout buffer
├── config/
│   ├── agent.py         # Per-agent hyperparameter models (DQN, PPO, Rainbow, AZ)
│   ├── network.py       # Network architecture config
│   ├── optuna.py        # Optuna search-space models
│   ├── base.py          # Root Config combining all sections
│   └── training.py      # Training schedule config
├── environment/
│   ├── engine.py        # Core Jass game engine
│   ├── env.py           # Gymnasium wrapper
│   └── trump_heuristic.py
├── evaluation/
│   ├── evaluation_agents.py   # DQNPlayer, PPOPlayer, RainbowPlayer, AlphaZeroPlayer, PIMCAgent
│   ├── rule_based_agent.py
│   └── tournament.py
├── networks/
│   ├── q_network.py          # DQN Q-network
│   ├── rainbow_q_network.py  # Rainbow (Dueling + NoisyNet + C51)
│   ├── actor_critic.py       # PPO Actor-Critic
│   ├── alpha_zero.py         # AlphaZero policy + value network
│   └── helper.py             # Shared layer building blocks (NoisyLinear, _HeadLayer)
└── training/
    ├── train.py          # Entry point — dispatches to agent-specific loops
    ├── train_dqn.py
    ├── train_ppo.py
    ├── train_rainbow.py
    ├── train_az.py       # AlphaZero self-play loop
    ├── tune.py           # Optuna hyperparameter search
    └── monitor.py        # Unified training metrics + progress bar

configs/             # YAML config files for each agent and the tournament
variants/            # In-depth technical guides for each agent variant
tests/               # Unit tests
```

---

## Agents

### Random
Plays a uniformly random valid card at each step. Lower bound — any agent that cannot beat this consistently is not learning anything useful.

### Rule-based
Follows handcrafted heuristics encoding basic Jass strategy: play the highest trump when leading, avoid wasting high-value cards on already-won tricks, follow suit when forced. A strong baseline that captures common-sense knowledge without any learning.

### PIMC — Perfect Information Monte Carlo
→ [`variants/pimc.md`](variants/pimc.md) · `jass/agents/pimc.py`

No training — pure search. At each decision, PIMC samples $K$ plausible completions of the hidden hands (**determinisation**), runs UCB1 MCTS on each as a fully-observed game, and picks the action with the highest average Q-value across worlds.

Key parameters: `K = 20` worlds, `n_sims = 50` simulations per world, `c = 1.41`.

### DQN with Prioritized Experience Replay (PER)
→ [`variants/dqn.md`](variants/dqn.md) · [`variants/per.md`](variants/per.md) · `jass/agents/dqn.py` · `jass/training/train_dqn.py`

A Double DQN where transitions are sampled proportional to their TD-error (**PER**) rather than uniformly. High-error transitions get replayed more often. The priority queue is a **sum tree** — O(log n) sampling and updates. Separate buffers and ε-decay schedules for trump and card play.

### Rainbow DQN
→ [`variants/rainbow_dqn.md`](variants/rainbow_dqn.md) · `jass/agents/rainbow_dqn.py` · `jass/training/train_rainbow.py`

Combines six improvements over vanilla DQN: Double DQN, Prioritized Experience Replay, Dueling networks, NoisyNet, C51 distributional RL, and n-step returns. NoisyNet replaces ε-greedy entirely. **C51 support bounds** (`v_min = −1.5`, `v_max = 1.5`) are derived analytically from the game structure, not tuned.

> **Note:** Rainbow is implemented but has not been benchmarked yet — results are pending.

### PPO — Proximal Policy Optimisation
→ [`variants/ppo.md`](variants/ppo.md) · `jass/networks/actor_critic.py` · `jass/training/train_ppo.py`

On-policy actor-critic with a clipped surrogate objective. The critic uses **CTDE** (Centralised Training, Decentralised Execution): it sees all four hands during training for a better value baseline, while the actor uses only its own observation at inference. Card advantages are computed with GAE; trump uses a simpler Monte-Carlo return.

### AlphaZero PIMC
→ [`variants/alpha_zero.md`](variants/alpha_zero.md) · `jass/agents/az_pimc.py` · `jass/training/train_az.py`

Replaces PIMC's random rollout with a learned value head and UCB1 with PUCT (prior-guided exploration). A policy-value network is trained entirely from self-play — no human data. All 4 seats contribute training data since the network plays from any seat.

Key mechanisms:
- **Batched MCTS** (`_run_mcts_az_batched`): K worlds run in lockstep; all node expansions in a simulation step are stacked into one forward pass, reducing forward-pass call overhead vs. K independent passes.
- **Dirichlet noise** at the root during training forces the search to try low-prior actions, preventing self-confirming loops.
- **Temperature scheduling**: sample from $\pi$ for the first `temperature_moves` decisions per game, then switch to argmax — balancing training diversity with late-game label quality.

> **Note:** AlphaZero training is in progress — benchmark results are pending.

---

## Installation

```bash
git clone https://github.com/AlessioVerardo/jass-reinforcement-learning
cd jass-reinforcement-learning
pip install -e .
```

Requirements: Python ≥ 3.10, PyTorch, Gymnasium, MLflow, Pydantic, NumPy (see `requirements.txt`).

---

## Training

All training is driven by YAML config files validated by Pydantic:

```bash
python -m jass.training.train configs/dqn_per.yaml
python -m jass.training.train configs/ppo.yaml
python -m jass.training.train configs/rainbow_dqn.yaml
python -m jass.training.train configs/az.yaml
```

Or using the installed CLI entry point:

```bash
jass configs/az.yaml
```

Checkpoints are saved to `training.checkpoint_dir`. To resume, set `training.checkpoint` to the `.pt` path.

Training metrics are logged to **MLflow**:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Hyperparameter search (Optuna)

```bash
python -m jass.training.tune configs/optuna_dqn.yaml
python -m jass.training.tune configs/optuna_ppo.yaml
python -m jass.training.tune configs/optuna_rainbow.yaml
python -m jass.training.tune configs/optuna_az.yaml
```

Each study samples hyperparameters via TPE, trains for a short `eval_episodes` budget, evaluates against the rule-based agent, and reports win-rate as the objective. After all trials complete, the best configuration is saved and a **final full-length training run** is launched automatically with the winning hyperparameters.

---

## Tournament evaluation

```bash
python -m jass.evaluation.tournament configs/tournament.yaml
```

Edit `configs/tournament.yaml` to select agent types (`random`, `rule_based`, `dqn`, `ppo`, `rainbow`, `az`, `pimc`), checkpoint paths, and number of games. Results are saved as JSON to `results/tournament/`.

---

## Results

All agents evaluated over 100–1 000 games. Win rate and average score differential are reported from the perspective of the first-named agent. Rainbow DQN and AlphaZero results are not yet available.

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

---

## Roadmap

- [x] **DQN with PER** — Double DQN + Prioritized Experience Replay
- [x] **PPO** — Proximal Policy Optimisation with centralised critic (CTDE)
- [x] **PIMC** — Perfect Information Monte Carlo with UCB1 MCTS and world sampling
- [x] **Rainbow DQN** — Double + PER + Dueling + NoisyNet + C51 + n-step returns
- [x] **AlphaZero PIMC** — MCTS guided by a policy-value network, trained via self-play with Dirichlet noise and temperature scheduling
- [x] **Optuna hyperparameter search** — TPE-based tuning for all agent types, with automatic final training on the best config
- [ ] **Rainbow DQN results** — benchmark against DQN, PPO, and rule-based
- [ ] **AlphaZero results** — benchmark the trained AlphaZero agent against PIMC, PPO, and rule-based
- [ ] **Ablation study** — measure the contribution of each Rainbow component individually against the PER-DQN baseline

---

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.)
- Schaul et al., [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952), ICLR 2016
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Silver et al., [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270), Nature 2017
- Silver et al., [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815), 2017
- Long et al., [Understanding the Success of Perfect Information Monte Carlo Sampling in Game Tree Search](https://cdn.aaai.org/ojs/7608/7608-13-11137-1-2-20201228.pdf), AAAI 2010
- Hessel et al., [Rainbow: Combining Improvements in Deep Reinforcement Learning](https://arxiv.org/abs/1710.02298), AAAI 2018
- Bellemare et al., [A Distributional Perspective on Reinforcement Learning](https://arxiv.org/abs/1707.06887), ICML 2017
- Fortunato et al., [Noisy Networks for Exploration](https://arxiv.org/abs/1706.10295), ICLR 2018
- Wang et al., [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581), ICML 2016
