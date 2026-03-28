"""
jass/buffers/ppo_card.py — Rollout buffer for card-phase PPO transitions.

Card transitions use Generalized Advantage Estimation (GAE):

    delta_t = r_t + gamma · V(s_{t+1}) · (1 - done_t) - V(s_t)
    adv_t   = delta_t + gamma * lambda * (1 - done_t) * adv_{t+1}

Rewards are trick-attributed: all live-player card entries for a trick
receive the same reward retroactively when the trick resolves.  The done
flag is set on the final trick's entries so GAE correctly zeroes out the
bootstrap at episode boundaries.
"""

from dataclasses import dataclass, field

import torch

from jass.constant import Phase


@dataclass
class CardRolloutBuffer:
    """Accumulates card-phase live-player transitions for one PPO update cycle."""

    obs: list[torch.Tensor] = field(default_factory=list)
    critic_obs: list[torch.Tensor] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    masks: list[torch.Tensor] = field(default_factory=list)
    phases: list[Phase] = field(default_factory=list)

    # Populated by compute_gae()
    advantages: torch.Tensor | None = None
    returns: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self):
        for lst in (
            self.obs,
            self.critic_obs,
            self.actions,
            self.log_probs,
            self.rewards,
            self.dones,
            self.values,
            self.masks,
            self.phases,
        ):
            lst.clear()
        self.advantages = None
        self.returns = None

    def update_reward(self, idx: int, reward: float):
        """Patch the reward for a stored transition (trick attribution)."""
        self.rewards[idx] = reward

    def set_done(self, idx: int):
        self.dones[idx] = True

    def merge_from(self, buffers: list["CardRolloutBuffer"]) -> None:
        """
        Extend this buffer with the contents of a list of per-env card buffers.
        compute_gae() must have been called on each buffer before merging so
        that advantages and returns are available.
        """
        for buf in buffers:
            self.obs.extend(buf.obs)
            self.critic_obs.extend(buf.critic_obs)
            self.actions.extend(buf.actions)
            self.log_probs.extend(buf.log_probs)
            self.rewards.extend(buf.rewards)
            self.dones.extend(buf.dones)
            self.values.extend(buf.values)
            self.masks.extend(buf.masks)
            self.phases.extend(buf.phases)
        self.advantages = torch.cat([buf.advantages for buf in buffers])
        self.returns = torch.cat([buf.returns for buf in buffers])

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float):
        """
        Backward-pass Generalized Advantage Estimation (GAE).

        GAE computes a bias-variance tradeoff between the one-step TD error
        (low variance, high bias) and the full Monte-Carlo return (no bias,
        high variance).  lambda controls the tradeoff: lambda=0 → TD(0),
        lambda=1 → full Monte-Carlo.

        The recurrence (right to left):
            delta_t = r_t + gamma · V(s_{t+1}) · (1 - done_t) - V(s_t)
            adv_t   = delta_t + gamma * gae_lambda * (1 - done_t) * adv_{t+1}

        The (1 - done_t) mask zeroes out the bootstrap across episode
        boundaries so advantages don't bleed between episodes.

        Args:
            last_value: V(s_{T+1}) — bootstrap value after the last stored step.
                        Set to 0 if the rollout ends exactly at a terminal state.
        """
        T = len(self.rewards)
        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        values = torch.tensor(self.values, dtype=torch.float32)
        dones = torch.tensor(self.dones, dtype=torch.float32)

        advantages = torch.zeros(T)
        gae = 0.0
        next_val = last_value

        for t in reversed(range(T)):
            # If done_t is True, the next state is terminal and the bootstrap is zeroed out.
            not_done = 1.0 - dones[t].item()
            # If done_t is true, we start a new episode at t+1, so the advantage is just the one-step TD error.
            delta = rewards[t].item() + gamma * next_val * not_done - values[t].item()
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[t] = gae
            next_val = values[t].item()

        self.advantages = advantages
        # Returns = advantages + values → used as the critic regression target.
        self.returns = advantages + values

    def mini_batches(self, mini_batch_size: int):
        """
        Yield shuffled mini-batches as dicts.
        compute_gae() must be called first.

        obs / critic_obs / masks are returned as lists (not stacked) since the
        training loop stacks them after splitting by phase.
        """
        T = len(self.rewards)
        indices = torch.randperm(T)

        actions_t = torch.tensor(self.actions, dtype=torch.long)
        log_probs_t = torch.tensor(self.log_probs, dtype=torch.float32)

        # Normalise advantages over the whole rollout before splitting into
        # mini-batches so all batches see the same scale.
        adv = self.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for start in range(0, T, mini_batch_size):
            idx = indices[start : start + mini_batch_size]
            idx_list = idx.tolist()
            yield {
                "obs": [self.obs[i] for i in idx_list],
                "critic_obs": [self.critic_obs[i] for i in idx_list],
                "masks": [self.masks[i] for i in idx_list],
                "phases": [self.phases[i] for i in idx_list],
                "actions": actions_t[idx],
                "log_probs": log_probs_t[idx],
                "advantages": adv[idx],
                "returns": self.returns[idx],
            }
