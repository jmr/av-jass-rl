"""jass/buffers/ppo_trump.py — Rollout buffer for trump-phase PPO transitions."""

from dataclasses import dataclass, field

import torch

from jass.constant import Phase


@dataclass
class TrumpRolloutBuffer:
    """
    Accumulates trump-phase transitions for one PPO update cycle.

    Rewards start as 0.0 and are patched with score_diff / 157 at episode
    end by RolloutCollector.  Advantages are then computed as:
        adv = reward - V_trump(s)
    """

    obs: list[torch.Tensor] = field(default_factory=list)
    critic_obs: list[torch.Tensor] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    masks: list[torch.Tensor] = field(default_factory=list)
    phases: list[Phase] = field(default_factory=list)  # TRUMP_0A or TRUMP_0B

    # Populated by compute_advantages()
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
            self.values,
            self.rewards,
            self.masks,
            self.phases,
        ):
            lst.clear()
        self.advantages = None
        self.returns = None

    def update_reward(self, idx: int, reward: float):
        """Patch the trump reward for a stored transition (called at episode end)."""
        self.rewards[idx] = reward

    def compute_advantages(self):
        """
        Monte-Carlo advantage: adv = reward - V_trump(s).

        The reward is the final episode outcome (score_diff / 157), which is
        the full Monte-Carlo return for the trump decision.  No discounting or
        bootstrapping — the trump choice influences the entire episode, and we
        use the observed outcome as the unbiased return.
        """
        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        values = torch.tensor(self.values, dtype=torch.float32)
        self.returns = rewards
        self.advantages = rewards - values

    def merge_from(self, buffers: list["TrumpRolloutBuffer"]) -> None:
        """
        Extend this buffer with the contents of a list of per-env trump buffers.
        compute_advantages() must have been called on each buffer before merging.
        """
        for buf in buffers:
            self.obs.extend(buf.obs)
            self.critic_obs.extend(buf.critic_obs)
            self.actions.extend(buf.actions)
            self.log_probs.extend(buf.log_probs)
            self.values.extend(buf.values)
            self.rewards.extend(buf.rewards)
            self.masks.extend(buf.masks)
            self.phases.extend(buf.phases)
        if any(buf.advantages is not None for buf in buffers):
            self.advantages = torch.cat(
                [buf.advantages for buf in buffers if buf.advantages is not None]
            )
            self.returns = torch.cat(
                [buf.returns for buf in buffers if buf.returns is not None]
            )

    def mini_batches(self, mini_batch_size: int):
        """
        Yield shuffled mini-batches as dicts.
        compute_advantages() must be called first.

        All trump observations share the same shape (37-dim actor, 149-dim
        critic), so obs/critic_obs/masks are returned as lists for consistency
        with the card buffer interface.
        """
        T = len(self.rewards)
        if T == 0:
            return
        indices = torch.randperm(T)

        actions_t = torch.tensor(self.actions, dtype=torch.long)
        log_probs_t = torch.tensor(self.log_probs, dtype=torch.float32)

        # Normalise advantages — improves gradient scale stability.
        # reduce learning rate sensitivity and helps prevent early collapse to a suboptimal policy.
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
