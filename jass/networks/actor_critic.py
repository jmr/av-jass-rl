"""
jass/networks/actor_critic.py — Actor-Critic network for PPO.

Actor:  shared-weight policy across all 4 seats.
        Two heads (trump / card) — same structure as the DQN Q-network
        but output logits for torch.distributions.Categorical, not Q-values.

Critic: centralized value-function baseline (training-only).
        Sees all 4 hands plus shared game state — never deployed at inference.
        Two heads (trump / card):
            trump head input: 4 hands(144) + chooser_onehot(4) + schieben_flag(1) = 149
            card  head input: 4 hands(144) + game_state_no_hand(1645)             = 1789

Use ActorCritic.snapshot() for actor-only opponent-pool copies.
"""

import copy

import torch
import torch.nn as nn
from torch.distributions import Categorical

from jass.config.network import ActorCriticNetworkConfig
from jass.constant import Phase
from jass.networks.helper import build_head

# ---------------------------------------------------------------------------
# Fixed game dimensions
# ---------------------------------------------------------------------------
TRUMP_ACTOR_DIM = 37  # hand(36) + schieben_flag(1)
CARD_ACTOR_DIM = 1681

TRUMP_CRITIC_DIM = 149  # 4×hand(144) + chooser_oh(4) + schieben(1)
CARD_CRITIC_DIM = 1789  # 4×hand(144) + game_state_no_hand(1645)


class ActorCritic(nn.Module):
    """
    Two-headed actor + two-headed centralized critic for Jass PPO.

    Args:
        cfg : ActorCriticNetworkConfig (layer widths / norms).
    """

    def __init__(self, cfg: ActorCriticNetworkConfig):
        super().__init__()

        # ---- Actor ----
        self.trump_actor = build_head(TRUMP_ACTOR_DIM, cfg.actor_trump, 5)
        self.card_actor = build_head(CARD_ACTOR_DIM, cfg.actor_card, 36)

        # ---- Critic (centralized, training-only) ----
        self.trump_critic = build_head(TRUMP_CRITIC_DIM, cfg.critic, 1)
        self.card_critic = build_head(CARD_CRITIC_DIM, cfg.critic, 1)

    # ------------------------------------------------------------------
    # Actor helpers
    # ------------------------------------------------------------------

    def actor_logits(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """Raw logits for the policy head corresponding to `phase`."""
        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
            return self.trump_actor(obs)
        return self.card_actor(obs)

    # ------------------------------------------------------------------
    # Critic helpers
    # ------------------------------------------------------------------

    def get_value(self, critic_obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """Scalar value estimate; critic_obs must match the phase's critic dim."""
        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
            return self.trump_critic(critic_obs).squeeze(-1)
        return self.card_critic(critic_obs).squeeze(-1)

    # ------------------------------------------------------------------
    # Combined helpers (used in rollout collection and PPO update)
    # ------------------------------------------------------------------

    def act(
        self,
        obs: torch.Tensor,
        phase: Phase,
        mask: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action during rollout collection.

        Returns:
            action   : (B,) sampled actions
            log_prob : (B,) log π(action | obs)
            entropy  : (B,) H[π(·|obs)]
            value    : (B,) V(critic_obs)
        """
        logits = self.actor_logits(obs, phase)
        logits = logits.masked_fill(~mask.bool(), float("-inf"))
        dist = Categorical(logits=logits)
        action = dist.sample()
        return (
            action,
            dist.log_prob(action),
            dist.entropy(),
            self.get_value(critic_obs, phase),
        )

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        phase: Phase,
        mask: torch.Tensor,
        action: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Re-evaluate stored (obs, action) pairs during the PPO update.

        Returns:
            log_prob : (B,) log π(action | obs) under current weights
            entropy  : (B,) H[π(·|obs)]
            value    : (B,) V(critic_obs)
        """
        logits = self.actor_logits(obs, phase)
        logits = logits.masked_fill(~mask.bool(), float("-inf"))
        dist = Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy(), self.get_value(critic_obs, phase)

    # ------------------------------------------------------------------
    # Opponent-pool snapshot (actor-only copy for frozen inference)
    # ------------------------------------------------------------------

    def snapshot(self) -> "ActorCritic":
        """Detached deepcopy in eval mode — use for opponent pool."""
        net = copy.deepcopy(self)
        net.eval()
        return net
