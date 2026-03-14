"""
jass/agents/dqn.py — DQN agent for Jass.

Responsibilities:
    1. Action selection   : ε-greedy over the valid action mask.
    2. Learning step      : Double DQN TD target + IS-weighted Huber loss.
    3. Target network     : Hard copy of live weights every `target_update` steps.
    4. Trump reward patch : Retroactively assign r_final to trump transitions at
                           episode end, then re-raise their priority so the
                           updated sample is replayed soon.

Double DQN (Van Hasselt et al., 2016):
    The live network picks the greedy action; the target network evaluates it.
    This decouples selection from evaluation and reduces over-estimation bias.

    y = r  +  gamma · Q_target(s', argmax_a Q_live(s', a)) if not done
    y = r if done
"""

import copy
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from jass.config.agent import DQNAgentConfig
from jass.config.network import QNetworkConfig
from jass.constant import Phase
from jass.networks.q_network import QNetwork
from jass.buffers import DQNBuffers


class DQNAgent:
    """
    Double-DQN agent for the three-headed Jass Q-network.

    Args:
        agent_cfg   : DQNAgentConfig with all DQN hyperparameters.
        network_cfg : QNetworkConfig defining the MLP architecture.
        buffers     : DQNBuffers
        device      : torch device. Defaults to CUDA if available.
    """

    def __init__(
        self,
        agent_cfg: DQNAgentConfig,
        network_cfg: QNetworkConfig,
        buffers: DQNBuffers,
        device: torch.device,
    ):
        self.cfg  = agent_cfg
        self.buffers = buffers

        self.device = device

        self.live_net = QNetwork(network_cfg).to(self.device)
        self.target_net = copy.deepcopy(self.live_net)
        self.target_net.eval()  # target never accumulates gradients

        self.optimizer = torch.optim.Adam(
            self.live_net.parameters(), lr=agent_cfg.lr
        )

        # Per-phase step counters — each phase decays epsilon independently.
        # Card generates ~18 actions/episode vs ~1 for trump phases, so a shared
        # counter would let card burn through the trump exploration budget.
        self._steps_done: dict[Phase, int] = {
            Phase.TRUMP_0A: 0,
            Phase.TRUMP_0B: 0,
            Phase.CARD:     0,
        }
        self._grad_steps = 0  # total gradient steps (for target network update)

    def epsilon(self, phase: Phase) -> float:
        """Current ε for `phase`, linearly annealed from eps_start to eps_end."""
        decay_steps = {
            Phase.TRUMP_0A: self.cfg.eps_decay_steps_trump_0a,
            Phase.TRUMP_0B: self.cfg.eps_decay_steps_trump_0b,
            Phase.CARD:     self.cfg.eps_decay_steps_card,
        }[phase]
        fraction = min(1.0, self._steps_done[phase] / decay_steps)
        return self.cfg.eps_start + fraction * (self.cfg.eps_end - self.cfg.eps_start)

    def select_action(
        self,
        obs: torch.Tensor,
        phase: Phase,
        action_mask: torch.Tensor,
        greedy: bool = False,
    ) -> int:
        """
        ε-greedy action selection restricted to valid actions.

        Args:
            obs         : 1-D observation tensor.
            phase       : "trump_0a" | "trump_0b" | "card"
            action_mask : Binary tensor (1 = valid, 0 = invalid).
            greedy      : Skip ε-exploration (use for frozen opponent nets).

        Returns:
            Integer action index.
        """
        self._steps_done[phase] += 1

        valid = action_mask.nonzero(as_tuple=True)[0].tolist()
        assert valid, "Action mask has no valid actions!"

        if not greedy and random.random() < self.epsilon(phase):
            return random.choice(valid)

        return self.select_action_frozen(self.live_net, obs, phase, action_mask)

    def select_action_frozen(
        self,
        net: QNetwork,
        obs: torch.Tensor,
        phase: Phase,
        action_mask: torch.Tensor,
    ) -> int:
        """Greedy action using a frozen opponent network (no ε, no step counter)."""
        with torch.no_grad():
            q = net(obs.to(self.device).unsqueeze(0), phase).squeeze(0)
        q[~action_mask.to(self.device).bool()] = -float("inf")
        return int(q.argmax().item())

    # ------------------------------------------------------------------
    # Learning step
    # ------------------------------------------------------------------

    def learn(self, phase: Phase) -> float | None:
        """
        One gradient step on the buffer for `phase`.

        Returns the mean Huber loss, or None if the buffer is too small.

        Double DQN target:
            a* = argmax_a Q_live(s', a)
            y  = r + gamma · Q_target(s', a*)    (masked to 0 when done)
        """
        buf = self.buffers.buffer_for(phase)

        is_trump = phase in (Phase.TRUMP_0A, Phase.TRUMP_0B)
        if is_trump:
            min_size = self.cfg.min_buffer_size_trump
            batch_size = min(self.cfg.batch_size, len(buf))
        else:
            min_size = self.cfg.min_buffer_size
            batch_size = self.cfg.batch_size

        if len(buf) < max(batch_size, min_size):
            return None

        transitions, indices, weights = buf.sample(batch_size)

        obs_b = torch.stack([t.obs for t in transitions]).to(self.device)
        next_obs_b = torch.stack([t.next_obs for t in transitions]).to(self.device)
        actions = torch.tensor(
            [t.action for t in transitions], dtype=torch.long, device=self.device
        )
        rewards = torch.tensor(
            [t.reward for t in transitions], dtype=torch.float32, device=self.device
        )
        dones = torch.tensor(
            [t.done for t in transitions], dtype=torch.float32, device=self.device
        )
        weights = weights.to(self.device)

        # Current Q-values for the taken actions
        q_values = self.live_net(obs_b, phase).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Double DQN targets
        with torch.no_grad():
            best_a = self.live_net(next_obs_b, phase).argmax(dim=1, keepdim=True)
            q_next = self.target_net(next_obs_b, phase).gather(1, best_a).squeeze(1)
            targets = rewards + self.cfg.gamma * q_next * (1.0 - dones)

        td_errors = (targets - q_values).detach()
        element_loss = F.huber_loss(q_values, targets, reduction="none")
        loss = (weights * element_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.live_net.parameters(), max_norm=self.cfg.gradient_clip)
        self.optimizer.step()

        # Update priorities
        for pos, td_err in zip(indices, td_errors.tolist()):
            buf.update_priority(pos, td_err)

        self._grad_steps += 1
        if self._grad_steps % self.cfg.target_update == 0:
            # Copy tensor values from live_net to target_net
            with torch.no_grad():
                self.target_net.load_state_dict(self.live_net.state_dict())

        return loss.item()

    # ------------------------------------------------------------------
    # Trump retroactive reward
    # ------------------------------------------------------------------

    def assign_trump_reward(self, phase: Phase, buf_position: int, r_final: float):
        """
        Overwrite the reward for a stored trump transition and re-raise its
        priority so the updated sample is replayed soon.

        Call this at episode end with r_final = ±0.5 (terminal win/loss bonus).
        """
        buf = self.buffers.buffer_for(phase)
        buf.update_reward(buf_position, r_final)
        buf.update_priority(buf_position, buf.max_priority)

    # ------------------------------------------------------------------
    # Snapshot (for opponent pool)
    # ------------------------------------------------------------------

    def snapshot(self) -> QNetwork:
        """Return a detached deepcopy of live_net in eval mode."""
        net = copy.deepcopy(self.live_net)
        net.eval()
        return net
