"""
jass/agents/rainbow_dqn.py — Rainbow DQN agent.

Combines all Rainbow components:
  Double DQN      — live net selects next action, target net evaluates it.
  PER             — DQNBuffers uses PERBuffer; priorities set to element-wise C51 loss.
  Dueling + Noisy — handled inside RainbowQNetwork (no ε-greedy needed here).
  C51             — projected Bellman cross-entropy loss over atom distributions.
  n-step          — rewards stored by the training loop; agent uses gamma^n in target.

Trump transitions are always 1-step (done=True); n_step effectively doesn't apply
to them because the (1 - done) factor zeroes out the future term regardless.
"""

import copy

import torch
import torch.nn as nn

from jass.buffers import DQNBuffers
from jass.config.agent import RainbowAgentConfig
from jass.config.network import QNetworkConfig
from jass.constant import Phase
from jass.networks.rainbow_q_network import RainbowQNetwork


class RainbowDQNAgent:
    """Rainbow DQN agent for the two-headed Jass Q-network.

    Args:
        agent_cfg   : RainbowAgentConfig.
        network_cfg : QNetworkConfig (hidden-layer architecture).
        buffers     : DQNBuffers (PERBuffer strongly recommended).
        device      : torch device.
    """

    def __init__(
        self,
        agent_cfg: RainbowAgentConfig,
        network_cfg: QNetworkConfig,
        buffers: DQNBuffers,
        device: torch.device,
    ) -> None:
        self.cfg = agent_cfg
        self.buffers = buffers
        self.device = device

        self.live_net = RainbowQNetwork(
            network_cfg,
            n_atoms=agent_cfg.n_atoms,
            v_min=agent_cfg.v_min,
            v_max=agent_cfg.v_max,
        ).to(device)
        self.target_net = copy.deepcopy(self.live_net)
        self.target_net.eval()

        # Adam with tuned eps from the Rainbow paper
        self.optimizer = torch.optim.Adam(
            self.live_net.parameters(), lr=agent_cfg.lr, eps=1.5e-4
        )
        self._grad_steps = 0

    # ------------------------------------------------------------------
    # Action selection (NoisyNet — no ε)
    # ------------------------------------------------------------------

    def select_actions_batch(
        self,
        obs: torch.Tensor,  # (B, obs_dim)
        phase: Phase,
        masks: torch.Tensor,  # (B, n_actions)
    ) -> list[int]:
        """Batched greedy action selection; exploration comes from NoisyNet."""
        with torch.no_grad():
            q = self.live_net.q_values(obs.to(self.device), phase).clone()
        q[~masks.to(self.device).bool()] = -float("inf")
        return q.argmax(dim=1).tolist()

    def select_actions_frozen_batch(
        self,
        net: RainbowQNetwork,
        obs: torch.Tensor,
        phase: Phase,
        masks: torch.Tensor,
    ) -> list[int]:
        """Greedy actions using a frozen eval-mode snapshot (no noise)."""
        with torch.no_grad():
            q = net.q_values(obs.to(self.device), phase).clone()
        q[~masks.to(self.device).bool()] = -float("inf")
        return q.argmax(dim=1).tolist()

    # ------------------------------------------------------------------
    # Learning step
    # ------------------------------------------------------------------

    def learn(self, phase: Phase) -> float | None:
        """One C51 gradient step on the buffer for `phase`.

        Returns mean cross-entropy loss, or None if the buffer is too small.

        Full update (Double DQN + C51 + n-step + PER):
            a*   = argmax_a  Σ_j z_j · p_live(s', a, z_j)        # live net picks action
            p*   = p_target(s', a*, z_j)                          # target net evaluates it
            Tz_j = clip(r + γⁿ z_j, v_min, v_max)                # shift each atom by n-step return
            m    = L2-projection of {Tz_j, p*_j} onto fixed grid  # redistribute mass to grid atoms
            L_i  = -Σ_j m_j · log p_live(s, a, z_j)              # cross-entropy per sample
            L    = Σ_i w_i · L_i                                  # PER importance-sampling weights
        """
        # ---- Sample from PER buffer ----
        # Returns None early if the buffer does not yet have enough transitions.
        result = self._sample_transitions(phase)
        if result is None:
            return None
        buf, transitions, indices, weights = result

        obs_b, next_obs_b, actions, rewards, dones = self._unpack_transitions(
            transitions
        )
        B = obs_b.shape[0]

        # Resample NoisyLinear noise before every forward pass so that each
        # gradient step sees a fresh noise realisation in all linear layers.
        self.live_net.reset_noise()
        self.target_net.reset_noise()

        # ---- Step 1: log-probs for the actions actually taken ----
        # live_net.forward() returns log p(z | s, a) for every action: (B, n_actions, n_atoms)
        # We index into the action dimension to keep only the distribution for the
        # action that was actually taken: (B, n_atoms)
        log_probs = self.live_net(obs_b, phase)  # (B, n_actions, n_atoms)
        log_probs_a = log_probs[range(B), actions]  # (B, n_atoms)

        # ---- Step 2: build the projected target distribution (no gradient) ----
        m = self._project_target_distribution(
            next_obs_b, rewards, dones, phase
        )  # (B, n_atoms)

        # ---- Step 3: cross-entropy loss ----
        # cross-entropy between the projected
        # target distribution m and the live network's predicted log-distribution.
        # Minimising this is equivalent to minimising the KL divergence KL(m ‖ p_live)
        # since m is treated as a fixed target (no gradient flows through it).
        element_loss = -(m * log_probs_a).sum(-1)  # (B,) non-negative
        # PER importance-sampling: downweight high-priority transitions to correct
        # the gradient bias caused by sampling them more often than uniform.
        loss = (weights * element_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.live_net.parameters(), max_norm=self.cfg.gradient_clip
        )
        self.optimizer.step()

        # ---- Step 4: update PER priorities ----
        # Each transition's new priority is its individual C51 loss — how
        # surprising the transition still is under the current network.
        for pos, el in zip(indices, element_loss.detach().tolist()):
            buf.update_priority(pos, el)

        # ---- Step 5: hard target network update ----
        self._maybe_sync_target()

        return loss.item()

    # ------------------------------------------------------------------
    # Private helpers for learn()
    # ------------------------------------------------------------------

    def _sample_transitions(self, phase: Phase):
        """Sample a batch from the buffer for *phase*.

        Returns ``None`` if the buffer does not yet have enough transitions,
        otherwise ``(buf, transitions, indices, weights)``.

        Trump phases use a smaller minimum buffer size and cap the batch to
        the current buffer length because their buffer fills more slowly
        (one trump decision per episode vs. up to 18 card decisions).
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

        # transitions : list of Transition namedtuples
        # indices     : buffer positions, needed to update priorities afterwards
        # weights     : IS correction weights w_i = (1/N · 1/P(i))^β,
        #               normalised so max(w_i) = 1 — corrects the gradient bias
        #               introduced by non-uniform sampling
        transitions, indices, weights = buf.sample(batch_size)
        return buf, transitions, indices, weights.to(self.device)

    def _unpack_transitions(self, transitions):
        """Stack a list of Transition objects into batched tensors on device."""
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
        return obs_b, next_obs_b, actions, rewards, dones

    def _project_target_distribution(
        self,
        next_obs_b: torch.Tensor,  # (B, obs_dim)
        rewards: torch.Tensor,  # (B,)
        dones: torch.Tensor,  # (B,)
        phase: Phase,
    ) -> torch.Tensor:  # (B, n_atoms)
        """Build the projected Bellman target distribution m over the fixed atom grid.

        This is the core of C51. The idea is to apply the Bellman operator
        T to the *distribution* of returns (rather than just its mean), then
        project the resulting distribution back onto the fixed support grid so
        the loss can be computed with a simple cross-entropy.

        Three sub-steps:

        1. Double DQN action selection
           The live net picks the greedy next action using expected Q-values
           (Σ_j z_j · p_j), decoupling selection from evaluation and reducing
           overestimation bias.

        2. Bellman operator on the support
           Each atom z_j is shifted by the n-step return:
               Tz_j = clip( r + (1-done)·gamma^n·z_j , v_min, v_max )
           (1-done) zeroes out the future term at terminal transitions.
           clamp absorbs mass that falls outside [v_min, v_max] at the boundary atoms.

        3. L2 projection onto the fixed grid
           Each shifted atom Tz_j generally falls between two grid atoms
           (lower l and upper u). Its probability mass p_j is split in proportion
           to its distance from each neighbour so total mass is conserved:
               m[l] += p_j · (u - bj) <- fraction going to the lower atom
               m[u] += p_j · (bj - l) <- fraction going to the upper atom
           where bj = (Tz_j - v_min) / delta_z is the continuous grid index.
        """
        B = next_obs_b.shape[0]
        n_atoms = self.cfg.n_atoms
        v_min, v_max = self.cfg.v_min, self.cfg.v_max
        # Width of each atom's interval on the support [v_min, v_max]
        delta_z = (v_max - v_min) / (n_atoms - 1)
        # γⁿ: discount applied to the n-step-ahead value distribution
        gamma_n = self.cfg.gamma**self.cfg.n_step

        with torch.no_grad():
            # -- Step 2a: Double DQN action selection --
            # The live net selects the greedy next action using expected Q-values
            # (Σ_j z_j · p(z_j | s′, a)), decoupling selection from evaluation
            # and reducing overestimation bias.
            best_a = self.live_net.q_values(next_obs_b, phase).argmax(dim=1)  # (B,)

            # -- Step 2b: Target net evaluation --
            # The target net (updated only every `target_update` steps) evaluates
            # the probability distribution at the action chosen above.
            # .exp() converts from log-probs back to probs for the projection.
            p_next = self.target_net(next_obs_b, phase).exp()[
                range(B), best_a
            ]  # (B, n_atoms)

            # -- Step 2c: Bellman operator on the support --
            z = self.live_net.z  # (n_atoms,) fixed grid atoms
            Tz = (
                rewards.unsqueeze(1)
                + (1 - dones).unsqueeze(1) * gamma_n * z.unsqueeze(0)
            ).clamp(v_min, v_max)  # (B, n_atoms)

            # -- Step 2d: L2 projection onto the fixed grid --
            # bj is the *continuous* grid index of each shifted atom Tz_j.
            # e.g. bj=1.7 means Tz_j sits 70% of the way between atom 1 and atom 2.
            bj = (Tz - v_min) / delta_z  # (B, n_atoms) continuous grid index
            # lower/upper are the two integer grid neighbours that bracket bj.
            # clamp keeps indices in [0, n_atoms-1] so boundary atoms absorb
            # any mass that was clamped out of [v_min, v_max] in step 2c.
            lower = bj.floor().long().clamp(0, n_atoms - 1)
            upper = bj.ceil().long().clamp(0, n_atoms - 1)

            # We want to accumulate into m[b, atom_idx] for every sample b,
            # but scatter_add_ operates on a 1D tensor.  We flatten m to
            # (B * n_atoms,) and map every (b, atom_idx) pair to a single
            # flat position:  flat_pos = b * n_atoms + atom_idx
            #
            # offset[b] = b * n_atoms (shape (B,1), broadcast over 51 columns),
            # so (lower + offset)[b, j] = b * n_atoms + lower[b, j].
            # Sample 0 writes into slots 0..50, sample 1 into 51..101, etc.
            # — no cross-sample interference even though all 51 atoms of all B
            # samples are processed in a single scatter call.
            m = torch.zeros(B, n_atoms, device=self.device)
            offset = (torch.arange(B, device=self.device) * n_atoms).unsqueeze(
                1
            )  # (B, 1)

            # Each source atom j carries probability mass p_next[b, j].
            # That mass is split linearly between its two neighbours:
            #   lower gets  p * (upper - bj)  — share proportional to closeness to upper
            #   upper gets  p * (bj - lower)  — share proportional to closeness to lower
            # The two fractions sum to p * 1 = p, so total mass is conserved.
            m.view(-1).scatter_add_(
                0, (lower + offset).view(-1), (p_next * (upper.float() - bj)).view(-1)
            )
            m.view(-1).scatter_add_(
                0, (upper + offset).view(-1), (p_next * (bj - lower.float())).view(-1)
            )

        return m

    def _maybe_sync_target(self) -> None:
        """Copy live_net weights into target_net every `target_update` gradient steps.

        The lag between the two networks stabilises training by keeping the
        regression target fixed for a window of updates — without it, chasing
        a constantly moving target can cause divergence.
        """
        self._grad_steps += 1
        if self._grad_steps % self.cfg.target_update == 0:
            with torch.no_grad():
                self.target_net.load_state_dict(self.live_net.state_dict())

    # ------------------------------------------------------------------
    # Trump retroactive reward (identical to vanilla DQN)
    # ------------------------------------------------------------------

    def assign_trump_reward(self, phase: Phase, buf_position: int, r_final: float):
        """Overwrite the reward for a stored trump transition and re-raise priority."""
        buf = self.buffers.buffer_for(phase)
        buf.update_reward(buf_position, r_final)
        buf.update_priority(buf_position, buf.max_priority)

    # ------------------------------------------------------------------
    # Snapshot for opponent pool
    # ------------------------------------------------------------------

    def snapshot(self) -> RainbowQNetwork:
        """Return a detached deepcopy of live_net in eval mode."""
        return self.live_net.snapshot()
