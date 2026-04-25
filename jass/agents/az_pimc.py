"""
jass/agents/az_pimc.py — AlphaZero PIMC agent for Jass.

Public API
──────────
AlphaZeroPIMC
    PIMC agent whose MCTS is guided by an AlphaZeroNetwork instead of
    random rollouts.  All K worlds are evaluated in lockstep so network
    calls are batched (see _run_mcts_az_batched).

_run_mcts_az_batched(engines, n_sims, c, net, device, ...)
    Core batched MCTS loop.  Runs n_sims simulation steps across K worlds
    simultaneously, stacking all node-expansion evaluations into one forward
    pass of batch size ≤ K per step.

_run_mcts_az(engine, n_sims, c, net, device, ...)
    Thin single-world wrapper around _run_mcts_az_batched.
    Useful for testing and simple one-off evaluations.

Differences from plain PIMC (pimc.py)
──────────────────────────────────────
  Selection    UCB1 → PUCT (prior-guided exploration)
  Leaf value   random rollout → net.value() forward pass
  Parallelism  ProcessPoolExecutor → sequential K worlds batched in lockstep
               (PyTorch models cannot be pickled across process boundaries)
  Trump        Full MCTS → network policy head directly (only 5 actions)
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import torch

from jass.agents.pimc import (
    _MCTSNode,
    _apply_card,
    _is_terminal,
    sample_world,
)
from jass.constant import Phase

if TYPE_CHECKING:
    from jass.environment.env import JassEnv
    from jass.environment.engine import JassEngine
    from jass.networks.alpha_zero import AlphaZeroNetwork


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _moves_to_mask(moves: list, engine: "JassEngine") -> torch.Tensor:
    """Convert a list of valid Card objects to a 36-dim action mask tensor."""
    mask = torch.zeros(36)
    for card in moves:
        mask[engine.card_to_idx(card)] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Batched MCTS (K worlds in lockstep)
# ---------------------------------------------------------------------------


def _run_mcts_az_batched(
    engines: list,
    n_sims: int,
    c: float,
    net: "AlphaZeroNetwork",
    device: torch.device,
    dirichlet_alpha: float = 0.0,
    dirichlet_eps: float = 0.25,
) -> list:
    """Run MCTS on K worlds simultaneously, batching all network evaluations.

    The core bottleneck of running K sequential worlds is that each node
    expansion triggers a batch-size-1 forward pass.  PyTorch's per-call
    overhead dominates actual compute at that batch size.

    This function runs all K worlds in lockstep: per simulation step, every
    world does its selection phase (pure Python, cheap), then all K pending
    expansions are stacked into a single forward pass of batch size ≤ K.

    Result: from K × (1 + n_sims) forward passes (batch 1) down to
    (1 + n_sims) forward passes (batch ≤ K) — a ~K× reduction in forward-pass
    overhead, which is the dominant cost.

    Returns a list of K root nodes, one per world (same as calling
    _run_mcts_az K times but much faster).

    Args:
        dirichlet_alpha: When > 0, Dirichlet noise η ~ Dir(alpha) is mixed
            into each root's priors before the simulation loop.  Only applied
            at the root (not deeper) to force exploration without corrupting
            backed-up Q-values.  Set to 0.0 (default) during evaluation.
        dirichlet_eps: Mixing fraction: P̃(a) = (1−ε)·P(a) + ε·η_a.
    """
    K = len(engines)

    # ── Root initialisation ──────────────────────────────────────────────────
    # Create one root per world and batch-evaluate all root priors in one shot.
    roots = [_MCTSNode(eng.get_valid_moves(eng.current_player)) for eng in engines]

    obs_batch = torch.stack(
        [eng.get_state_for_choice(eng.current_player) for eng in engines]
    ).to(device)
    mask_batch = torch.stack(
        [
            _moves_to_mask(eng.get_valid_moves(eng.current_player), eng)
            for eng in engines
        ]
    ).to(device)

    with torch.no_grad():
        root_priors_batch = net.policy_probs(obs_batch, Phase.CARD, mask_batch)

    for k, (root, eng) in enumerate(zip(roots, engines)):
        valid_moves = eng.get_valid_moves(eng.current_player)
        root_priors = root_priors_batch[k]
        if dirichlet_alpha > 0.0 and valid_moves:
            noise = torch.distributions.Dirichlet(
                torch.full((len(valid_moves),), dirichlet_alpha)
            ).sample()
            for i, card in enumerate(valid_moves):
                p = float(root_priors[eng.card_to_idx(card)])
                root.child_priors[card] = (
                    1.0 - dirichlet_eps
                ) * p + dirichlet_eps * noise[i].item()
        else:
            for card in valid_moves:
                root.child_priors[card] = float(root_priors[eng.card_to_idx(card)])

    # ── n_sims simulation steps in lockstep across all K worlds ─────────────
    for _ in range(n_sims):
        # pending_eval: worlds that expanded a non-terminal child → need network
        # terminal_paths: worlds that hit a terminal → backprop now with scores
        pending_eval: list[tuple] = []  # (path, child, sim, new_valid)
        terminal_paths: list[tuple] = []  # (path, value)

        for k in range(K):
            node = roots[k]
            sim = engines[k].clone()
            path = [roots[k]]

            # ── Selection ────────────────────────────────────────────────
            while not node.untried and node.children and not _is_terminal(sim):
                card, node = node.best_child_puct(node.visits, c)
                _apply_card(sim, card)
                path.append(node)

            # ── Expansion ────────────────────────────────────────────────
            if node.untried and not _is_terminal(sim):
                card = node.untried.pop(random.randrange(len(node.untried)))
                child_prior = node.child_priors.get(
                    card, 1.0 / max(len(node.untried) + 1, 1)
                )
                _apply_card(sim, card)
                new_valid = (
                    sim.get_valid_moves(sim.current_player)
                    if not _is_terminal(sim)
                    else []
                )
                child = _MCTSNode(new_valid, prior=child_prior)
                node.children[card] = child
                path.append(child)

                if _is_terminal(sim):
                    value = (sim.team_scores[0] - sim.team_scores[1]) / 157.0
                    terminal_paths.append((path, value))
                else:
                    pending_eval.append((path, child, sim, new_valid))
            else:
                # Terminal reached during selection (no expansion possible)
                value = (sim.team_scores[0] - sim.team_scores[1]) / 157.0
                terminal_paths.append((path, value))

        # ── Backprop terminal paths immediately ───────────────────────────
        for path, value in terminal_paths:
            for n in path:
                n.visits += 1
                n.value += value

        # ── Batch-evaluate all pending expansions ─────────────────────────
        if pending_eval:
            obs_b = torch.stack(
                [
                    sim.get_state_for_choice(sim.current_player)
                    for _, _, sim, _ in pending_eval
                ]
            ).to(device)
            mask_b = torch.stack(
                [
                    _moves_to_mask(new_valid, sim)
                    for _, _, sim, new_valid in pending_eval
                ]
            ).to(device)

            with torch.no_grad():
                logits_b, value_b = net(obs_b, Phase.CARD)
                logits_masked = logits_b.masked_fill(~mask_b.bool(), float("-inf"))
                priors_b = torch.softmax(logits_masked, dim=-1)

            for i, (path, child, sim, new_valid) in enumerate(pending_eval):
                value = value_b[i].item()
                child_priors_t = priors_b[i]
                for mv in new_valid:
                    child.child_priors[mv] = float(child_priors_t[sim.card_to_idx(mv)])
                for n in path:
                    n.visits += 1
                    n.value += value

    return roots


# ---------------------------------------------------------------------------
# AlphaZero PIMC agent
# ---------------------------------------------------------------------------


class AlphaZeroPIMC:
    """PIMC agent guided by an AlphaZeroNetwork.

    Card play
        Samples K worlds, runs _run_mcts_az_batched to evaluate all worlds
        in lockstep (one batched network call per simulation step), aggregates
        visit counts across worlds, returns the normalised visit-count policy
        vector π and the greedy action.

    Trump selection
        Uses the network's policy head directly (no search).
        With only 5 actions and no sequential play yet to exploit, MCTS
        adds little beyond what the policy prior already knows.

    Args:
        net            : AlphaZeroNetwork (eval mode during self-play).
        env            : JassEnv the agent plays in (injected by run_tournament).
        K              : Worlds sampled per card decision.
        n_sims         : MCTS simulations per world.
        c              : PUCT exploration constant.
        device         : Torch device.
        dirichlet_alpha: Dirichlet noise concentration for training exploration.
                         Set to 0.0 (default) to disable — used at evaluation.
        dirichlet_eps  : Noise mixing fraction (see _run_mcts_az_batched).
    """

    def __init__(
        self,
        net: "AlphaZeroNetwork",
        env: "JassEnv",
        K: int = 8,
        n_sims: int = 50,
        c: float = 1.0,
        device: torch.device = torch.device("cpu"),
        dirichlet_alpha: float = 0.0,
        dirichlet_eps: float = 0.25,
    ) -> None:
        self.net = net
        self.env = env
        self.K = K
        self.n_sims = n_sims
        self.c = c
        self.device = device
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps

    def get_policy(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        phase: Phase,
        training: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Return (π, action) where π is the normalised visit-count vector.

        π shape: (36,) for card play, (5,) for trump.

        Args:
            training: When True, Dirichlet noise is added to root priors so
                the search explores moves the network underweights.  Set to
                False during evaluation for deterministic, noise-free play.
        """
        if phase == Phase.CARD:
            return self._card_policy(mask, training=training)
        return self._trump_policy(obs, mask, phase)

    def _card_policy(
        self, mask: torch.Tensor, training: bool = False
    ) -> tuple[torch.Tensor, int]:
        engine = self.env.engine
        player = self.env.current_player

        # Pass Dirichlet params only during training — evaluation is noise-free.
        alpha = self.dirichlet_alpha if training else 0.0

        # Sample all K worlds upfront, then run MCTS in lockstep so every
        # simulation step batches K network evaluations into one forward pass.
        worlds = [sample_world(engine, player) for _ in range(self.K)]
        roots = _run_mcts_az_batched(
            worlds,
            self.n_sims,
            self.c,
            self.net,
            self.device,
            dirichlet_alpha=alpha,
            dirichlet_eps=self.dirichlet_eps,
        )

        visit_counts = torch.zeros(36)
        for root in roots:
            for card, child in root.children.items():
                visit_counts[engine.card_to_idx(card)] += child.visits

        # Zero illegal actions, then normalise.
        visit_counts = visit_counts * mask
        total = visit_counts.sum()
        pi = visit_counts / total if total > 0 else mask / mask.sum()

        # Select among legal actions only — using argmax over the full 36-dim
        # tensor breaks for team-1 because sign*pi is negative for legal actions
        # and 0 for illegal ones, so argmax would return an illegal index.
        valid = mask.nonzero(as_tuple=True)[0].tolist()
        sign = 1 if player % 2 == 0 else -1
        action = max(valid, key=lambda i: sign * pi[i].item())
        return pi, action

    def _trump_policy(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        phase: Phase,
    ) -> tuple[torch.Tensor, int]:
        """Network policy head directly — no MCTS for trump."""
        with torch.no_grad():
            pi = (
                self.net.policy_probs(
                    obs.unsqueeze(0).to(self.device),
                    phase,
                    mask.unsqueeze(0).to(self.device),
                )
                .squeeze(0)
                .cpu()
            )
        sign = 1 if self.env.current_player % 2 == 0 else -1
        action = int((sign * pi).argmax().item())
        return pi, action
