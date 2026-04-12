"""
jass/agents/pimc.py — Perfect Information Monte Carlo (PIMC) for Jass.

Two public building blocks
──────────────────────────
sample_world(engine, player_idx)
    Clones the engine and fills the three unknown hands with a random but
    constraint-consistent assignment from the remaining card pool.

PIMCAgent
    Agent implementation (compatible with the evaluation Agent interface).
    Holds a reference to the JassEnv it plays in so it can read the full
    engine state beyond what the obs tensor encodes.

    Card play  : sample K worlds → run MCTS on each in parallel → average Q-values → argmax
    Trump      : sample K worlds per option → random rollouts in parallel → argmax

Parallelism
───────────
    The K worlds per decision are independent — each is dispatched to a worker
    process via concurrent.futures.ProcessPoolExecutor.  Worker functions are
    module-level (required for pickling on all platforms).

MCTS details
────────────
    Selection  : UCB1  Q + c·√(ln N_parent / N_child)
    Expansion  : one untried action per simulation, chosen at random
    Rollout    : uniform-random play to terminal
    Value      : (team_scores[0] − team_scores[1]) / 157  ∈ [−1, +1]
    Backprop   : every node on the path from root to expanded leaf
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import torch

from jass.constant import Color, Phase
from jass.environment.engine import JassEngine
from jass.environment.trump_heuristic import best_trump_suit

if TYPE_CHECKING:
    # Only for type hints — importing at runtime creates a cycle:
    # pimc → evaluation_agents → pimc
    from jass.environment.env import JassEnv
    from jass.networks.alpha_zero import AlphaZeroNetwork

SCHIEBEN = 4


# ---------------------------------------------------------------------------
# World sampling
# ---------------------------------------------------------------------------


def sample_world(engine: JassEngine, player_idx: int) -> JassEngine:
    """
    Return a cloned JassEngine with plausible hands for the three unknown players.

    Constraints respected
        1. Card pool = full deck - player_idx's hand - all played cards.
        2. Each unknown player receives exactly as many cards as they currently hold.
        3. Void-suit flags (engine.void_suits) are respected: a player known to be
           void in a suit is never assigned a card of that suit.

    Assignment order
        Most-constrained player first (fewest void-valid cards relative to hand
        size needed) to avoid over-allocating constrained cards to unconstrained
        players.

    Falls back to an unconstrained fill if constraints cannot be fully satisfied
    (can happen late in a game when a player is void in multiple suits).
    """
    known_hand: set = set(engine.hands[player_idx])
    played: set = {card for trick in engine.history for _, card in trick}
    played |= {card for _, card in engine.current_trick}

    pool: list = [
        c for c in engine.card_collections if c not in known_hand and c not in played
    ]
    random.shuffle(pool)

    # build the number of cards remaining on each other player's hand, and the list of cards they could still hold
    other_players = [p for p in range(4) if p != player_idx]
    sizes = {p: len(engine.hands[p]) for p in other_players}

    # Most constrained first: sort by (allowed cards − cards needed)
    # the player with the smallest margin is most likely to run out of valid cards
    # if we assign too many to others, so we assign them first to give them the best chance of a consistent deal.
    ordered = sorted(
        other_players,
        key=lambda p: (
            len([c for c in pool if engine.void_suits[p, c.color.value] == 0])
            - sizes[p]
        ),
    )

    remaining = list(pool)
    assigned: dict[int, list] = {}

    for p in ordered:
        size = sizes[p]
        # Get the cards that are still in the pool and consistent with void suits for this player.
        valid = [c for c in remaining if engine.void_suits[p, c.color.value] == 0]

        if len(valid) >= size:
            # Enough valid cards remain to fill this player's hand. Choose from them only.
            chosen = valid[:size]
        else:
            # Late-game: not enough constraint-valid cards remain in the pool.
            # Fill the shortfall with any remaining cards — one inconsistent world
            # has negligible impact when averaging over K samples.
            extra = [c for c in remaining if c not in valid][: size - len(valid)]
            chosen = valid + extra

        assigned[p] = chosen
        for c in chosen:
            remaining.remove(c)

    world = engine.clone()
    # Reassigned the cards for that simulation.
    for p, cards in assigned.items():
        world.hands[p] = cards
    return world


# ---------------------------------------------------------------------------
# MCTS primitives
# ---------------------------------------------------------------------------


class _MCTSNode:
    __slots__ = ("visits", "value", "children", "untried", "prior", "child_priors")

    def __init__(self, untried_actions: list, prior: float = 1.0):
        self.visits: int = 0
        self.value: float = 0.0
        self.children: dict = {}
        self.untried: list = list(untried_actions)
        # prior: probability of the action that led TO this node, used by PUCT.
        # Defaults to 1.0 so plain UCB1 trees are unaffected.
        self.prior: float = prior
        # child_priors: {Card: float} filled by _run_mcts_az before expansion
        # so each new child receives the network's policy prior at creation time.
        self.child_priors: dict = {}

    def q(self) -> float:
        return self.value / self.visits if self.visits else 0.0

    def ucb1(self, parent_visits: int, c: float) -> float:
        if not self.visits:
            return float("inf")
        return self.q() + c * math.sqrt(math.log(parent_visits) / self.visits)

    def puct(self, parent_visits: int, c: float) -> float:
        """PUCT score used by AlphaZero-style MCTS.

        Combines exploitation (Q) with exploration scaled by the network prior (P):
            PUCT = Q + c · P · √N_parent / (1 + N_child)

        Unlike UCB1 (which uses log(N_parent)), the √N_parent term keeps
        exploration bonuses from collapsing too quickly, and the prior P
        steers search towards moves the network already considers promising.
        """
        return self.q() + c * self.prior * math.sqrt(parent_visits) / (1 + self.visits)

    def best_child(self, parent_visits: int, c: float) -> tuple:
        """Best child by UCB1 — used by the plain MCTS (no network)."""
        return max(
            self.children.items(),
            key=lambda kv: kv[1].ucb1(parent_visits, c),
        )

    def best_child_puct(self, parent_visits: int, c: float) -> tuple:
        """Best child by PUCT — used by AlphaZero MCTS."""
        return max(
            self.children.items(),
            key=lambda kv: kv[1].puct(parent_visits, c),
        )


def _apply_card(engine: JassEngine, card) -> None:
    engine.play_card(engine.current_player, card)
    if len(engine.current_trick) == 4:
        engine.resolve_trick()


def _is_terminal(engine: JassEngine) -> bool:
    return len(engine.history) == 9


def _rollout_value(engine: JassEngine) -> float:
    """Random play to terminal, mutating engine in place. Returns (scores[0] − scores[1]) / 157.
    Caller must pass a clone — engine is not safe to use after this call."""
    while not _is_terminal(engine):
        _apply_card(
            engine, random.choice(engine.get_valid_moves(engine.current_player))
        )
    return (engine.team_scores[0] - engine.team_scores[1]) / 157.0


def _run_mcts(engine: JassEngine, n_sims: int, c: float) -> _MCTSNode:
    """
    Run n_sims MCTS simulations on one fully-observed world.
    Returns the root node; caller reads Q-values from root.children.

    Each simulation follows four phases: Selection → Expansion → Rollout → Backprop.
    The tree is built incrementally: each simulation adds at most one new node.
    """
    # The root represents the current decision point.
    # untried = valid moves not yet turned into child nodes.
    root = _MCTSNode(engine.get_valid_moves(engine.current_player))

    for _ in range(n_sims):
        # Start every simulation from the root with a fresh copy of the world.
        # 'node' is our position in the TREE; 'sim' is the matching game state.
        node = root
        sim = engine.clone()

        # 'path' tracks every node visited this simulation so we can
        # backpropagate the final value back up to the root.
        path = [root]

        # ── SELECTION ──────────────────────────────────────────────────────
        # Walk down the tree, always picking the child with the highest UCB1
        # score, until we reach a node that still has untried actions (a leaf
        # in the current tree) or a terminal game state.
        #
        # Condition breakdown:
        #   not node.untried  → every valid move from this node has been tried
        #   node.children     → the node is not a dead-end (has at least one child)
        #   not _is_terminal  → the game is still going
        while not node.untried and node.children and not _is_terminal(sim):
            # Balances exploitation (high Q) and exploration (rarely visited).
            card, node = node.best_child(node.visits, c)
            # Advance the game simulation by playing the selected card.
            _apply_card(sim, card)
            path.append(node)

        # ── EXPANSION ──────────────────────────────────────────────────────
        # If the current node still has untried actions, add one new child.
        # We only expand one node per simulation (standard MCTS).
        if node.untried and not _is_terminal(sim):
            # Pick a random untried action.
            card = node.untried.pop(random.randrange(len(node.untried)))
            _apply_card(sim, card)

            # The new child's untried list = valid moves from the new state.
            # If the game just ended, there are no further moves.
            new_valid = (
                sim.get_valid_moves(sim.current_player) if not _is_terminal(sim) else []
            )
            child = _MCTSNode(new_valid)
            # Register the new child in the parent's children dict keyed by card.
            node.children[card] = child
            path.append(child)

        # ── ROLLOUT ────────────────────────────────────────────────────────
        # From the newly expanded node, simulate the rest of the game with
        # uniform-random play to get a noisy but unbiased value estimate.
        # Returns (team0_score − team1_score) / 157  in [−1, +1].
        # In AlphaZero this is replaced by a learned value network.
        value = _rollout_value(sim)

        # ── BACKPROPAGATION ────────────────────────────────────────────────
        # Propagate the outcome back through every node visited this simulation.
        # Each node accumulates visits and total value; Q = value / visits.
        for n in path:
            n.visits += 1
            n.value += value

    return root


def _card_worker(args: tuple) -> dict[str, float]:
    """
    Run MCTS on one sampled world for card play.
    Returns {card_idx_str: q_value} for all visited children.
    Card index is passed as string key to avoid Card pickling issues.
    """
    world, n_sims, c = args
    root = _run_mcts(world, n_sims, c)
    return {
        world.card_to_idx(card): child.q()
        for card, child in root.children.items()
        if child.visits > 0
    }


def _trump_worker(args: tuple) -> float:
    """
    Run MCTS on one sampled world for trump evaluation.
    Trump has already been committed in the world before this is called,
    so the world is already in card-play phase — _run_mcts works directly on it.
    Returns the root Q-value: (team0 - team1) / 157 averaged over all simulations.
    """
    world, n_sims, c = args
    root = _run_mcts(world, n_sims, c)
    return root.q()


# ---------------------------------------------------------------------------
# PIMC agent
# ---------------------------------------------------------------------------


class PIMC:
    """
    Perfect Information Monte Carlo agent for Jass.

    Card play
        Samples K worlds, dispatches each to a worker process for MCTS,
        averages Q-values across worlds, returns argmax over valid actions.

    Trump selection
        For each valid trump option samples K worlds, commits that trump in each,
        then dispatches all worlds to MCTS workers in one parallel batch.
        Returns the option with the highest average root Q-value.
        The same n_sims and c as card play are used — trump and card decisions
        are evaluated with the same search budget.

    Args:
        env      : JassEnv the agent plays in (injected by run_tournament).
        K        : Worlds sampled per decision.
        n_sims   : MCTS simulations per world.
        c        : UCB1 exploration constant.
        n_workers: Worker processes (defaults to cpu_count).
    """

    def __init__(
        self,
        env: JassEnv = None,
        K: int = 20,
        n_sims: int = 50,
        c: float = 1.41,
        n_workers: int | None = None,
    ):
        self.env = env
        self.K = K
        self.n_sims = n_sims
        self.c = c
        self.n_workers = n_workers
        self._pool: ProcessPoolExecutor | None = None

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.n_workers)
        return self._pool

    def close(self):
        """Shut down the worker pool. Call when done to free resources."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    # ------------------------------------------------------------------
    # Card play
    # ------------------------------------------------------------------

    def card_action(
        self,
        engine: JassEngine,
        player: int,
        action_mask: torch.Tensor,
    ) -> int:
        worlds = [sample_world(engine, player) for _ in range(self.K)]
        tasks = [(w, self.n_sims, self.c) for w in worlds]

        results = list(self._get_pool().map(_card_worker, tasks))

        action_value: dict[int, float] = {}
        action_count: dict[int, int] = {}
        for result in results:
            for idx, q in result.items():
                action_value[idx] = action_value.get(idx, 0.0) + q
                action_count[idx] = action_count.get(idx, 0) + 1

        valid = action_mask.nonzero(as_tuple=True)[0].tolist()
        # Team 1 (seats 1 & 3) should minimise team-0's advantage, not maximise it.
        sign = 1 if player % 2 == 0 else -1
        return max(
            valid,
            key=lambda i: (
                sign * action_value.get(i, 0.0) / max(action_count.get(i, 1), 1)
            ),
        )

    # ------------------------------------------------------------------
    # Trump selection
    # ------------------------------------------------------------------

    def trump_action(
        self,
        engine: JassEngine,
        player: int,
        action_mask: torch.Tensor,
        phase: Phase,
    ) -> int:
        valid = action_mask.nonzero(as_tuple=True)[0].tolist()

        # SCHIEBEN gets 4×K worlds so each of the 4 randomly-sampled colors
        # receives ~K evaluations on average — the same budget as each direct
        # trump option.  Without this, SCHIEBEN's estimate has 4× the variance
        # of any direct option and would be systematically underchosen.
        def n_worlds(action: int) -> int:
            return self.K * 4 if action == SCHIEBEN else self.K

        # Build all worlds upfront and flatten into one parallel batch
        action_worlds: list[tuple[int, JassEngine]] = []
        for action in valid:
            for _ in range(n_worlds(action)):
                world = sample_world(engine, player)
                self._set_trump_for_rollout(world, action, phase)
                action_worlds.append((action, world))

        tasks = [(w, self.n_sims, self.c) for _, w in action_worlds]
        values = list(self._get_pool().map(_trump_worker, tasks))

        # Aggregate per action; divide by actual count (not self.K) because
        # SCHIEBEN has a different world count than direct options.
        totals: dict[int, float] = {a: 0.0 for a in valid}
        counts: dict[int, int] = {a: 0 for a in valid}
        for (action, _), v in zip(action_worlds, values):
            totals[action] += v
            counts[action] += 1

        sign = 1 if player % 2 == 0 else -1
        return max(valid, key=lambda a: sign * totals[a] / counts[a])

    def _set_trump_for_rollout(
        self,
        world: JassEngine,
        action: int,
        phase: Phase,
    ) -> None:
        # first_player is always the original chooser — they lead the first trick
        # even when Schieben occurred (official Jass rule).
        first_player = self.env.first_player

        if action == SCHIEBEN:
            # The chooser passes; the partner ((chooser+2)%4) will commit to a suit.
            # We approximate the partner's choice with a random suit because
            # simulating their optimal decision would require a second level of rollouts.
            # trump_chooser = partner, matching how env._commit_trump works in phase 0B.
            partner = (self.env.trump_chooser + 2) % 4
            # Use the trump heuristic to approximate the partner's choice —
            # they pick the suit with the highest power score in their hand.
            trump_idx = best_trump_suit(world.hand_to_tensor(partner))
            world.set_trump(
                Color(trump_idx),
                first_player=first_player,
                trump_chooser=partner,
                schieben=True,
            )
        else:
            # Direct suit commitment.
            # trump_chooser = self.env.current_player (who is actually committing),
            # matching the fix in env._commit_trump.
            # schieben=True only when this is the forced phase-0B choice.
            world.set_trump(
                Color(action),
                first_player=first_player,
                trump_chooser=self.env.current_player,
                schieben=(phase == Phase.TRUMP_0B),
            )


# ---------------------------------------------------------------------------
# AlphaZero MCTS helpers
# ---------------------------------------------------------------------------


def _moves_to_mask(moves: list, engine: JassEngine) -> torch.Tensor:
    """Convert a list of valid Card objects to a 36-dim action mask tensor."""
    mask = torch.zeros(36)
    for card in moves:
        mask[engine.card_to_idx(card)] = 1.0
    return mask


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

    Returns a list of K root nodes, one per world (same as calling _run_mcts_az
    K times but much faster).
    """
    K = len(engines)

    # ── Root initialisation ──────────────────────────────────────────────────
    # Create one root per world and batch-evaluate all root priors in one shot.
    roots = [_MCTSNode(eng.get_valid_moves(eng.current_player)) for eng in engines]

    obs_batch = torch.stack([
        eng.get_state_for_choice(eng.current_player) for eng in engines
    ]).to(device)
    mask_batch = torch.stack([
        _moves_to_mask(eng.get_valid_moves(eng.current_player), eng) for eng in engines
    ]).to(device)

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
                    (1.0 - dirichlet_eps) * p + dirichlet_eps * noise[i].item()
                )
        else:
            for card in valid_moves:
                root.child_priors[card] = float(root_priors[eng.card_to_idx(card)])

    # ── n_sims simulation steps in lockstep across all K worlds ─────────────
    for _ in range(n_sims):
        # pending_eval: worlds that expanded a non-terminal child → need network
        # terminal_paths: worlds that hit a terminal → backprop now with scores
        pending_eval: list[tuple] = []   # (path, child, sim, new_valid)
        terminal_paths: list[tuple] = [] # (path, value)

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
                    if not _is_terminal(sim) else []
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
            obs_b = torch.stack([
                sim.get_state_for_choice(sim.current_player)
                for _, _, sim, _ in pending_eval
            ]).to(device)
            mask_b = torch.stack([
                _moves_to_mask(new_valid, sim)
                for _, _, sim, new_valid in pending_eval
            ]).to(device)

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
        Samples K worlds sequentially, runs _run_mcts_az on each,
        aggregates visit counts across worlds, returns the normalised
        visit-count policy vector π and the greedy action.

        Running worlds sequentially (no ProcessPoolExecutor) avoids the
        pickling problem — PyTorch models cannot be sent to subprocesses
        without extra infrastructure.  The cost is acceptable because each
        simulation is a cheap network forward pass rather than a full rollout.

    Trump selection
        Uses the network's policy head directly (no search).
        With only 5 actions and no sequential play yet to exploit, MCTS
        adds little beyond what the policy prior already knows.

    Args:
        net    : AlphaZeroNetwork (should be in eval mode during self-play).
        env    : JassEnv the agent plays in (injected by run_tournament).
        K      : Worlds sampled per card decision.
        n_sims : MCTS simulations per world.
        c      : PUCT exploration constant.
        device : Torch device.
    """

    def __init__(
        self,
        net: "AlphaZeroNetwork",
        env: "JassEnv",
        K: int = 8,
        n_sims: int = 100,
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
            training: When True, Dirichlet noise is added to root priors so the
                search explores moves the network underweights.  Set to False
                during evaluation to get deterministic, noise-free results.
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
            worlds, self.n_sims, self.c, self.net, self.device,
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

        # Select among legal actions only, mirroring PIMC.card_action.
        # Using argmax over the full 36-dim tensor would break for team-1:
        # sign*pi is negative for legal actions and 0 for illegal ones, so
        # argmax would always return an illegal action index.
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
            pi = self.net.policy_probs(
                obs.unsqueeze(0).to(self.device),
                phase,
                mask.unsqueeze(0).to(self.device),
            ).squeeze(0).cpu()
        # Team-1 players also minimise, but with only 5 trump actions and
        # a value-head-trained network the policy prior is already calibrated.
        sign = 1 if self.env.current_player % 2 == 0 else -1
        action = int((sign * pi).argmax().item())
        return pi, action
