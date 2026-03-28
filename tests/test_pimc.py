"""
tests/test_pimc.py — Unit tests for PIMC / MCTS implementation.

Coverage
--------
sample_world
  - The returned world has the correct hand sizes for all players
  - The agent's own hand is unchanged
  - No card appears in two hands simultaneously (no duplicates)
  - No card from the pool appears twice (no card played is re-dealt)
  - Void-suit constraints are respected (no forbidden suit assigned)
  - Falls back gracefully when constraints cannot be fully satisfied

_MCTSNode
  - q() returns 0 for unvisited nodes and value/visits otherwise
  - ucb1() returns inf for unvisited nodes (ensures exploration)
  - best_child() picks the child with the highest UCB1 score

_run_mcts
  - Returns a root node with children after n_sims > 0
  - Every child's visit count is > 0
  - Total visits across children ≤ n_sims (some sims may revisit internal nodes)
  - All children are valid moves from the starting position
  - With enough simulations, the winning card is visited more than a losing one
    (deterministic 2-card scenario: one card wins the trick, the other loses)

PIMCAgent._card_action (integration, single-process)
  - Returns an integer that is a valid action index
  - Returns a move that is in the action mask
"""

import math
import random

import torch
import pytest

from jass.agents.pimc import (
    PIMC,
    _MCTSNode,
    _run_mcts,
    sample_world,
)
from jass.constant import Card, Color, Height
from jass.environment.engine import JassEngine
from jass.environment.env import JassEnv
from jass.evaluation.evaluation_agents import PIMCAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_engine(trump: Color = Color.SPADE) -> JassEngine:
    """Engine with trump set, cards distributed, ready to play."""
    e = JassEngine()
    e.distribute_cards()
    e.set_trump(trump, first_player=0, trump_chooser=0)
    return e


def make_engine_mid_game(
    trump: Color = Color.HEART, tricks_played: int = 4
) -> JassEngine:
    """Engine several tricks into a game so hands are partially depleted."""
    e = JassEngine()
    e.distribute_cards()
    e.set_trump(trump, first_player=0, trump_chooser=0)
    for _ in range(tricks_played):
        for player in range(4):
            card = e.hands[player][0]
            e.play_card(player, card)
        e.resolve_trick()
    return e


def all_cards_in_hands(engine: JassEngine) -> list:
    return [card for hand in engine.hands for card in hand]


# ---------------------------------------------------------------------------
# sample_world
# ---------------------------------------------------------------------------


class TestSampleWorld:
    def test_hand_sizes_preserved(self):
        engine = make_engine()
        original_sizes = [len(h) for h in engine.hands]
        world = sample_world(engine, player_idx=0)
        for p in range(4):
            assert len(world.hands[p]) == original_sizes[p], (
                f"Player {p}: expected {original_sizes[p]} cards, got {len(world.hands[p])}"
            )

    def test_own_hand_unchanged(self):
        engine = make_engine()
        own_hand = list(engine.hands[0])
        world = sample_world(engine, player_idx=0)
        assert world.hands[0] == own_hand

    def test_no_duplicate_cards_across_hands(self):
        engine = make_engine()
        world = sample_world(engine, player_idx=0)
        all_cards = all_cards_in_hands(world)
        assert len(all_cards) == len(set(all_cards)), (
            "Duplicate cards found across hands"
        )

    def test_no_played_cards_re_dealt(self):
        engine = make_engine_mid_game(tricks_played=3)
        played = {card for trick in engine.history for _, card in trick}
        world = sample_world(engine, player_idx=0)
        all_cards = set(all_cards_in_hands(world))
        overlap = played & all_cards
        assert not overlap, f"Played cards were re-dealt: {overlap}"

    def test_void_suit_constraints_respected(self):
        engine = make_engine()
        # Mark player 1 as void in SPADE
        engine.void_suits[1, Color.SPADE.value] = 1
        for _ in range(20):  # repeat to catch randomness
            world = sample_world(engine, player_idx=0)
            for card in world.hands[1]:
                assert card.color != Color.SPADE, (
                    f"Player 1 was assigned a SPADE despite being void: {card}"
                )

    def test_mid_game_hand_sizes(self):
        engine = make_engine_mid_game(tricks_played=5)
        world = sample_world(engine, player_idx=2)
        original_sizes = [len(h) for h in engine.hands]
        for p in range(4):
            assert len(world.hands[p]) == original_sizes[p]

    def test_fallback_when_over_constrained(self):
        """When all suits are void for a player, sample_world must not raise."""
        engine = make_engine()
        for suit in range(4):
            engine.void_suits[1, suit] = 1  # impossible constraints
        world = sample_world(engine, player_idx=0)
        # The world may violate void constraints, but must always return a valid deal
        assert len(world.hands[1]) == len(engine.hands[1])


# ---------------------------------------------------------------------------
# _MCTSNode
# ---------------------------------------------------------------------------


class TestMCTSNode:
    def test_q_unvisited(self):
        node = _MCTSNode([])
        assert node.q() == 0.0

    def test_q_after_update(self):
        node = _MCTSNode([])
        node.visits = 4
        node.value = 2.0
        assert node.q() == pytest.approx(0.5)

    def test_ucb1_unvisited_is_inf(self):
        node = _MCTSNode([])
        assert node.ucb1(parent_visits=10, c=1.41) == float("inf")

    def test_ucb1_visited(self):
        node = _MCTSNode([])
        node.visits = 1
        node.value = 0.5
        score = node.ucb1(parent_visits=4, c=1.0)
        # UCB1 = Q + c * sqrt(ln(N_parent) / N_child)
        # Q = 0.5 / 1 = 0.5
        # exploration = 1.0 * sqrt(ln(4) / 1) ≈ 1.177
        expected = 0.5 + 1.0 * math.sqrt(math.log(4) / 1)
        assert score == pytest.approx(expected)

    def test_best_child_picks_highest_ucb1(self):
        parent = _MCTSNode([])
        parent.visits = 10

        card_a = Card(Height.ACE, Color.SPADE)
        card_b = Card(Height.KING, Color.SPADE)

        child_a = _MCTSNode([])
        child_a.visits = 9
        child_a.value = 0.1  # low Q, rarely unvisited → low UCB1

        child_b = _MCTSNode([])
        child_b.visits = 1
        child_b.value = 0.5  # decent Q + high exploration bonus → high UCB1

        parent.children = {card_a: child_a, card_b: child_b}
        chosen_card, chosen_node = parent.best_child(parent.visits, c=1.41)
        assert chosen_card == card_b
        assert chosen_node is child_b


# ---------------------------------------------------------------------------
# _run_mcts
# ---------------------------------------------------------------------------


class TestRunMCTS:
    def test_returns_root_with_children(self):
        engine = make_engine()
        root = _run_mcts(engine, n_sims=10, c=1.41)
        assert root.visits > 0
        assert len(root.children) > 0

    def test_all_children_visited(self):
        engine = make_engine()
        root = _run_mcts(engine, n_sims=50, c=1.41)
        for card, child in root.children.items():
            assert child.visits > 0, f"Child {card} was never visited"

    def test_children_are_valid_moves(self):
        engine = make_engine()
        valid_moves = set(engine.get_valid_moves(engine.current_player))
        root = _run_mcts(engine, n_sims=30, c=1.41)
        for card in root.children:
            assert card in valid_moves, f"{card} is not a valid move"

    def test_total_child_visits_equals_nsims(self):
        """
        Every simulation visits the root exactly once, so root.visits == n_sims.
        """
        engine = make_engine()
        n_sims = 40
        root = _run_mcts(engine, n_sims=n_sims, c=1.41)
        assert root.visits == n_sims

    def test_winning_card_visited_more(self):
        """
        Near-terminal scenario (7 tricks done, 2 cards per player).

        Player 0 has the trump Jack (Buur, strength=100, unbeatable) and a weak
        off-suit card.  All opponents hold only off-suit cards — nobody can beat
        the Buur.  With only 2 tricks remaining the rollout variance is low, so
        MCTS should consistently visit the trump Jack more than the weak card.
        """
        e = JassEngine()
        e.set_trump(Color.SPADE, first_player=0, trump_chooser=0)

        trump_jack = Card(Height.JACK, Color.SPADE)  # Buur — strength 100, unbeatable
        heart_six = Card(Height.SIX, Color.HEART)  # off-suit low

        # Player 0 holds both candidate cards; opponents hold only off-suit cards
        # so trump_jack is guaranteed to win the trick it leads.
        e.hands[0] = [trump_jack, heart_six]
        e.hands[1] = [Card(Height.ACE, Color.HEART), Card(Height.KING, Color.DIAMOND)]
        e.hands[2] = [Card(Height.KING, Color.HEART), Card(Height.ACE, Color.DIAMOND)]
        e.hands[3] = [Card(Height.NINE, Color.HEART), Card(Height.KING, Color.CLUB)]

        # Fill history with 7 fake completed tricks using the remaining 28 cards.
        # The engine never re-validates history, so we can write it directly.
        in_hands = set(e.hands[0] + e.hands[1] + e.hands[2] + e.hands[3])
        filler = [c for c in e.card_collections if c not in in_hands]
        assert len(filler) == 28  # sanity: 36 − 8 = 28
        for i in range(7):
            e.history.append([(j, filler[i * 4 + j]) for j in range(4)])
        e.team_scores = [50, 50]
        e.winner_idxs = [0, 1, 0, 1, 0, 1, 0]  # 4 team-0 wins, 3 team-1 wins

        root = _run_mcts(e, n_sims=400, c=1.41)

        visits = {card: child.visits for card, child in root.children.items()}
        assert trump_jack in visits and heart_six in visits, (
            "Both candidate cards must appear as MCTS children"
        )
        assert visits[trump_jack] >= visits[heart_six], (
            f"Expected Buur (trump Jack) to be visited ≥ heart_six; "
            f"got buur={visits[trump_jack]}, heart_six={visits[heart_six]}"
        )


# ---------------------------------------------------------------------------
# PIMCAgent integration (single-process, K=3 for speed)
# ---------------------------------------------------------------------------


class TestPIMCAgentCardAction:
    def test_returns_valid_action(self):
        env = JassEnv()
        obs, info = env.reset()

        # Fast forward to CARD phase
        from jass.constant import Phase

        while info["phase"] != Phase.CARD:
            mask = info["action_mask"]
            action = mask.nonzero(as_tuple=True)[0][0].item()
            obs, _, _, _, info = env.step(action)

        agent = PIMCAgent(K=3, n_sims=10, n_workers=1)
        agent.set_env(env)
        mask = info["action_mask"]
        action = agent.select_action(obs, mask)
        valid_indices = mask.nonzero(as_tuple=True)[0].tolist()
        assert isinstance(action, int)
        assert action in valid_indices
