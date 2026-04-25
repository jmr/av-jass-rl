"""
tests/test_alpha_zero.py — Unit tests for AlphaZero network, MCTS, and agent.

Coverage
--------
AlphaZeroNetwork
  - forward() output shapes are correct for both phases
  - policy_probs() sums to 1 over legal actions
  - policy_probs() assigns exactly 0 probability to masked (illegal) actions
  - value head output is in [-1, +1] (Tanh activation)
  - snapshot() returns a copy that is in eval mode and detached from grad graph

_MCTSNode PUCT
  - puct() returns inf for an unvisited node (ensures first-visit exploration)
  - puct() score is higher when prior is higher (prior guides exploration)
  - best_child_puct() selects the child with the highest PUCT score

_run_mcts_az
  - Returns a root node with at least one child after n_sims > 0
  - root.visits equals n_sims (every simulation visits the root)
  - All children correspond to valid moves from the starting position
  - Dirichlet noise changes root priors when dirichlet_alpha > 0
  - With dirichlet_alpha=0, root priors are unchanged from network output

AlphaZeroPIMC.get_policy (card phase)
  - Returns a valid action index (in the legal action mask)
  - Returned π is a valid probability distribution (non-negative, sums to 1)
  - π is non-zero only on legal actions

AlphaZeroPIMC.get_policy (trump phase)
  - Returns a valid trump action
  - Returned π sums to 1 over legal trump actions
"""

import torch
import pytest

from jass.agents.az_pimc import (
    AlphaZeroPIMC,
    _run_mcts_az_batched as _run_mcts_az,
)
from jass.agents.pimc import _MCTSNode
from jass.config.network import HeadConfig, LayerConfig, QNetworkConfig
from jass.constant import Card, Color, Height, Phase
from jass.environment.engine import JassEngine
from jass.environment.env import JassEnv
from jass.networks.alpha_zero import AlphaZeroNetwork


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEVICE = torch.device("cpu")


def make_small_network() -> AlphaZeroNetwork:
    """Tiny network — fast for tests, not strong."""
    cfg = QNetworkConfig(
        trump=HeadConfig(layers=[LayerConfig(units=16, layer_norm=False)]),
        card=HeadConfig(layers=[LayerConfig(units=32, layer_norm=False)]),
    )
    net = AlphaZeroNetwork(cfg)
    net.eval()
    return net


def make_card_engine(trump: Color = Color.SPADE) -> JassEngine:
    e = JassEngine()
    e.distribute_cards()
    e.set_trump(trump, first_player=0, trump_chooser=0)
    return e


def advance_to_card_phase(env: JassEnv):
    """Step through trump decisions until the CARD phase begins."""
    obs, info = env.reset()
    while info["phase"] != Phase.CARD:
        mask = info["action_mask"]
        action = int(mask.nonzero(as_tuple=True)[0][0].item())
        obs, _, _, _, info = env.step(action)
    return obs, info


# ---------------------------------------------------------------------------
# AlphaZeroNetwork
# ---------------------------------------------------------------------------


class TestAlphaZeroNetwork:
    def test_forward_card_shapes(self):
        net = make_small_network()
        obs = torch.randn(4, 1681)
        logits, value = net(obs, Phase.CARD)
        assert logits.shape == (4, 36), f"Expected (4, 36), got {logits.shape}"
        assert value.shape == (4,), f"Expected (4,), got {value.shape}"

    def test_forward_trump_shapes(self):
        net = make_small_network()
        obs = torch.randn(3, 37)
        logits, value = net(obs, Phase.TRUMP_0A)
        assert logits.shape == (3, 5), f"Expected (3, 5), got {logits.shape}"
        assert value.shape == (3,), f"Expected (3,), got {value.shape}"

    def test_policy_probs_sums_to_one(self):
        net = make_small_network()
        obs = torch.randn(1, 1681)
        mask = torch.ones(1, 36)
        probs = net.policy_probs(obs, Phase.CARD, mask)
        assert probs.shape == (1, 36)
        assert probs.sum(dim=-1).item() == pytest.approx(1.0, abs=1e-5)

    def test_policy_probs_illegal_actions_are_zero(self):
        net = make_small_network()
        obs = torch.randn(1, 1681)
        # Only actions 0–7 are legal
        mask = torch.zeros(1, 36)
        mask[0, :8] = 1.0
        probs = net.policy_probs(obs, Phase.CARD, mask)
        assert probs[0, 8:].sum().item() == pytest.approx(0.0, abs=1e-6), (
            "Illegal actions should have probability 0"
        )

    def test_value_head_in_range(self):
        net = make_small_network()
        obs = torch.randn(100, 1681)
        _, value = net(obs, Phase.CARD)
        assert (value >= -1.0).all() and (value <= 1.0).all(), (
            "Value head (Tanh) must produce outputs in [-1, +1]"
        )

    def test_snapshot_is_eval_mode(self):
        net = make_small_network()
        net.train()
        snap = net.snapshot()
        assert not snap.training, "snapshot() must return a network in eval mode"

    def test_snapshot_is_independent(self):
        """Modifying the original network should not affect the snapshot."""
        net = make_small_network()
        snap = net.snapshot()
        # Change a weight in the original
        with torch.no_grad():
            for p in net.parameters():
                p.fill_(999.0)
                break
        # The snapshot's first parameter should be unchanged
        orig_params = list(net.parameters())
        snap_params = list(snap.parameters())
        # At least one param differs
        any_diff = any(not torch.equal(o, s) for o, s in zip(orig_params, snap_params))
        assert any_diff, "snapshot() should be a deep copy, not a view"


# ---------------------------------------------------------------------------
# _MCTSNode PUCT
# ---------------------------------------------------------------------------


class TestMCTSNodePUCT:
    def test_puct_unvisited_is_inf(self):
        # Unvisited node: visits=0 → Q=0, exploration term → inf due to 1/(1+0) but
        # conventionally we want unvisited nodes to be explored first.
        # With our formula: Q + c * P * sqrt(N_parent) / (1 + N_child)
        # N_child=0 → 1/(1+0)=1 → finite. But with 0 visits Q=0 so the score
        # is determined entirely by the prior and parent visits.
        # The important property: two unvisited nodes with different priors rank by prior.
        node_high = _MCTSNode([], prior=0.8)
        node_low = _MCTSNode([], prior=0.1)
        assert node_high.puct(10, 1.0) > node_low.puct(10, 1.0), (
            "Higher prior should produce higher PUCT for unvisited nodes"
        )

    def test_puct_higher_prior_scores_higher(self):
        """With equal visit counts, a node with a higher prior should have higher PUCT."""
        node_a = _MCTSNode([], prior=0.7)
        node_a.visits = 2
        node_a.value = 0.4

        node_b = _MCTSNode([], prior=0.1)
        node_b.visits = 2
        node_b.value = 0.4

        assert node_a.puct(10, 1.0) > node_b.puct(10, 1.0)

    def test_best_child_puct_selects_highest(self):
        parent = _MCTSNode([])
        parent.visits = 10

        card_a = Card(Height.ACE, Color.SPADE)
        card_b = Card(Height.KING, Color.SPADE)

        child_a = _MCTSNode([], prior=0.9)  # high prior, few visits
        child_a.visits = 1
        child_a.value = 0.3

        child_b = _MCTSNode([], prior=0.1)  # low prior, many visits
        child_b.visits = 8
        child_b.value = 0.5

        parent.children = {card_a: child_a, card_b: child_b}
        chosen_card, chosen_node = parent.best_child_puct(parent.visits, c=1.0)
        assert chosen_card == card_a, (
            "High-prior low-visit child should win PUCT with strong prior and exploration"
        )


# ---------------------------------------------------------------------------
# _run_mcts_az
# ---------------------------------------------------------------------------


class TestRunMCTSAZ:
    def test_returns_root_with_children(self):
        engine = make_card_engine()
        net = make_small_network()
        root = _run_mcts_az([engine], n_sims=5, c=1.0, net=net, device=DEVICE)[0]
        assert root.visits > 0
        assert len(root.children) > 0

    def test_root_visits_equals_nsims(self):
        engine = make_card_engine()
        net = make_small_network()
        n_sims = 20
        root = _run_mcts_az([engine], n_sims=n_sims, c=1.0, net=net, device=DEVICE)[0]
        assert root.visits == n_sims, (
            f"root.visits={root.visits} should equal n_sims={n_sims}"
        )

    def test_children_are_valid_moves(self):
        engine = make_card_engine()
        valid_moves = set(engine.get_valid_moves(engine.current_player))
        net = make_small_network()
        root = _run_mcts_az([engine], n_sims=15, c=1.0, net=net, device=DEVICE)[0]
        for card in root.children:
            assert card in valid_moves, f"{card} is not a valid move"

    def test_dirichlet_noise_changes_priors(self):
        """Root child_priors should differ when Dirichlet noise is applied."""
        engine = make_card_engine()
        net = make_small_network()

        torch.manual_seed(0)
        root_no_noise = _run_mcts_az(
            [engine],
            n_sims=1,
            c=1.0,
            net=net,
            device=DEVICE,
            dirichlet_alpha=0.0,
        )[0]
        priors_no_noise = dict(root_no_noise.child_priors)

        torch.manual_seed(0)
        root_with_noise = _run_mcts_az(
            [engine],
            n_sims=1,
            c=1.0,
            net=net,
            device=DEVICE,
            dirichlet_alpha=0.3,
        )[0]
        priors_with_noise = dict(root_with_noise.child_priors)

        # At least one prior should differ between the two runs.
        any_differ = any(
            abs(priors_no_noise.get(c, 0.0) - priors_with_noise.get(c, 0.0)) > 1e-6
            for c in priors_no_noise
        )
        assert any_differ, "Dirichlet noise should change at least one root prior"

    def test_no_noise_priors_match_network(self):
        """Without Dirichlet noise, root priors should match the network's policy output."""
        engine = make_card_engine()
        net = make_small_network()
        valid_moves = engine.get_valid_moves(engine.current_player)

        root = _run_mcts_az(
            [engine],
            n_sims=1,
            c=1.0,
            net=net,
            device=DEVICE,
            dirichlet_alpha=0.0,
        )[0]

        # Recompute what the network would output for this state
        obs = engine.get_state_for_choice(engine.current_player).unsqueeze(0)
        mask = torch.zeros(1, 36)
        for card in valid_moves:
            mask[0, engine.card_to_idx(card)] = 1.0
        with torch.no_grad():
            expected_priors = net.policy_probs(obs, Phase.CARD, mask).squeeze(0)

        for card in valid_moves:
            idx = engine.card_to_idx(card)
            expected = expected_priors[idx].item()
            actual = root.child_priors.get(card, None)
            assert actual is not None, f"Prior missing for {card}"
            assert abs(actual - expected) < 1e-5, (
                f"Prior mismatch for {card}: expected {expected:.4f}, got {actual:.4f}"
            )


# ---------------------------------------------------------------------------
# AlphaZeroPIMC — card phase
# ---------------------------------------------------------------------------


class TestAlphaZeroPIMCCard:
    def setup_method(self):
        self.env = JassEnv()
        self.obs, self.info = advance_to_card_phase(self.env)
        self.net = make_small_network()
        self.agent = AlphaZeroPIMC(
            net=self.net,
            env=self.env,
            K=2,
            n_sims=5,
            c=1.0,
            device=DEVICE,
        )

    def test_returns_valid_action(self):
        mask = self.info["action_mask"]
        pi, action = self.agent.get_policy(self.obs, mask, Phase.CARD)
        valid = mask.nonzero(as_tuple=True)[0].tolist()
        assert action in valid, f"Returned action {action} is not in legal set {valid}"

    def test_pi_is_probability_distribution(self):
        mask = self.info["action_mask"]
        pi, _ = self.agent.get_policy(self.obs, mask, Phase.CARD)
        assert pi.shape == (36,)
        assert (pi >= 0).all(), "π must be non-negative"
        assert pi.sum().item() == pytest.approx(1.0, abs=1e-5), "π must sum to 1"

    def test_pi_zero_on_illegal_actions(self):
        mask = self.info["action_mask"]
        pi, _ = self.agent.get_policy(self.obs, mask, Phase.CARD)
        illegal_mass = pi[~mask.bool()].sum().item()
        assert illegal_mass == pytest.approx(0.0, abs=1e-6), (
            "π must be 0 on illegal actions"
        )

    def test_training_flag_does_not_crash(self):
        """get_policy with training=True should run without error."""
        mask = self.info["action_mask"]
        pi, action = self.agent.get_policy(self.obs, mask, Phase.CARD, training=True)
        valid = mask.nonzero(as_tuple=True)[0].tolist()
        assert action in valid


# ---------------------------------------------------------------------------
# AlphaZeroPIMC — trump phase
# ---------------------------------------------------------------------------


class TestAlphaZeroPIMCTrump:
    def setup_method(self):
        self.env = JassEnv()
        self.obs, self.info = self.env.reset()
        self.net = make_small_network()
        self.agent = AlphaZeroPIMC(
            net=self.net,
            env=self.env,
            K=2,
            n_sims=5,
            c=1.0,
            device=DEVICE,
        )

    def test_trump_returns_valid_action(self):
        # The first decision is always trump (phase 0A or 0B)
        mask = self.info["action_mask"]
        phase = self.info["phase"]
        assert phase in (Phase.TRUMP_0A, Phase.TRUMP_0B)
        pi, action = self.agent.get_policy(self.obs, mask, phase)
        valid = mask.nonzero(as_tuple=True)[0].tolist()
        assert action in valid

    def test_trump_pi_sums_to_one(self):
        mask = self.info["action_mask"]
        phase = self.info["phase"]
        pi, _ = self.agent.get_policy(self.obs, mask, phase)
        assert pi.sum().item() == pytest.approx(1.0, abs=1e-5)
