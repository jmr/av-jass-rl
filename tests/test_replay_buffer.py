"""
tests/test_replay_buffer.py — Tests for UniformBuffer, PERBuffer, and DQNBuffers.

Coverage:
  SumTree
    - correct total after insertions
    - sampling lands on correct leaf
    - priority update propagates to root
    - circular overwrite keeps total consistent

  PERBuffer
    - length tracking
    - new transitions get max priority
    - high-priority transitions sampled more often than low-priority ones
    - IS weights are in (0, 1] and inversely proportional to priority
    - update_priority changes sampling frequency
    - update_reward overwrites stored reward
    - retroactive trump reward update
    - beta anneals toward 1.0 over time

  UniformBuffer
    - length tracking and circular overwrite
    - all transitions sampled with equal frequency
    - IS weights are all 1.0
    - update_priority is a no-op
    - update_reward works correctly

  DQNBuffers (PER variant via PERBufferConfig)
    - no-arg default produces PER buffers
    - hyperparams forwarded from config
    - buffer_for() routes to the right buffer

  DQNBuffers (Uniform variant via UniformBufferConfig)
    - uniform config produces UniformBuffer instances
    - capacities forwarded from config
    - IS weights are all 1.0
"""

import random
import pytest
import torch

from jass.buffers import (
    Transition,
    SumTree,
    PERBuffer,
    UniformBuffer,
    DQNBuffers,
)
from jass.config.replay_buffer import PERBufferConfig, UniformBufferConfig
from jass.constant import Phase


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_transition(reward: float = 0.0, phase: Phase = Phase.CARD) -> Transition:
    """Create a minimal dummy transition."""
    return Transition(
        obs      = torch.zeros(4),
        action   = 0,
        reward   = reward,
        next_obs = torch.zeros(4),
        done     = False,
        phase    = phase,
    )


def add_to_per(buf: PERBuffer, n: int, phase: Phase = Phase.CARD):
    """Add n dummy transitions to a PERBuffer."""
    for _ in range(n):
        buf.add(torch.zeros(4), 0, 0.0, torch.zeros(4), False, phase)


def add_to_uniform(buf: UniformBuffer, n: int, phase: Phase = Phase.CARD):
    """Add n dummy transitions to a UniformBuffer."""
    for _ in range(n):
        buf.add(torch.zeros(4), 0, 0.0, torch.zeros(4), False, phase)


# ---------------------------------------------------------------------------
# SumTree
# ---------------------------------------------------------------------------

class TestSumTree:
    def test_total_starts_at_zero(self):
        tree = SumTree(capacity=8)
        assert tree.total == 0.0

    def test_total_after_insertions(self):
        """Root must equal the sum of all leaf priorities."""
        tree = SumTree(capacity=8)
        priorities = [3.0, 6.0, 5.0, 6.0, 2.0, 4.0, 7.0, 3.0]
        for p in priorities:
            t = make_transition()
            t.priority = p
            tree.add(t)
        assert abs(tree.total - sum(priorities)) < 1e-5

    def test_size_tracking(self):
        tree = SumTree(capacity=8)
        for i in range(5):
            tree.add(make_transition())
        assert tree.size == 5

    def test_size_capped_at_capacity(self):
        tree = SumTree(capacity=4)
        for _ in range(10):
            tree.add(make_transition())
        assert tree.size == 4

    def test_circular_overwrite_keeps_total_consistent(self):
        """After filling and overwriting, total must still equal sum of current leaves."""
        capacity = 4
        tree = SumTree(capacity=capacity)
        # Fill with priority 1.0 each
        for _ in range(capacity):
            t = make_transition(); t.priority = 1.0
            tree.add(t)
        assert abs(tree.total - 4.0) < 1e-5

        # Overwrite with priority 5.0 each — total should become 4 * 5.0
        for _ in range(capacity):
            t = make_transition(); t.priority = 5.0
            tree.add(t)
        assert abs(tree.total - 20.0) < 1e-5

    def test_sample_one_returns_valid_position(self):
        tree = SumTree(capacity=8)
        for _ in range(8):
            t = make_transition(); t.priority = 1.0
            tree.add(t)
        for _ in range(20):
            v = random.uniform(0, tree.total)
            pos, transition = tree.sample_one(v)
            assert 0 <= pos < 8
            assert transition is not None

    def test_sample_proportional_to_priority(self):
        """
        With one high-priority leaf and many low-priority leaves, the high one
        must be sampled roughly proportional to its share of total priority.
        """
        capacity = 8
        tree = SumTree(capacity=capacity)

        # 7 transitions with priority 1, 1 with priority 100
        for i in range(capacity):
            t = make_transition(); t.priority = 100.0 if i == 0 else 1.0
            tree.add(t)

        # Sample many times and count hits on position 0
        N = 10_000
        hits = sum(
            1 for _ in range(N)
            if tree.sample_one(random.uniform(0, tree.total))[0] == 0
        )
        expected_fraction = 100.0 / tree.total   # ≈ 100/107 ≈ 0.935
        assert abs(hits / N - expected_fraction) < 0.02

    def test_update_propagates_to_root(self):
        tree = SumTree(capacity=4)
        for _ in range(4):
            t = make_transition(); t.priority = 1.0
            tree.add(t)
        old_total = tree.total  # 4.0

        # Update position 0 from priority 1.0 to 10.0
        tree.update(0, 10.0)
        assert abs(tree.total - (old_total - 1.0 + 10.0)) < 1e-5

    def test_leaf_index_formula(self):
        """Leaf at data position p must map to tree index p + capacity."""
        tree = SumTree(capacity=16)
        for p in range(16):
            assert tree._leaf_index(p) == p + 16


# ---------------------------------------------------------------------------
# PERBuffer
# ---------------------------------------------------------------------------

class TestPERBuffer:
    def test_empty_length(self):
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        assert len(buf) == 0

    def test_length_increases_with_adds(self):
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        add_to_per(buf, 10)
        assert len(buf) == 10

    def test_length_capped_at_capacity(self):
        buf = PERBuffer(capacity=10, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        add_to_per(buf, 50)
        assert len(buf) == 10

    def test_new_transition_gets_max_priority(self):
        """
        New transitions must receive max_priority so they are guaranteed to
        be sampled at least once before their real TD-error is known.
        max_priority is updated in O(1) by update_priority().
        """
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        buf.add(torch.zeros(4), 0, 0.0, torch.zeros(4), False, Phase.CARD)
        assert buf.max_priority == pytest.approx(1.0)

        # Raise the priority of transition 0 — max_priority must follow
        buf.update_priority(0, td_error=5.0)
        expected_max = (5.0 + buf.eps) ** buf.alpha
        assert buf.max_priority == pytest.approx(expected_max, rel=1e-4)

        # New transition must get this updated max, not the stale 1.0
        buf.add(torch.zeros(4), 1, 1.0, torch.zeros(4), False, Phase.CARD)
        new_leaf_priority = buf._tree.tree[buf._tree._leaf_index(1)]
        assert new_leaf_priority == pytest.approx(expected_max, rel=1e-4)

    def test_cannot_sample_more_than_stored(self):
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        add_to_per(buf, 5)
        with pytest.raises(AssertionError):
            buf.sample(10)

    def test_sample_returns_correct_batch_size(self):
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        add_to_per(buf, 50)
        transitions, indices, weights = buf.sample(16)
        assert len(transitions) == 16
        assert len(indices) == 16
        assert weights.shape == (16,)

    def test_is_weights_in_valid_range(self):
        """IS weights must be in (0, 1] — they are normalised by the max weight."""
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        add_to_per(buf, 50)
        _, _, weights = buf.sample(32)
        assert (weights > 0).all()
        assert (weights <= 1.0 + 1e-6).all()

    def test_max_weight_is_one(self):
        """After normalisation the maximum IS weight must be exactly 1.0."""
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        add_to_per(buf, 50)
        _, _, weights = buf.sample(32)
        assert abs(weights.max().item() - 1.0) < 1e-5

    def test_high_priority_sampled_more_often(self):
        """
        A transition with priority 100× higher than the others must be sampled
        roughly 100× more often (within statistical tolerance).
        """
        buf = PERBuffer(capacity=100, alpha=1.0, beta_start=0.4, beta_steps=100_000, eps=0.0)
        # Add 99 transitions with priority ~1 (td_error=1)
        add_to_per(buf, 99)
        for i in range(99):
            buf.update_priority(i, td_error=1.0)

        # Add 1 transition with priority ~100 (td_error=100)
        buf.add(torch.zeros(4), 0, 0.0, torch.zeros(4), False, Phase.CARD)
        buf.update_priority(99, td_error=100.0)

        counts = {i: 0 for i in range(100)}
        N = 5_000
        for _ in range(N):
            _, indices, _ = buf.sample(1)
            counts[indices[0]] += 1

        high_priority_rate = counts[99] / N
        # Expected: 100 / (99*1 + 100) ≈ 0.503
        assert high_priority_rate > 0.40, (
            f"High-priority transition sampled only {high_priority_rate:.2%}"
        )

    def test_update_priority_changes_sampling_frequency(self):
        """After update_priority, a formerly-high-priority transition should be sampled less."""
        buf = PERBuffer(capacity=10, alpha=1.0, beta_start=0.4, beta_steps=100_000, eps=0.0)
        add_to_per(buf, 10)

        # Give transition 0 a very high priority
        for i in range(10):
            buf.update_priority(i, td_error=1.0)
        buf.update_priority(0, td_error=100.0)

        # Count samples before update
        before = sum(1 for _ in range(1000) if buf.sample(1)[1][0] == 0)

        # Lower its priority back to 1
        buf.update_priority(0, td_error=1.0)

        # Count samples after update
        after = sum(1 for _ in range(1000) if buf.sample(1)[1][0] == 0)

        assert before > after * 3, (
            f"Priority update didn't reduce sampling: before={before}, after={after}"
        )

    def test_update_reward_overwrites_stored_reward(self):
        buf = PERBuffer(capacity=10, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        buf.add(torch.zeros(4), 0, 0.0, torch.zeros(4), False, Phase.TRUMP_0A)
        buf.update_reward(0, reward=0.5)
        # Sample until we get position 0, then check its reward
        for _ in range(100):
            transitions, indices, _ = buf.sample(1)
            if indices[0] == 0:
                assert transitions[0].reward == 0.5
                return
        pytest.fail("Position 0 was never sampled in 100 attempts")

    def test_retroactive_trump_reward(self):
        """
        Simulates the trump replay pattern: store with reward=0, then update
        to r_final at episode end before sampling.
        """
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        # Trump transition stored immediately with reward=0
        buf.add(torch.zeros(36), 2, 0.0, torch.zeros(36), False, Phase.TRUMP_0A)
        trump_pos = buf._tree._write - 1  # position just written

        # Episode ends, r_final = +0.5
        buf.update_reward(trump_pos, reward=0.5)

        # Now sample and verify the reward was updated
        found = False
        for _ in range(200):
            transitions, indices, _ = buf.sample(1)
            if indices[0] == trump_pos:
                assert transitions[0].reward == 0.5
                found = True
                break
        assert found, "Trump transition was never sampled"

    def test_beta_anneals_toward_one(self):
        """Beta must start at beta_start and increase monotonically toward 1.0."""
        buf = PERBuffer(capacity=100, alpha=0.6, beta_start=0.4, beta_steps=10, eps=1e-6)
        add_to_per(buf, 10)

        betas = []
        for _ in range(15):   # more steps than beta_steps to verify it caps at 1.0
            betas.append(buf.beta)
            buf.sample(5)     # each call to sample() increments _n_sampled

        assert betas[0] == pytest.approx(0.4, abs=0.05)
        assert all(betas[i] <= betas[i + 1] for i in range(len(betas) - 1))
        assert betas[-1] == pytest.approx(1.0, abs=1e-5)

    def test_transition_fields_preserved(self):
        """Sampled transitions must preserve all stored field values."""
        buf = PERBuffer(capacity=10, alpha=0.6, beta_start=0.4, beta_steps=100_000, eps=1e-6)
        obs      = torch.tensor([1.0, 2.0, 3.0])
        next_obs = torch.tensor([4.0, 5.0, 6.0])
        buf.add(obs, action=7, reward=0.42, next_obs=next_obs, done=True, phase=Phase.CARD)

        for _ in range(50):
            transitions, indices, _ = buf.sample(1)
            if indices[0] == 0:
                t = transitions[0]
                assert torch.equal(t.obs, obs)
                assert t.action == 7
                assert t.reward == pytest.approx(0.42)
                assert torch.equal(t.next_obs, next_obs)
                assert t.done is True
                assert t.phase == Phase.CARD
                return
        pytest.fail("Stored transition was never sampled")


# ---------------------------------------------------------------------------
# UniformBuffer
# ---------------------------------------------------------------------------

class TestUniformBuffer:
    def test_empty_length(self):
        buf = UniformBuffer(capacity=100)
        assert len(buf) == 0

    def test_length_increases_with_adds(self):
        buf = UniformBuffer(capacity=100)
        add_to_uniform(buf, 10)
        assert len(buf) == 10

    def test_length_capped_at_capacity(self):
        buf = UniformBuffer(capacity=10)
        add_to_uniform(buf, 50)
        assert len(buf) == 10

    def test_circular_overwrite_keeps_oldest_gone(self):
        """After overwriting, the oldest transition should no longer be in the buffer."""
        buf = UniformBuffer(capacity=3)
        # Add 3 transitions with distinct rewards
        for r in [1.0, 2.0, 3.0]:
            buf.add(torch.zeros(4), 0, r, torch.zeros(4), False, Phase.CARD)
        # Add a 4th — should overwrite the first (reward=1.0)
        buf.add(torch.zeros(4), 0, 4.0, torch.zeros(4), False, Phase.CARD)
        rewards = {t.reward for t in buf._buffer}
        assert 1.0 not in rewards
        assert {2.0, 3.0, 4.0} == rewards

    def test_cannot_sample_more_than_stored(self):
        buf = UniformBuffer(capacity=100)
        add_to_uniform(buf, 5)
        with pytest.raises(AssertionError):
            buf.sample(10)

    def test_sample_returns_correct_batch_size(self):
        buf = UniformBuffer(capacity=100)
        add_to_uniform(buf, 50)
        transitions, indices, weights = buf.sample(16)
        assert len(transitions) == 16
        assert len(indices) == 16
        assert weights.shape == (16,)

    def test_is_weights_all_ones(self):
        """Uniform buffer must return IS weights of all 1.0 (no bias correction needed)."""
        buf = UniformBuffer(capacity=100)
        add_to_uniform(buf, 50)
        _, _, weights = buf.sample(32)
        assert torch.all(weights == 1.0)

    def test_all_transitions_sampled_uniformly(self):
        """
        Each of N transitions should be sampled roughly 1/N of the time.
        Checks that no transition is starved or over-sampled.
        """
        buf = UniformBuffer(capacity=10)
        add_to_uniform(buf, 10)

        counts = [0] * 10
        N = 10_000
        for _ in range(N):
            _, indices, _ = buf.sample(1)
            counts[indices[0]] += 1

        expected = N / 10
        for c in counts:
            # Each should be within 30% of expected (very loose — just checks no starvation)
            assert abs(c - expected) / expected < 0.30, (
                f"Non-uniform sampling detected: counts={counts}"
            )

    def test_update_priority_is_noop(self):
        """update_priority must not raise and must not change sampling behaviour."""
        buf = UniformBuffer(capacity=10)
        add_to_uniform(buf, 10)
        # Should not raise
        buf.update_priority(0, td_error=999.0)
        buf.update_priority(5, td_error=0.0)
        # Sampling should still work normally
        transitions, _, weights = buf.sample(5)
        assert len(transitions) == 5
        assert torch.all(weights == 1.0)

    def test_update_reward_overwrites_stored_reward(self):
        buf = UniformBuffer(capacity=10)
        buf.add(torch.zeros(4), 0, 0.0, torch.zeros(4), False, Phase.TRUMP_0A)
        buf.update_reward(0, reward=0.5)
        assert buf._buffer[0].reward == 0.5

    def test_transition_fields_preserved(self):
        buf = UniformBuffer(capacity=10)
        obs      = torch.tensor([1.0, 2.0])
        next_obs = torch.tensor([3.0, 4.0])
        buf.add(obs, action=3, reward=0.7, next_obs=next_obs, done=True, phase=Phase.TRUMP_0B)
        t = buf._buffer[0]
        assert torch.equal(t.obs, obs)
        assert t.action == 3
        assert t.reward == pytest.approx(0.7)
        assert torch.equal(t.next_obs, next_obs)
        assert t.done is True
        assert t.phase == Phase.TRUMP_0B


# ---------------------------------------------------------------------------
# DQNBuffers — PER variant
# ---------------------------------------------------------------------------

class TestDQNBuffers:
    def test_default_no_config_produces_per_buffers(self):
        """DQNBuffers.default() with PERBufferConfig must produce PERBuffers."""
        buffers = DQNBuffers.default(PERBufferConfig())
        assert isinstance(buffers.trump_0a, PERBuffer)
        assert isinstance(buffers.trump_0b, PERBuffer)
        assert isinstance(buffers.card,     PERBuffer)

    def test_default_per_config_produces_per_buffers(self):
        buffers = DQNBuffers.default(PERBufferConfig())
        assert isinstance(buffers.trump_0a, PERBuffer)
        assert isinstance(buffers.card,     PERBuffer)

    def test_per_capacities(self):
        cfg     = PERBufferConfig(capacity_trump_0a=20_000, capacity_trump_0b=10_000, capacity_card=200_000)
        buffers = DQNBuffers.default(cfg)
        assert buffers.trump_0a.capacity == 20_000
        assert buffers.trump_0b.capacity == 10_000
        assert buffers.card.capacity     == 200_000

    def test_per_hyperparams_forwarded(self):
        """alpha, beta_start, eps from the config must be set on each buffer."""
        cfg     = PERBufferConfig(alpha=0.7, beta_start=0.5, eps=1e-4)
        buffers = DQNBuffers.default(cfg)
        for buf in (buffers.trump_0a, buffers.trump_0b, buffers.card):
            assert buf.alpha      == pytest.approx(0.7)
            assert buf.beta_start == pytest.approx(0.5)
            assert buf.eps        == pytest.approx(1e-4)

    def test_buffer_for_routing(self):
        buffers = DQNBuffers.default(PERBufferConfig())
        assert buffers.buffer_for(Phase.TRUMP_0A) is buffers.trump_0a
        assert buffers.buffer_for(Phase.TRUMP_0B) is buffers.trump_0b
        assert buffers.buffer_for(Phase.CARD)  is buffers.card

    def test_buffer_for_unknown_phase_raises(self):
        buffers = DQNBuffers.default(PERBufferConfig())
        with pytest.raises(ValueError):
            buffers.buffer_for("unknown")

    def test_buffers_are_independent(self):
        """Adding to one buffer must not affect the others."""
        buffers = DQNBuffers.default(PERBufferConfig())
        add_to_per(buffers.card, 10)
        assert len(buffers.card)     == 10
        assert len(buffers.trump_0a) == 0
        assert len(buffers.trump_0b) == 0


# ---------------------------------------------------------------------------
# DQNBuffers — Uniform variant
# ---------------------------------------------------------------------------

class TestDQNBuffersUniform:
    def test_uniform_config_produces_uniform_buffers(self):
        buffers = DQNBuffers.default(UniformBufferConfig())
        assert isinstance(buffers.trump_0a, UniformBuffer)
        assert isinstance(buffers.trump_0b, UniformBuffer)
        assert isinstance(buffers.card,     UniformBuffer)

    def test_uniform_capacities(self):
        cfg     = UniformBufferConfig(capacity_trump_0a=5_000, capacity_trump_0b=2_500, capacity_card=50_000)
        buffers = DQNBuffers.default(cfg)
        assert buffers.trump_0a.capacity == 5_000
        assert buffers.trump_0b.capacity == 2_500
        assert buffers.card.capacity     == 50_000

    def test_buffer_for_routing(self):
        buffers = DQNBuffers.default(UniformBufferConfig())
        assert buffers.buffer_for(Phase.TRUMP_0A) is buffers.trump_0a
        assert buffers.buffer_for(Phase.TRUMP_0B) is buffers.trump_0b
        assert buffers.buffer_for(Phase.CARD)  is buffers.card

    def test_uniform_weights_are_ones(self):
        """Sampling from a uniform DQNBuffers must return all-ones IS weights."""
        buffers = DQNBuffers.default(UniformBufferConfig())
        add_to_uniform(buffers.card, 20)
        _, _, weights = buffers.card.sample(10)
        assert torch.all(weights == 1.0)

    def test_buffers_are_independent(self):
        buffers = DQNBuffers.default(UniformBufferConfig())
        add_to_uniform(buffers.card, 10)
        assert len(buffers.card)     == 10
        assert len(buffers.trump_0a) == 0
        assert len(buffers.trump_0b) == 0

