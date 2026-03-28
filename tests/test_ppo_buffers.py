"""
tests/test_ppo_buffers.py — Tests for CardRolloutBuffer and TrumpRolloutBuffer.

Coverage:
  CardRolloutBuffer
    - __len__ and clear
    - update_reward patches reward in place
    - set_done patches done in place
    - compute_gae: single-step correctness
    - compute_gae: lambda=0 reduces to TD(0)
    - compute_gae: lambda=1 reduces to Monte-Carlo
    - compute_gae: done flag zeros bootstrap across episode boundary
    - compute_gae: last_value bootstrap is used when rollout ends mid-episode
    - returns == advantages + values
    - merge_from concatenates all fields and stacks advantages / returns
    - mini_batches: covers all transitions, no overlap
    - mini_batches: advantages are normalised (zero mean, unit std)
    - mini_batches: last batch may be smaller than mini_batch_size

  TrumpRolloutBuffer
    - __len__ and clear
    - update_reward patches reward in place
    - compute_advantages: adv = reward - value
    - compute_advantages: returns == rewards tensor
    - merge_from concatenates all fields and stacks advantages / returns
    - merge_from: skips empty buffers gracefully
    - mini_batches: covers all transitions, no overlap
    - mini_batches: advantages are normalised
    - mini_batches: yields nothing for empty buffer
"""

import pytest
import torch

from jass.buffers.ppo_card import CardRolloutBuffer
from jass.buffers.ppo_trump import TrumpRolloutBuffer
from jass.constant import Phase

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CARD_OBS_DIM = 1681
CARD_COBS_DIM = 1789
TRUMP_OBS_DIM = 37
TRUMP_COBS_DIM = 149
CARD_MASK_DIM = 36
TRUMP_MASK_DIM = 5


def _card_entry(
    obs_val: float = 0.0, reward: float = 0.0, value: float = 0.0, done: bool = False
):
    """Return a single card-buffer entry as keyword args."""
    return dict(
        obs=torch.full((CARD_OBS_DIM,), obs_val),
        critic_obs=torch.zeros(CARD_COBS_DIM),
        action=0,
        log_prob=0.0,
        reward=reward,
        done=done,
        value=value,
        mask=torch.ones(CARD_MASK_DIM),
        phase=Phase.CARD,
    )


def _trump_entry(
    obs_val: float = 0.0,
    reward: float = 0.0,
    value: float = 0.0,
    phase: Phase = Phase.TRUMP_0A,
):
    """Return a single trump-buffer entry as keyword args."""
    return dict(
        obs=torch.full((TRUMP_OBS_DIM,), obs_val),
        critic_obs=torch.zeros(TRUMP_COBS_DIM),
        action=0,
        log_prob=0.0,
        value=value,
        reward=reward,
        mask=torch.ones(TRUMP_MASK_DIM),
        phase=phase,
    )


def _fill_card(buf: CardRolloutBuffer, entries: list[dict]):
    for e in entries:
        buf.obs.append(e["obs"])
        buf.critic_obs.append(e["critic_obs"])
        buf.actions.append(e["action"])
        buf.log_probs.append(e["log_prob"])
        buf.rewards.append(e["reward"])
        buf.dones.append(e["done"])
        buf.values.append(e["value"])
        buf.masks.append(e["mask"])
        buf.phases.append(e["phase"])


def _fill_trump(buf: TrumpRolloutBuffer, entries: list[dict]):
    for e in entries:
        buf.obs.append(e["obs"])
        buf.critic_obs.append(e["critic_obs"])
        buf.actions.append(e["action"])
        buf.log_probs.append(e["log_prob"])
        buf.values.append(e["value"])
        buf.rewards.append(e["reward"])
        buf.masks.append(e["mask"])
        buf.phases.append(e["phase"])


# ===========================================================================
# CardRolloutBuffer
# ===========================================================================


class TestCardRolloutBufferBasics:
    def test_len_empty(self):
        assert len(CardRolloutBuffer()) == 0

    def test_len_after_fill(self):
        buf = CardRolloutBuffer()
        _fill_card(buf, [_card_entry()] * 5)
        assert len(buf) == 5

    def test_clear_resets_all_lists(self):
        buf = CardRolloutBuffer()
        _fill_card(buf, [_card_entry()] * 3)
        buf.compute_gae(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        buf.clear()
        assert len(buf) == 0
        assert buf.advantages is None
        assert buf.returns is None

    def test_update_reward_patches_in_place(self):
        buf = CardRolloutBuffer()
        _fill_card(buf, [_card_entry(reward=0.0)] * 3)
        buf.update_reward(1, 0.5)
        assert buf.rewards[1] == pytest.approx(0.5)
        assert buf.rewards[0] == pytest.approx(0.0)

    def test_set_done_patches_in_place(self):
        buf = CardRolloutBuffer()
        _fill_card(buf, [_card_entry(done=False)] * 3)
        buf.set_done(2)
        assert buf.dones[2] is True
        assert buf.dones[0] is False


class TestCardRolloutBufferGAE:
    def test_single_step_no_done(self):
        """Single transition: adv = r + gamma*V_next - V."""
        buf = CardRolloutBuffer()
        _fill_card(buf, [_card_entry(reward=1.0, value=0.5)])
        gamma, lam, last_val = 0.99, 0.95, 0.3
        buf.compute_gae(last_val, gamma, lam)
        expected_adv = 1.0 + gamma * last_val - 0.5
        assert buf.advantages[0].item() == pytest.approx(expected_adv, abs=1e-5)

    def test_returns_equals_advantages_plus_values(self):
        buf = CardRolloutBuffer()
        _fill_card(
            buf,
            [
                _card_entry(reward=r, value=v)
                for r, v in [(1.0, 0.5), (0.5, 0.3), (0.2, 0.1)]
            ],
        )
        buf.compute_gae(0.0, 0.99, 0.95)
        expected = buf.advantages + torch.tensor(buf.values)
        assert torch.allclose(buf.returns, expected, atol=1e-5)

    def test_lambda_zero_is_td0(self):
        """lambda=0: each advantage is just the one-step TD error."""
        buf = CardRolloutBuffer()
        rewards = [1.0, 0.5, 0.2]
        values = [0.4, 0.3, 0.1]
        _fill_card(
            buf, [_card_entry(reward=r, value=v) for r, v in zip(rewards, values)]
        )
        gamma, last_val = 0.99, 0.0
        buf.compute_gae(last_val, gamma, gae_lambda=0.0)
        # With lambda=0, adv[t] = r[t] + gamma * V[t+1] - V[t]
        expected = [
            rewards[0] + gamma * values[1] - values[0],
            rewards[1] + gamma * values[2] - values[1],
            rewards[2] + gamma * last_val - values[2],
        ]
        for t, exp in enumerate(expected):
            assert buf.advantages[t].item() == pytest.approx(exp, abs=1e-5)

    def test_lambda_one_is_monte_carlo(self):
        """lambda=1, done=False everywhere: adv[t] = discounted sum of future rewards - V[t]."""
        buf = CardRolloutBuffer()
        rewards = [1.0, 0.5, 0.2]
        values = [0.0, 0.0, 0.0]  # zero values so adv == return
        _fill_card(
            buf, [_card_entry(reward=r, value=v) for r, v in zip(rewards, values)]
        )
        gamma, last_val = 1.0, 0.0  # gamma=1 for easy arithmetic
        buf.compute_gae(last_val, gamma, gae_lambda=1.0)
        # return[t] = sum of rewards from t onward (gamma=1)
        expected_returns = [
            rewards[0] + rewards[1] + rewards[2],
            rewards[1] + rewards[2],
            rewards[2],
        ]
        for t, exp in enumerate(expected_returns):
            assert buf.advantages[t].item() == pytest.approx(exp, abs=1e-5)

    def test_done_zeroes_bootstrap(self):
        """done=True at t=1: advantage at t=0 should not see rewards from t=1 onward."""
        buf = CardRolloutBuffer()
        # Episode 1: step 0 (done), Episode 2: step 1
        _fill_card(
            buf,
            [
                _card_entry(reward=1.0, value=0.5, done=True),  # end of episode 1
                _card_entry(reward=0.9, value=0.3, done=False),  # episode 2
            ],
        )
        gamma, lam = 0.99, 1.0
        buf.compute_gae(last_value=0.2, gamma=gamma, gae_lambda=lam)
        # t=0 is done → no bootstrap from t=1 values
        adv_0 = 1.0 + gamma * 0.0 - 0.5  # next_val zeroed by not_done=0
        assert buf.advantages[0].item() == pytest.approx(adv_0, abs=1e-5)

    def test_done_does_not_affect_next_episode(self):
        """Advantage of the step *after* done is computed from its own next_val only."""
        buf = CardRolloutBuffer()
        _fill_card(
            buf,
            [
                _card_entry(reward=1.0, value=0.5, done=True),
                _card_entry(reward=0.9, value=0.3, done=False),
            ],
        )
        gamma, lam, last_val = 0.99, 0.95, 0.2
        buf.compute_gae(last_val, gamma, lam)
        # t=1: gae starts fresh (previous gae was killed by done at t=0)
        delta_1 = 0.9 + gamma * last_val - 0.3
        assert buf.advantages[1].item() == pytest.approx(delta_1, abs=1e-5)

    def test_last_value_bootstrap_used(self):
        """Non-zero last_value increases the final transition's advantage."""
        buf_no_boot = CardRolloutBuffer()
        buf_with_boot = CardRolloutBuffer()
        entry = _card_entry(reward=0.5, value=0.2)
        _fill_card(buf_no_boot, [entry])
        _fill_card(buf_with_boot, [entry])

        buf_no_boot.compute_gae(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        buf_with_boot.compute_gae(last_value=1.0, gamma=0.99, gae_lambda=0.95)

        assert buf_with_boot.advantages[0].item() > buf_no_boot.advantages[0].item()


class TestCardRolloutBufferMerge:
    def _make_computed_buf(self, n: int, reward: float = 0.5) -> CardRolloutBuffer:
        buf = CardRolloutBuffer()
        _fill_card(buf, [_card_entry(reward=reward, value=0.1)] * n)
        buf.compute_gae(0.0, 0.99, 0.95)
        return buf

    def test_merge_concatenates_fields(self):
        a = self._make_computed_buf(3)
        b = self._make_computed_buf(2)
        merged = CardRolloutBuffer()
        merged.merge_from([a, b])
        assert len(merged) == 5
        assert len(merged.obs) == 5
        assert len(merged.actions) == 5

    def test_merge_stacks_advantages(self):
        a = self._make_computed_buf(3)
        b = self._make_computed_buf(2)
        merged = CardRolloutBuffer()
        merged.merge_from([a, b])
        assert merged.advantages.shape == (5,)
        assert merged.returns.shape == (5,)

    def test_merge_preserves_advantage_values(self):
        a = self._make_computed_buf(2, reward=1.0)
        b = self._make_computed_buf(2, reward=0.0)
        merged = CardRolloutBuffer()
        merged.merge_from([a, b])
        assert torch.allclose(merged.advantages[:2], a.advantages)
        assert torch.allclose(merged.advantages[2:], b.advantages)


class TestCardRolloutBufferMiniBatches:
    def _make_buf(self, n: int) -> CardRolloutBuffer:
        buf = CardRolloutBuffer()
        # Use unique log_probs (float(i)) as per-transition identifiers.
        for i in range(n):
            e = _card_entry(reward=float(i), value=0.1)
            buf.obs.append(e["obs"])
            buf.critic_obs.append(e["critic_obs"])
            buf.actions.append(e["action"])
            buf.log_probs.append(float(i))  # unique sentinel
            buf.rewards.append(e["reward"])
            buf.dones.append(e["done"])
            buf.values.append(e["value"])
            buf.masks.append(e["mask"])
            buf.phases.append(e["phase"])
        buf.compute_gae(0.0, 0.99, 0.95)
        return buf

    def test_covers_all_transitions(self):
        buf = self._make_buf(10)
        seen = set()
        for batch in buf.mini_batches(4):
            seen.update(batch["log_probs"].tolist())
        assert len(seen) == 10

    def test_no_overlap_within_epoch(self):
        buf = self._make_buf(12)
        seen = []
        for batch in buf.mini_batches(4):
            seen.extend(batch["log_probs"].tolist())
        assert len(seen) == len(set(seen))

    def test_last_batch_may_be_smaller(self):
        buf = self._make_buf(10)
        batches = list(buf.mini_batches(4))
        sizes = [len(b["actions"]) for b in batches]
        assert sizes[-1] < 4 or sum(sizes) == 10

    def test_advantages_normalised(self):
        buf = self._make_buf(20)
        all_adv = torch.cat([b["advantages"] for b in buf.mini_batches(20)])
        assert all_adv.mean().abs().item() < 1e-5
        assert abs(all_adv.std().item() - 1.0) < 1e-4

    def test_batch_keys(self):
        buf = self._make_buf(5)
        batch = next(iter(buf.mini_batches(5)))
        for key in (
            "obs",
            "critic_obs",
            "masks",
            "phases",
            "actions",
            "log_probs",
            "advantages",
            "returns",
        ):
            assert key in batch


# ===========================================================================
# TrumpRolloutBuffer
# ===========================================================================


class TestTrumpRolloutBufferBasics:
    def test_len_empty(self):
        assert len(TrumpRolloutBuffer()) == 0

    def test_len_after_fill(self):
        buf = TrumpRolloutBuffer()
        _fill_trump(buf, [_trump_entry()] * 3)
        assert len(buf) == 3

    def test_clear_resets_all_lists(self):
        buf = TrumpRolloutBuffer()
        _fill_trump(buf, [_trump_entry()] * 2)
        buf.compute_advantages()
        buf.clear()
        assert len(buf) == 0
        assert buf.advantages is None
        assert buf.returns is None

    def test_update_reward_patches_in_place(self):
        buf = TrumpRolloutBuffer()
        _fill_trump(buf, [_trump_entry(reward=0.0)] * 3)
        buf.update_reward(0, 0.8)
        assert buf.rewards[0] == pytest.approx(0.8)
        assert buf.rewards[1] == pytest.approx(0.0)


class TestTrumpRolloutBufferAdvantages:
    def test_advantage_equals_reward_minus_value(self):
        buf = TrumpRolloutBuffer()
        _fill_trump(
            buf,
            [
                _trump_entry(reward=0.6, value=0.4),
                _trump_entry(reward=-0.2, value=0.1),
            ],
        )
        buf.compute_advantages()
        assert buf.advantages[0].item() == pytest.approx(0.6 - 0.4, abs=1e-6)
        assert buf.advantages[1].item() == pytest.approx(-0.2 - 0.1, abs=1e-6)

    def test_returns_equals_rewards(self):
        buf = TrumpRolloutBuffer()
        rewards = [0.5, -0.3, 0.1]
        _fill_trump(buf, [_trump_entry(reward=r, value=0.0) for r in rewards])
        buf.compute_advantages()
        expected = torch.tensor(rewards)
        assert torch.allclose(buf.returns, expected, atol=1e-6)

    def test_zero_value_advantage_equals_reward(self):
        buf = TrumpRolloutBuffer()
        _fill_trump(buf, [_trump_entry(reward=1.0, value=0.0)])
        buf.compute_advantages()
        assert buf.advantages[0].item() == pytest.approx(1.0, abs=1e-6)

    def test_phases_preserved(self):
        buf = TrumpRolloutBuffer()
        _fill_trump(
            buf,
            [
                _trump_entry(phase=Phase.TRUMP_0A),
                _trump_entry(phase=Phase.TRUMP_0B),
            ],
        )
        assert buf.phases[0] == Phase.TRUMP_0A
        assert buf.phases[1] == Phase.TRUMP_0B


class TestTrumpRolloutBufferMerge:
    def _make_computed_buf(self, n: int, reward: float = 0.5) -> TrumpRolloutBuffer:
        buf = TrumpRolloutBuffer()
        _fill_trump(buf, [_trump_entry(reward=reward, value=0.1)] * n)
        buf.compute_advantages()
        return buf

    def test_merge_concatenates_fields(self):
        a = self._make_computed_buf(2)
        b = self._make_computed_buf(3)
        merged = TrumpRolloutBuffer()
        merged.merge_from([a, b])
        assert len(merged) == 5

    def test_merge_stacks_advantages(self):
        a = self._make_computed_buf(2)
        b = self._make_computed_buf(3)
        merged = TrumpRolloutBuffer()
        merged.merge_from([a, b])
        assert merged.advantages.shape == (5,)
        assert merged.returns.shape == (5,)

    def test_merge_preserves_advantage_values(self):
        a = self._make_computed_buf(2, reward=1.0)
        b = self._make_computed_buf(2, reward=-1.0)
        merged = TrumpRolloutBuffer()
        merged.merge_from([a, b])
        assert torch.allclose(merged.advantages[:2], a.advantages)
        assert torch.allclose(merged.advantages[2:], b.advantages)

    def test_merge_skips_empty_buffers(self):
        a = self._make_computed_buf(3)
        empty = TrumpRolloutBuffer()  # no compute_advantages called
        merged = TrumpRolloutBuffer()
        merged.merge_from([a, empty])
        # Only non-empty buffer has advantages; merge should not crash
        assert len(merged) == 3


class TestTrumpRolloutBufferMiniBatches:
    def _make_buf(self, n: int) -> TrumpRolloutBuffer:
        buf = TrumpRolloutBuffer()
        # Use unique log_probs (float(i)) as per-transition identifiers.
        for i in range(n):
            e = _trump_entry(reward=float(i) / n, value=0.0)
            buf.obs.append(e["obs"])
            buf.critic_obs.append(e["critic_obs"])
            buf.actions.append(e["action"])
            buf.log_probs.append(float(i))  # unique sentinel
            buf.values.append(e["value"])
            buf.rewards.append(e["reward"])
            buf.masks.append(e["mask"])
            buf.phases.append(e["phase"])
        buf.compute_advantages()
        return buf

    def test_covers_all_transitions(self):
        buf = self._make_buf(8)
        seen = set()
        for batch in buf.mini_batches(4):
            seen.update(batch["log_probs"].tolist())
        assert len(seen) == 8

    def test_no_overlap_within_epoch(self):
        buf = self._make_buf(8)
        seen = []
        for batch in buf.mini_batches(4):
            seen.extend(batch["log_probs"].tolist())
        assert len(seen) == len(set(seen))

    def test_empty_buffer_yields_nothing(self):
        buf = TrumpRolloutBuffer()
        batches = list(buf.mini_batches(4))
        assert batches == []

    def test_advantages_normalised(self):
        buf = self._make_buf(20)
        all_adv = torch.cat([b["advantages"] for b in buf.mini_batches(20)])
        assert all_adv.mean().abs().item() < 1e-5
        assert abs(all_adv.std().item() - 1.0) < 1e-4

    def test_batch_keys(self):
        buf = self._make_buf(4)
        batch = next(iter(buf.mini_batches(4)))
        for key in (
            "obs",
            "critic_obs",
            "masks",
            "phases",
            "actions",
            "log_probs",
            "advantages",
            "returns",
        ):
            assert key in batch
