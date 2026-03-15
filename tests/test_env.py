"""
tests/test_env.py — Tests for JassEnv (the gym wrapper).

Coverage:
  - reset() initial state
  - Phase transitions: trump_0a → card and trump_0a → trump_0b → card
  - Schieben mechanics (partner leads, original chooser still first to play)
  - Observation shapes per phase
  - Action mask correctness throughout a game
  - Reward accounting (trick rewards + terminal bonus)
  - Real-game trump chooser (7 of diamonds rule)
  - Score integrity after a full episode
  - Throughput benchmark (games/sec)
"""

import time
import random
import torch

from jass.environment.env import JassEnv, SCHIEBEN
from jass.constant import Card, Color, Height, Phase


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def random_action(mask: torch.Tensor) -> int:
    """Pick a random valid action from a binary mask."""
    valid = mask.nonzero(as_tuple=True)[0].tolist()
    return random.choice(valid)


def play_random_game(env: JassEnv, force_schieben: bool = False):
    """
    Run a complete episode with random valid actions.

    Args:
        force_schieben : If True, the first action of trump_0a is forced to
                         SCHIEBEN so we can test that branch deliberately.

    Returns:
        List of (obs, reward, terminated, truncated, info) tuples, one per step.
    """
    obs, info = env.reset()
    transitions = []
    done = False

    first_step = True
    while not done:
        if first_step and force_schieben:
            action = SCHIEBEN
        else:
            action = random_action(info["action_mask"])
        first_step = False

        obs, reward, terminated, truncated, info = env.step(action)
        transitions.append((obs, reward, terminated, truncated, info))
        done = terminated

    return transitions


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


class TestReset:
    def test_phase_is_trump_0a(self):
        env = JassEnv()
        _, info = env.reset()
        assert info["phase"] == Phase.TRUMP_0A

    def test_obs_shape_is_37(self):
        """trump_0a observation must be 37-dim (hand + schieben_flag=0)."""
        env = JassEnv()
        obs, _ = env.reset()
        assert obs.shape == (37,)
        assert obs[-1].item() == 0.0  # schieben_flag is 0 in phase 0a

    def test_action_mask_has_five_ones(self):
        """All 5 trump actions (4 suits + Schieben) are always valid in phase 0a."""
        env = JassEnv()
        _, info = env.reset()
        assert info["action_mask"].shape == (5,)
        assert info["action_mask"].sum().item() == 5

    def test_current_player_in_info(self):
        env = JassEnv()
        _, info = env.reset()
        assert 0 <= info["current_player"] <= 3

    def test_reset_reinitialises_state(self):
        """A second reset must produce a fresh state independent of the first game."""
        env = JassEnv()
        env.reset()
        play_random_game(env)  # complete a game
        obs2, info2 = env.reset()
        assert info2["phase"] == Phase.TRUMP_0A
        assert obs2.shape == (37,)


# ---------------------------------------------------------------------------
# Phase transitions
# ---------------------------------------------------------------------------


class TestPhaseTransitions:
    def test_trump_0a_direct_commit_transitions_to_card(self):
        """Choosing a suit in trump_0a must jump directly to card phase."""
        env = JassEnv()
        env.reset()
        obs, reward, terminated, truncated, info = env.step(Color.HEART)  # action 1
        assert info["phase"] == Phase.CARD
        assert obs.shape == (1681,)
        assert reward == 0.0
        assert not terminated

    def test_trump_0a_schieben_transitions_to_trump_0b(self):
        """SCHIEBEN must move to trump_0b, not card."""
        env = JassEnv()
        env.reset()
        obs, reward, terminated, truncated, info = env.step(SCHIEBEN)
        assert info["phase"] == Phase.TRUMP_0B
        assert obs.shape == (37,)
        assert reward == 0.0
        assert not terminated

    def test_trump_0b_mask_has_four_valid_actions(self):
        """Partner cannot Schieben again — mask is 5-dim but only 4 suits are valid."""
        env = JassEnv()
        env.reset()
        _, _, _, _, info = env.step(SCHIEBEN)
        assert info["action_mask"].shape == (5,)
        assert info["action_mask"].sum().item() == 4  # SCHIEBEN (index 4) is masked out
        assert info["action_mask"][4].item() == 0.0  # SCHIEBEN explicitly blocked

    def test_trump_0b_commit_transitions_to_card(self):
        """Choosing a suit in trump_0b must move to card phase."""
        env = JassEnv()
        env.reset()
        env.step(SCHIEBEN)
        obs, _, _, _, info = env.step(Color.SPADE)
        assert info["phase"] == Phase.CARD
        assert obs.shape == (1681,)

    def test_card_mask_has_36_dims(self):
        env = JassEnv()
        env.reset()
        _, _, _, _, info = env.step(Color.SPADE)
        _, _, _, _, info = env.step(random_action(info["action_mask"]))
        # After first card, still card phase
        assert info["action_mask"].shape == (36,)


# ---------------------------------------------------------------------------
# Schieben mechanics
# ---------------------------------------------------------------------------


class TestSchieben:
    def test_original_chooser_leads_first_trick_after_schieben(self):
        """
        After Schieben, the original trump chooser (not the partner) must play first.
        This is the rule that makes Schieben a strategic risk.
        """
        env = JassEnv()
        env.reset()
        original_chooser = env.trump_chooser

        env.step(SCHIEBEN)  # original chooser passes
        _, _, _, _, info = env.step(Color.HEART)  # partner commits trump
        assert info["current_player"] == original_chooser

    def test_partner_is_correct_seat(self):
        """Partner after Schieben must be (trump_chooser + 2) % 4."""
        env = JassEnv()
        env.reset()
        chooser = env.trump_chooser
        _, _, _, _, info = env.step(SCHIEBEN)
        assert info["current_player"] == (chooser + 2) % 4

    def test_schieben_flag_in_trump_0b_obs(self):
        """The last element of the trump_0b observation must be 1.0 (schieben flag)."""
        env = JassEnv()
        env.reset()
        obs, _, _, _, _ = env.step(SCHIEBEN)
        assert obs.shape == (37,)
        assert obs[-1].item() == 1.0

    def test_engine_schieben_flag_set(self):
        """engine.schieben must be True after the Schieben path."""
        env = JassEnv()
        env.reset()
        env.step(SCHIEBEN)
        env.step(Color.DIAMOND)
        assert env.engine.schieben is True

    def test_engine_schieben_flag_false_without_schieben(self):
        """engine.schieben must be False when trump was chosen directly."""
        env = JassEnv()
        env.reset()
        env.step(Color.CLUB)
        assert env.engine.schieben is False


# ---------------------------------------------------------------------------
# Action mask correctness
# ---------------------------------------------------------------------------


class TestActionMask:
    def test_only_valid_cards_in_mask(self):
        """
        Throughout a full game, no card that is already played must appear in
        the valid mask, and the engine's get_valid_moves must agree with the mask.
        """
        env = JassEnv()
        env.reset()
        env.step(Color.SPADE)  # set trump, enter card phase

        played = set()
        for _ in range(36):
            player = env.current_player
            mask = env.engine.get_valid_move_mask(player)
            valid = env.engine.get_valid_moves(player)

            # Mask must agree with get_valid_moves
            for card in valid:
                idx = env.engine.card_to_idx(card)
                assert mask[idx].item() == 1.0, f"Valid card {card} missing from mask"

            # No already-played card should be in the mask
            for idx in played:
                assert mask[idx].item() == 0.0, f"Played card index {idx} still in mask"

            action = random_action(mask)
            played.add(action)
            _, _, terminated, _, _ = env.step(action)
            if terminated:
                break

    def test_mask_has_at_least_one_valid_action(self):
        """At every non-terminal step the mask must contain at least one valid action."""
        env = JassEnv()
        for _ in range(20):
            obs, info = env.reset()
            assert info["action_mask"].sum().item() >= 1
            done = False
            while not done:
                action = random_action(info["action_mask"])
                obs, reward, done, _, info = env.step(action)
                if not done:
                    assert info["action_mask"].sum().item() >= 1


# ---------------------------------------------------------------------------
# Reward accounting
# ---------------------------------------------------------------------------


class TestRewards:
    def test_trump_steps_give_zero_reward(self):
        """Both trump_0a and trump_0b steps must return reward=0."""
        env = JassEnv()
        env.reset()
        _, r1, _, _, _ = env.step(SCHIEBEN)
        _, r2, _, _, _ = env.step(Color.HEART)
        assert r1 == 0.0
        assert r2 == 0.0

    def test_terminal_reward_is_plus_or_minus_half(self):
        """The terminal step must add exactly +0.5 or -0.5 to the trick reward."""
        env = JassEnv()
        for _ in range(20):
            transitions = play_random_game(env)
            last_reward = transitions[-1][1]
            last_trick_r = last_reward - (0.5 if last_reward > 0 else -0.5)
            # last_trick_r must be in [-1, 1] (normalised by 157)
            assert -1.0 <= last_trick_r <= 1.0

    def test_trick_rewards_consistent_with_final_scores(self):
        """
        The sum of per-trick rewards must equal
        (team_scores[0] - team_scores[1]) / 157.
        This verifies the trick-level reward is consistent with the engine scoring.
        """
        env = JassEnv()
        for _ in range(20):
            env.reset()
            env.step(Color.SPADE)  # direct trump commit

            trick_reward_sum = 0.0
            done = False
            while not done:
                mask = env.engine.get_valid_move_mask(env.current_player)
                action = random_action(mask)
                _, reward, done, _, _ = env.step(action)
                if not done:
                    trick_reward_sum += reward
                else:
                    # Last step has terminal bonus; strip it
                    terminal_bonus = (
                        0.5
                        if env.engine.team_scores[0] > env.engine.team_scores[1]
                        else -0.5
                    )
                    trick_reward_sum += reward - terminal_bonus

            expected = (env.engine.team_scores[0] - env.engine.team_scores[1]) / 157.0
            assert abs(trick_reward_sum - expected) < 1e-4, (
                f"Trick reward sum {trick_reward_sum:.4f} != expected {expected:.4f}"
            )

    def test_truncated_always_false(self):
        """truncated must never be True (no step-count limit in this env)."""
        env = JassEnv()
        for transition in play_random_game(env):
            assert transition[3] is False


# ---------------------------------------------------------------------------
# Full episode integrity
# ---------------------------------------------------------------------------


class TestFullEpisode:
    def test_terminates_after_36_card_steps(self):
        """A full game must terminate in exactly 36 card-play steps."""
        env = JassEnv()
        for _ in range(20):
            env.reset()
            env.step(Color.SPADE)  # trump_0a → card in 1 step

            card_steps = 0
            done = False
            while not done:
                mask = env.engine.get_valid_move_mask(env.current_player)
                action = random_action(mask)
                _, _, done, _, _ = env.step(action)
                card_steps += 1

            assert card_steps == 36

    def test_score_sums_to_157_or_257(self):
        """After any full episode, total points must be 157 (normal) or 257 (match)."""
        env = JassEnv()
        for _ in range(50):
            play_random_game(env)
            total = sum(env.engine.team_scores)
            assert total in (157, 257), f"Unexpected total: {total}"

    def test_all_hands_empty_at_end(self):
        env = JassEnv()
        for _ in range(20):
            play_random_game(env)
            for hand in env.engine.hands:
                assert len(hand) == 0

    def test_schieben_game_also_terminates_correctly(self):
        """Episodes that go through the Schieben branch must complete normally."""
        env = JassEnv()
        for _ in range(20):
            play_random_game(env, force_schieben=True)
            assert len(env.engine.history) == 9
            assert sum(env.engine.team_scores) in (157, 257)


# ---------------------------------------------------------------------------
# Real-game trump chooser
# ---------------------------------------------------------------------------


class TestRealGameRule:
    def test_seven_of_diamonds_holder_is_chooser(self):
        """With real_game=True, the holder of the 7 of diamonds must be trump chooser."""
        seven = Card(Height.SEVEN, Color.DIAMOND)
        env = JassEnv()
        for _ in range(30):
            env.reset(real_game=True)
            holder = next(p for p in range(4) if seven in env.engine.hands[p])
            assert env.trump_chooser == holder

    def test_real_game_obs_shape_same_as_training(self):
        """real_game=True must return the same obs shape as the training mode."""
        env = JassEnv()
        obs_train, _ = env.reset(real_game=False)
        obs_real, _ = env.reset(real_game=True)
        assert obs_train.shape == obs_real.shape


# ---------------------------------------------------------------------------
# Throughput benchmark
# ---------------------------------------------------------------------------


class TestThroughput:
    def test_games_per_second(self):
        """
        Benchmark: play N random games and report games/sec.
        No hard threshold — this test always passes and just prints the result
        so you have a baseline before optimising.
        """
        env = JassEnv()
        N = 500
        start = time.perf_counter()
        for _ in range(N):
            play_random_game(env)
        elapsed = time.perf_counter() - start
        gps = N / elapsed
        print(f"\n  Throughput: {gps:.0f} games/sec ({N} games in {elapsed:.2f}s)")
        assert gps > 0  # trivially true; result is informational
