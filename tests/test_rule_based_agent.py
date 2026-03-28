"""
tests/test_rule_based_agent.py — Unit tests for RuleBasedAgent.

Strategy under test:
  Trump selection : picks suit with most power cards (Jack > Nine > Ace > King > Queen > Ten)
                   Never Schieben.
  Leading         : play Jack/Nine of trump to strip opponents; else highest-value non-trump.
  Following non-trump:
    - High-value lead (Ace/Ten) + trump available + partner didn't lead → trump with lowest trump.
    - Otherwise follow suit with highest card.
  Following trump : follow with highest trump.
  Can't follow    : lowest trump → discard lowest-value non-trump.
"""

import torch

from jass.evaluation.rule_based_agent import RuleBasedAgent
from jass.constant import Card, Color, Height
from jass.environment.env import JassEnv, SCHIEBEN


# ---------------------------------------------------------------------------
# Observation builders
# ---------------------------------------------------------------------------


def make_hand_obs(cards: list[Card]) -> torch.Tensor:
    obs = torch.zeros(36)
    for c in cards:
        obs[c.color * 9 + c.height] = 1.0
    return obs


def card_obs(
    hand_cards: list[Card],
    trick_cards: list[tuple[int, Card]],  # (rel_player, card) in play order
    trump: Color,
) -> torch.Tensor:
    """
    Build a minimal 1681-dim card observation.

    Layout:
        [0:36]      hand one-hot
        [36:196]    current trick (4 slots × 40)
                    each slot: rel_player one-hot (4) + card one-hot (36)
        [1640:1644] trump_vec (one-hot)
    """
    obs = torch.zeros(1681)

    for c in hand_cards:
        obs[c.color * 9 + c.height] = 1.0

    for slot, (rel_player, c) in enumerate(trick_cards):
        base = 36 + slot * 40
        obs[base + rel_player] = 1.0
        obs[base + 4 + c.color * 9 + c.height] = 1.0

    obs[1640 + trump.value] = 1.0
    return obs


def mask_from(cards: list[Card]) -> torch.Tensor:
    m = torch.zeros(36)
    for c in cards:
        m[c.color * 9 + c.height] = 1.0
    return m


def as_card(idx: int) -> Card:
    return Card(Height(idx % 9), Color(idx // 9))


# ---------------------------------------------------------------------------
# Trump selection
# ---------------------------------------------------------------------------


class TestTrumpSelection:
    def setup_method(self):
        self.agent = RuleBasedAgent()

    def _action(self, hand, n_actions=5):
        obs = torch.cat([make_hand_obs(hand), torch.tensor([0.0])])
        mask = torch.ones(n_actions)
        return self.agent.select_action(obs, mask)

    def test_picks_suit_with_jack(self):
        # Jack + 2 others in Spades = 3 cards → qualifies; Heart has no Jack/Nine
        hand = [
            Card(Height.JACK, Color.SPADE),
            Card(Height.ACE, Color.SPADE),
            Card(Height.SIX, Color.SPADE),
            Card(Height.ACE, Color.HEART),
        ]
        assert self._action(hand) == Color.SPADE

    def test_jack_plus_nine_beats_jack_alone(self):
        # Hearts: Jack + Nine + 2 others = 4 cards (qualifies via Nine rule too)
        # Spades: Jack + 2 others = 3 cards (qualifies via Jack rule)
        # Hearts scores higher (Jack=7 + Nine=5 > Jack=7 alone) → picks Hearts
        hand = [
            Card(Height.JACK, Color.HEART),
            Card(Height.NINE, Color.HEART),
            Card(Height.ACE, Color.HEART),
            Card(Height.SIX, Color.HEART),
            Card(Height.JACK, Color.SPADE),
            Card(Height.ACE, Color.SPADE),
            Card(Height.SIX, Color.SPADE),
        ]
        assert self._action(hand) == Color.HEART

    # --- Schieben: need Jack + ≥3 cards OR Nine + ≥4 cards in any suit ---

    def test_schiebs_when_jack_but_only_two_cards_in_suit(self):
        # Jack of Spades + 1 other Spade = 2 total → need 3, so Schieben
        hand = [
            Card(Height.JACK, Color.SPADE),
            Card(Height.SIX, Color.SPADE),
            Card(Height.ACE, Color.HEART),
            Card(Height.KING, Color.CLUB),
        ]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([0.0])])
        assert self.agent.select_action(obs, torch.ones(5)) == SCHIEBEN

    def test_does_not_schieb_when_jack_with_three_cards(self):
        # Jack + 2 others in same suit = 3 total → strong enough
        hand = [
            Card(Height.JACK, Color.SPADE),
            Card(Height.ACE, Color.SPADE),
            Card(Height.SIX, Color.SPADE),
            Card(Height.KING, Color.HEART),
        ]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([0.0])])
        assert self.agent.select_action(obs, torch.ones(5)) != SCHIEBEN

    def test_schiebs_when_nine_but_only_three_cards_in_suit(self):
        # Nine + 2 others = 3 total → need 4 with Nine, so Schieben
        hand = [
            Card(Height.NINE, Color.HEART),
            Card(Height.ACE, Color.HEART),
            Card(Height.SIX, Color.HEART),
            Card(Height.KING, Color.CLUB),
        ]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([0.0])])
        assert self.agent.select_action(obs, torch.ones(5)) == SCHIEBEN

    def test_does_not_schieb_when_nine_with_four_cards(self):
        # Nine + 3 others in same suit = 4 total → strong enough
        hand = [
            Card(Height.NINE, Color.HEART),
            Card(Height.ACE, Color.HEART),
            Card(Height.KING, Color.HEART),
            Card(Height.SIX, Color.HEART),
        ]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([0.0])])
        assert self.agent.select_action(obs, torch.ones(5)) != SCHIEBEN

    def test_schiebs_with_no_jack_or_nine(self):
        # No Jack or Nine anywhere → always Schieben
        hand = [
            Card(Height.ACE, Color.SPADE),
            Card(Height.KING, Color.HEART),
            Card(Height.QUEEN, Color.CLUB),
            Card(Height.TEN, Color.DIAMOND),
        ]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([0.0])])
        assert self.agent.select_action(obs, torch.ones(5)) == SCHIEBEN

    def test_cannot_schieb_in_phase_0b(self):
        # mask[4] = 0 in phase 0b → Schieben never returned even on a weak hand
        hand = [Card(Height.SIX, Color.SPADE), Card(Height.SEVEN, Color.HEART)]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([1.0])])
        mask = torch.ones(5)
        mask[4] = 0.0
        assert self.agent.select_action(obs, mask) != SCHIEBEN

    def test_trump_0b_picks_best_suit(self):
        hand = [Card(Height.JACK, Color.DIAMOND), Card(Height.NINE, Color.DIAMOND)]
        obs = torch.cat([make_hand_obs(hand), torch.tensor([1.0])])
        mask = torch.ones(5)
        mask[4] = 0  # SCHIEBEN not available in 0b
        assert self.agent.select_action(obs, mask) == Color.DIAMOND


# ---------------------------------------------------------------------------
# Card play — leading
# ---------------------------------------------------------------------------


class TestLeading:
    def setup_method(self):
        self.agent = RuleBasedAgent()

    def _lead(self, hand, trump):
        obs = card_obs(hand, [], trump)
        mask = mask_from(hand)
        return as_card(self.agent.select_action(obs, mask))

    def test_leads_trump_jack_to_strip_opponents(self):
        # Has trump Jack → should lead with it even though Ace of Hearts has high value
        hand = [Card(Height.JACK, Color.SPADE), Card(Height.ACE, Color.HEART)]
        trump = Color.SPADE
        assert self._lead(hand, trump) == Card(Height.JACK, Color.SPADE)

    def test_leads_trump_nine_when_no_jack(self):
        hand = [Card(Height.NINE, Color.SPADE), Card(Height.ACE, Color.HEART)]
        trump = Color.SPADE
        assert self._lead(hand, trump) == Card(Height.NINE, Color.SPADE)

    def test_leads_highest_non_trump_when_no_high_trump(self):
        # Ace of trump (not Jack/Nine) should NOT be led; play Ace of Hearts instead
        hand = [Card(Height.ACE, Color.SPADE), Card(Height.ACE, Color.HEART)]
        trump = Color.SPADE
        card = self._lead(hand, trump)
        assert card == Card(Height.ACE, Color.HEART)

    def test_leads_highest_value_non_trump(self):
        hand = [
            Card(Height.KING, Color.HEART),
            Card(Height.ACE, Color.HEART),
            Card(Height.SIX, Color.SPADE),
        ]
        trump = Color.SPADE
        assert self._lead(hand, trump) == Card(Height.ACE, Color.HEART)


# ---------------------------------------------------------------------------
# Card play — following a non-trump lead
# ---------------------------------------------------------------------------


class TestFollowNonTrump:
    def setup_method(self):
        self.agent = RuleBasedAgent()

    def _follow(self, hand, trick, trump, valid):
        obs = card_obs(hand, trick, trump)
        mask = mask_from(valid)
        return as_card(self.agent.select_action(obs, mask))

    # Trump a high-value lead (opponent led)
    def test_trumps_led_ace_from_opponent(self):
        # Opponent (rel_player=1) leads Ace of Hearts (11 pts) → we trump it
        hand = [Card(Height.JACK, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        trick = [(1, Card(Height.ACE, Color.HEART))]  # rel_player 1 = left opponent
        trump = Color.SPADE
        valid = [Card(Height.JACK, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        card = self._follow(hand, trick, trump, valid)
        # Should trump with LOWEST trump (save the Jack), i.e. Six of Spade
        assert card == Card(Height.SIX, Color.SPADE)

    def test_trumps_led_ten_from_opponent(self):
        # Ten of Hearts (10pts) led by right opponent → trump it
        hand = [Card(Height.NINE, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        trick = [(3, Card(Height.TEN, Color.HEART))]  # rel_player 3 = right opponent
        trump = Color.SPADE
        valid = [Card(Height.NINE, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        card = self._follow(hand, trick, trump, valid)
        assert card == Card(Height.SIX, Color.SPADE)

    # Do NOT trump when partner is currently winning the trick
    def test_does_not_trump_partner_ace(self):
        # Partner (rel_player=2) leads Ace of Hearts → partner is winning → follow suit
        hand = [Card(Height.KING, Color.HEART), Card(Height.SIX, Color.SPADE)]
        trick = [(2, Card(Height.ACE, Color.HEART))]  # rel_player 2 = partner
        trump = Color.SPADE
        valid = [Card(Height.KING, Color.HEART), Card(Height.SIX, Color.SPADE)]
        card = self._follow(hand, trick, trump, valid)
        assert card == Card(Height.KING, Color.HEART)

    def test_does_not_trump_when_partner_trumped_opponents_ace(self):
        # Opponent (rel_player=1) led Ace of Hearts; partner (rel_player=2) trumped it.
        # Partner is now winning the trick → discard cheapest card, do not trump.
        hand = [Card(Height.JACK, Color.SPADE), Card(Height.SIX, Color.CLUB)]
        trick = [
            (1, Card(Height.ACE, Color.HEART)),  # opponent leads high-value card
            (2, Card(Height.SIX, Color.SPADE)),  # partner trumps it → partner winning
        ]
        trump = Color.SPADE
        valid = [Card(Height.JACK, Color.SPADE), Card(Height.SIX, Color.CLUB)]
        card = self._follow(hand, trick, trump, valid)
        assert card == Card(Height.SIX, Color.CLUB)  # discard, don't trump on partner

    # Follow suit normally for low-value leads
    def test_follows_suit_highest_card_for_low_lead(self):
        # King of Hearts (4pts) led → follow suit with highest card
        hand = [
            Card(Height.QUEEN, Color.HEART),
            Card(Height.SIX, Color.HEART),
            Card(Height.SIX, Color.SPADE),
        ]
        trick = [(1, Card(Height.KING, Color.HEART))]
        trump = Color.SPADE
        valid = [Card(Height.QUEEN, Color.HEART), Card(Height.SIX, Color.HEART)]
        card = self._follow(hand, trick, trump, valid)
        assert card == Card(Height.QUEEN, Color.HEART)

    def test_follows_suit_when_no_trump(self):
        hand = [Card(Height.KING, Color.HEART), Card(Height.SIX, Color.HEART)]
        trick = [(1, Card(Height.ACE, Color.HEART))]
        trump = Color.SPADE  # no spades in hand
        valid = [Card(Height.KING, Color.HEART), Card(Height.SIX, Color.HEART)]
        card = self._follow(hand, trick, trump, valid)
        # No trump available → follow suit
        assert card == Card(Height.KING, Color.HEART)

    # Can't follow → play lowest trump
    def test_plays_lowest_trump_when_cant_follow(self):
        hand = [Card(Height.JACK, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        trick = [(1, Card(Height.ACE, Color.HEART))]
        trump = Color.SPADE
        valid = [Card(Height.JACK, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        card = self._follow(hand, trick, trump, valid)
        # Both cards are trump and there's nothing to follow → lowest trump
        assert card == Card(Height.SIX, Color.SPADE)

    # Can't follow and no trump → discard lowest value
    def test_discards_lowest_value_when_cant_follow_no_trump(self):
        hand = [Card(Height.ACE, Color.CLUB), Card(Height.SIX, Color.CLUB)]
        trick = [(1, Card(Height.ACE, Color.HEART))]
        trump = Color.DIAMOND
        valid = [Card(Height.ACE, Color.CLUB), Card(Height.SIX, Color.CLUB)]
        card = self._follow(hand, trick, trump, valid)
        assert card == Card(Height.SIX, Color.CLUB)


# ---------------------------------------------------------------------------
# Card play — following a trump lead
# ---------------------------------------------------------------------------


class TestFollowTrump:
    def setup_method(self):
        self.agent = RuleBasedAgent()

    def test_follows_trump_with_highest_trump(self):
        # Trump led → play highest trump to try to win
        hand = [Card(Height.ACE, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        trick = [(1, Card(Height.NINE, Color.SPADE))]  # Nine of trump led
        trump = Color.SPADE
        valid = [Card(Height.ACE, Color.SPADE), Card(Height.SIX, Color.SPADE)]
        obs = card_obs(hand, trick, trump)
        card = as_card(self.agent.select_action(obs, mask_from(valid)))
        assert card == Card(Height.ACE, Color.SPADE)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_full_game_completes(self):
        env = JassEnv()
        agent = RuleBasedAgent()
        obs, info = env.reset()
        terminated = False
        steps = 0
        while not terminated:
            action = agent.select_action(obs, info["action_mask"])
            obs, _, terminated, _, info = env.step(action)
            steps += 1
            assert steps < 50
        scores = env.engine.team_scores
        assert scores[0] + scores[1] >= 157

    def test_action_always_valid(self):
        env = JassEnv()
        agent = RuleBasedAgent()
        for _ in range(30):
            obs, info = env.reset()
            terminated = False
            while not terminated:
                mask = info["action_mask"]
                action = agent.select_action(obs, mask)
                assert mask[action] == 1.0, f"Chose invalid action {action}"
                obs, _, terminated, _, info = env.step(action)
