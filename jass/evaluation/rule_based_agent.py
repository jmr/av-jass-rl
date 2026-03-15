"""
Trump selection: count trump power cards (Jack=7pts, Nine=5pts, Ace=4pt, King=2pt, ...)
for each suit and pick the best one. Never Schieben.

Card play:
  Leading:
    - If we hold trump Jack or Nine → lead with the highest of them to strip opponents' trump.
    - Otherwise → play the highest-value non-trump card.
    - Fallback (only trump left) → play highest trump.

  Following a non-trump lead:
    - If the led card is high-value (Ace=11pts or Ten=10pts) AND we have trump available
      AND our partner is NOT currently winning the trick → trump with our lowest trump.
    - Otherwise → follow suit with the highest card of that suit.
    - If we cannot follow suit → lowest trump (only if partner not winning), else discard lowest-value non-trump.

  Following a trump lead:
    - Follow with the highest trump we have to try to win.
    - If we cannot follow trump (engine allowed other cards) → discard lowest-value card.

Observation layout (card phase, 1681 dims):
    [0:36]      hand one-hot
    [36:196]    current trick (4 slots × 40 = 160)
                each slot: rel_player one-hot (4) + card one-hot (36)
    [1640:1644] trump_vec (4-dim one-hot)

Trump observation layout (37 dims):
    [0:36]  hand one-hot
    [36]    schieben_flag (0.0 = phase 0a free choice, 1.0 = phase 0b forced)
"""

import torch
from jass.constant import Height, SCORING_NORMAL, SCORING_TRUMP
from jass.environment.env import SCHIEBEN
from jass.evaluation.evaluation_agents import Agent

# Minimum card strength to be considered a "high trump" worth leading with.
# Jack=100, Nine=99 both qualify. Ace of trump=~17, so threshold of 90 is safe.
_HIGH_TRUMP_STRENGTH = 90

# Point threshold above which a led card is worth stealing with trump.
# Ace=11, Ten=10 qualify. King=4 does not.
_HIGH_VALUE_THRESHOLD = 10

# Standard Jass rule of thumb for Schieben:
# A hand is strong enough to commit to trump if ANY suit satisfies:
#   - has the Jack AND at least 3 cards total in that suit, OR
#   - has the Nine AND at least 4 cards total in that suit.
# If no suit meets either condition, pass to the partner (Schieben).
_MIN_CARDS_WITH_JACK = 3
_MIN_CARDS_WITH_NINE = 4

# Heuristic weights for trump suit selection.
_TRUMP_POWER = {
    Height.JACK: 7.0,
    Height.NINE: 5.0,
    Height.ACE: 4.0,
    Height.KING: 2.0,
    Height.QUEEN: 1.0,
    Height.TEN: 0.8,
    Height.EIGHT: 0.5,
    Height.SEVEN: 0.5,
    Height.SIX: 0.5,
}


class RuleBasedAgent(Agent):
    """
    Deterministic heuristic agent for Jass.

    Uses the same (obs, action_mask) interface as the DQN agent so it can be
    dropped into the tournament runner as a plug-in replacement.
    """

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        assert int(action_mask.sum().item()) > 0, "Empty action mask"
        if action_mask.shape[0] == 36:
            return self._select_card(obs, action_mask)
        return self._select_trump(obs, action_mask)

    # ------------------------------------------------------------------
    # Trump selection (phase 0a and 0b share the same logic)
    # ------------------------------------------------------------------

    def _select_trump(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        """
        Choose the best trump suit (0-3), or Schieben (4) if the hand is weak.

        Schieben is only considered in phase 0a (action_mask[4] == 1).
        If the best suit scores below _SCHIEBEN_THRESHOLD (i.e. no Jack and no Nine
        in any suit), pass to the partner who may have a stronger hand.
        """
        hand_vec = obs[:36]

        can_schieben = action_mask[4].item() == 1.0
        if can_schieben and not self._has_playable_trump(hand_vec):
            return SCHIEBEN
        
        best_suit = 0
        best_score = -1.0
        for suit in range(4):
            score = sum(
                _TRUMP_POWER[Height(h)] for h in range(9) if hand_vec[suit * 9 + h]
            )
            if score > best_score:
                best_score = score
                best_suit = suit
        return best_suit

    @staticmethod
    def _has_playable_trump(hand_vec: torch.Tensor) -> bool:
        """
        Return True if any suit is strong enough to commit to as trump.

        A suit qualifies if:
          - it contains the Jack AND at least _MIN_CARDS_WITH_JACK cards total, OR
          - it contains the Nine AND at least _MIN_CARDS_WITH_NINE cards total.
        """
        for suit in range(4):
            cards = [h for h in range(9) if hand_vec[suit * 9 + h]]
            n = len(cards)
            has_jack = Height.JACK in [Height(h) for h in cards]
            has_nine = Height.NINE in [Height(h) for h in cards]
            if (has_jack and n >= _MIN_CARDS_WITH_JACK) or (
                has_nine and n >= _MIN_CARDS_WITH_NINE
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Card play
    # ------------------------------------------------------------------

    def _select_card(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        # Layout: hand(36) + trick(160) + hist(1440) + chooser(4) + trump(4)
        trump_vec = obs[1640:1644]
        trump_color = int(trump_vec.argmax().item())

        # Parse the current trick (4 slots × 40 dims each).
        # Each slot: rel_player one-hot (4 dims) + card one-hot (36 dims).
        trick_start = 36
        slot_size = 40
        lead_color = -1
        lead_card_idx = -1
        trick_cards: list[tuple[int, int]] = []  # (rel_player, card_idx)

        for slot in range(4):
            base = trick_start + slot * slot_size
            slot_vec = obs[base : base + slot_size]
            card_vec = slot_vec[4:]
            if card_vec.sum() > 0:
                card_idx = int(card_vec.argmax().item())
                rel_player = int(slot_vec[:4].argmax().item())
                if slot == 0:
                    lead_color = card_idx // 9
                    lead_card_idx = card_idx
                trick_cards.append((rel_player, card_idx))

        valid_indices = action_mask.nonzero(as_tuple=True)[0].tolist()
        trumps = [i for i in valid_indices if i // 9 == trump_color]

        # ---- LEADING ----
        if not trick_cards:
            return self._lead(valid_indices, trumps, trump_color)

        # ---- FOLLOWING ----
        # Partner = rel_player 2; check if they are currently winning the trick.
        partner_winning = (
            self._trick_winner(trick_cards, trump_color, lead_color) == 2
        )

        if lead_color == trump_color:
            return self._follow_trump(valid_indices, trumps, trump_color)

        return self._follow_non_trump(
            valid_indices,
            trumps,
            trump_color,
            lead_color,
            lead_card_idx,
            partner_winning,
        )

    def _lead(
        self, valid_indices: list[int], trumps: list[int], trump_color: int
    ) -> int:
        """
        Decide which card to lead with.

        Strategy: strip opponents of trump early by leading with Jack or Nine.
        If we don't have high trump, lead with the highest-value non-trump card.
        """
        high_trumps = [
            i
            for i in trumps
            if self._card_strength(i, trump_color) >= _HIGH_TRUMP_STRENGTH
        ]
        if high_trumps:
            return self._highest_strength_card(high_trumps, trump_color)

        non_trumps = [i for i in valid_indices if i // 9 != trump_color]
        if non_trumps:
            return self._highest_value_card(non_trumps, trump_color)

        # Only trump cards left — play highest
        return self._highest_strength_card(valid_indices, trump_color)

    def _follow_trump(
        self, valid_indices: list[int], trumps: list[int], trump_color: int
    ) -> int:
        """Trump was led: follow with our highest trump to try to win."""
        if trumps:
            return self._highest_strength_card(trumps, trump_color)
        # Engine allowed non-trump — discard cheapest
        return self._lowest_value_card(valid_indices, trump_color)

    @staticmethod
    def _trick_winner(
        trick_cards: list[tuple[int, int]], trump_color: int, lead_color: int
    ) -> int:
        """
        Return the rel_player who is currently winning the trick.

        Rules:
          - Trump beats any non-trump.
          - Among same-suit cards, highest _card_strength wins.
          - An off-suit non-trump card cannot beat the current winner.
        """
        best_player, best_card = trick_cards[0]
        for rel_player, card_idx in trick_cards[1:]:
            card_color = card_idx // 9
            best_color = best_card // 9
            if card_color == trump_color and best_color != trump_color:
                # Trump beats non-trump
                best_player, best_card = rel_player, card_idx
            elif card_color == best_color:
                # Same suit: higher strength wins
                if RuleBasedAgent._card_strength(card_idx, trump_color) > \
                        RuleBasedAgent._card_strength(best_card, trump_color):
                    best_player, best_card = rel_player, card_idx
            # else: off-suit non-trump → cannot beat current winner
        return best_player

    def _follow_non_trump(
        self,
        valid_indices: list[int],
        trumps: list[int],
        trump_color: int,
        lead_color: int,
        lead_card_idx: int,
        partner_winning: bool,
    ) -> int:
        """
        Non-trump was led.

        Priority:
          1. If lead card is high-value AND we have trump AND partner is NOT winning
             → trump with lowest trump (steal the points without wasting high trump).
          2. Follow suit with the highest card of that suit.
          3. Can't follow + partner not winning → lowest trump; else discard lowest-value non-trump.
        """
        follow = [i for i in valid_indices if i // 9 == lead_color]

        lead_card_points = SCORING_NORMAL[lead_card_idx % 9]
        should_trump = (
            lead_card_points >= _HIGH_VALUE_THRESHOLD and trumps and not partner_winning
        )
        if should_trump:
            return self._lowest_strength_card(trumps, trump_color)

        if follow:
            return self._highest_strength_card(follow, trump_color)

        # Cannot follow suit: only trump if partner isn't already winning
        non_trumps = [i for i in valid_indices if i // 9 != trump_color]
        if trumps and not partner_winning:
            return self._lowest_strength_card(trumps, trump_color)

        if non_trumps:
            return self._lowest_value_card(non_trumps, trump_color)

        return valid_indices[0]  # forced to play trump (nothing else left)

    # ------------------------------------------------------------------
    # Card value / strength helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _card_score(card_idx: int, trump_color: int) -> int:
        color = card_idx // 9
        height = card_idx % 9
        return SCORING_TRUMP[height] if color == trump_color else SCORING_NORMAL[height]

    @staticmethod
    def _card_strength(card_idx: int, trump_color: int) -> int:
        """Trick-winning strength (mirrors JassEngine._get_card_strength)."""
        color = card_idx // 9
        height = card_idx % 9
        if color == trump_color:
            if height == Height.JACK:
                return 100
            if height == Height.NINE:
                return 99
            return 20 - height
        return 10 - height

    def _highest_value_card(self, indices: list[int], trump_color: int) -> int:
        return max(indices, key=lambda i: self._card_score(i, trump_color))

    def _highest_strength_card(self, indices: list[int], trump_color: int) -> int:
        return max(indices, key=lambda i: self._card_strength(i, trump_color))

    def _lowest_strength_card(self, indices: list[int], trump_color: int) -> int:
        return min(indices, key=lambda i: self._card_strength(i, trump_color))

    def _lowest_value_card(self, indices: list[int], trump_color: int) -> int:
        return min(indices, key=lambda i: self._card_score(i, trump_color))
