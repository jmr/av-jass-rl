"""
jass/environment/trump_heuristic.py — Stateless trump-selection helpers.

Lives in the environment package so it can be imported by both the evaluation
agents (RuleBasedAgent) and the search agents (PIMC) without creating circular
dependencies.

Public API
----------
best_trump_suit(hand_vec)     -> int   (0-3)
has_playable_trump(hand_vec)  -> bool
select_trump(hand_vec, action_mask) -> int  (0-4, 4 = SCHIEBEN)
"""

import torch

from jass.constant import Height

# ---------------------------------------------------------------------------
# Heuristic weights
# ---------------------------------------------------------------------------

_TRUMP_POWER = {
    Height.JACK:  7.0,
    Height.NINE:  5.0,
    Height.ACE:   4.0,
    Height.KING:  2.0,
    Height.QUEEN: 1.0,
    Height.TEN:   0.8,
    Height.EIGHT: 0.5,
    Height.SEVEN: 0.5,
    Height.SIX:   0.5,
}

# A suit needs at least this many cards alongside its Jack / Nine to qualify.
_MIN_CARDS_WITH_JACK = 3
_MIN_CARDS_WITH_NINE = 4

SCHIEBEN = 4


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def best_trump_suit(hand_vec: torch.Tensor) -> int:
    """
    Return the color index (0-3) of the suit with the highest trump power score.

    Scores each of the 4 suits by summing _TRUMP_POWER weights for every card
    of that suit present in hand_vec (36-dim one-hot).
    """
    best_suit, best_score = 0, -1.0
    for suit in range(4):
        score = sum(
            _TRUMP_POWER[Height(h)]
            for h in range(9)
            if hand_vec[suit * 9 + h]
        )
        if score > best_score:
            best_score, best_suit = score, suit
    return best_suit


def has_playable_trump(hand_vec: torch.Tensor) -> bool:
    """
    Return True if any suit in hand is strong enough to commit to as trump.

    A suit qualifies if:
      - it contains the Jack AND at least _MIN_CARDS_WITH_JACK cards total, OR
      - it contains the Nine AND at least _MIN_CARDS_WITH_NINE cards total.
    """
    for suit in range(4):
        cards = [h for h in range(9) if hand_vec[suit * 9 + h]]
        has_jack = Height.JACK in [Height(h) for h in cards]
        has_nine = Height.NINE in [Height(h) for h in cards]
        if (has_jack and len(cards) >= _MIN_CARDS_WITH_JACK) or (
            has_nine and len(cards) >= _MIN_CARDS_WITH_NINE
        ):
            return True
    return False


def select_trump(hand_vec: torch.Tensor, action_mask: torch.Tensor) -> int:
    """
    Choose the best trump action given a 37-dim trump observation.

    Returns:
        0-3  : best suit index
        4    : SCHIEBEN (only when action_mask[4] == 1 and hand is weak)
    """
    can_schieben = action_mask[4].item() == 1.0
    if can_schieben and not has_playable_trump(hand_vec):
        return SCHIEBEN
    return best_trump_suit(hand_vec)
