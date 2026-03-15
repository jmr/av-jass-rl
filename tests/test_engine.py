"""
tests/test_engine.py — Unit tests for JassEngine.

Coverage:
  - Card index encoding (roundtrip)
  - Card distribution
  - hand_to_tensor
  - get_valid_moves (all rule branches)
  - resolve_trick (winner determination, scoring, bonuses)
  - void_suits tracking
  - get_state_for_choice (shape, content, relative encoding)
  - Full-game score integrity
"""

import torch

from jass.environment.engine import JassEngine
from jass.constant import Card, Color, Height


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_engine(trump: Color = Color.SPADE) -> JassEngine:
    """Return an engine with trump set and empty hands."""
    e = JassEngine()
    e.set_trump(trump, first_player=0, trump_chooser=0)
    return e


def set_hands(engine: JassEngine, hands: list[list[Card]]):
    """Directly assign hands (bypassing distribute_cards) for controlled tests."""
    engine.hands = [list(h) for h in hands]


def play_trick(engine: JassEngine, plays: list[tuple[int, Card]]) -> int:
    """
    Play all cards in a trick and resolve it. Returns the winner seat index.

    Adds each card to the player's hand first so that play_card() can remove it —
    the engine enforces hand membership via list.remove().
    """
    for player_idx, card in plays:
        engine.hands[player_idx].append(card)
    for player_idx, card in plays:
        engine.play_card(player_idx, card)
    return engine.resolve_trick()


def card_indices(cards: list[Card]) -> list[int]:
    """Return sorted card indices — used to compare card lists without needing __hash__."""
    return sorted(JassEngine.card_to_idx(c) for c in cards)


# ---------------------------------------------------------------------------
# Card index encoding
# ---------------------------------------------------------------------------


class TestCardIndex:
    def test_roundtrip_all_cards(self):
        """card_to_idx and idx_to_card must be exact inverses for all 36 cards."""
        for idx in range(36):
            card = JassEngine.idx_to_card(idx)
            assert JassEngine.card_to_idx(card) == idx

    def test_index_formula(self):
        """Index = color * 9 + height, matching Color and Height enum values."""
        card = Card(Height.JACK, Color.HEART)  # 1*9 + 3 = 12
        assert JassEngine.card_to_idx(card) == 12

    def test_seven_of_diamonds_is_34(self):
        """Card index 34 must be the 7 of diamonds (the trump-chooser card in real games)."""
        card = JassEngine.idx_to_card(34)
        assert card.color == Color.DIAMOND
        assert card.height == Height.SEVEN

    def test_all_36_indices_produce_unique_cards(self):
        cards = [JassEngine.idx_to_card(i) for i in range(36)]
        # Convert to (color, height) tuples to use set deduplication
        tuples = [(c.color, c.height) for c in cards]
        assert len(set(tuples)) == 36


# ---------------------------------------------------------------------------
# Card distribution
# ---------------------------------------------------------------------------


class TestDistributeCards:
    def test_four_players_nine_cards_each(self):
        e = JassEngine()
        e.distribute_cards()
        for hand in e.hands:
            assert len(hand) == 9

    def test_no_duplicates_across_hands(self):
        e = JassEngine()
        e.distribute_cards()
        all_cards = [(c.color, c.height) for hand in e.hands for c in hand]
        assert len(all_cards) == len(set(all_cards)) == 36

    def test_all_36_cards_present(self):
        e = JassEngine()
        e.distribute_cards()
        all_indices = {JassEngine.card_to_idx(c) for hand in e.hands for c in hand}
        assert all_indices == set(range(36))


# ---------------------------------------------------------------------------
# hand_to_tensor
# ---------------------------------------------------------------------------


class TestHandToTensor:
    def test_shape(self):
        e = JassEngine()
        e.distribute_cards()
        t = e.hand_to_tensor(0)
        assert t.shape == (36,)

    def test_exactly_nine_ones(self):
        e = JassEngine()
        e.distribute_cards()
        for p in range(4):
            assert e.hand_to_tensor(p).sum().item() == 9

    def test_correct_bits_set(self):
        e = JassEngine()
        e.distribute_cards()
        for p in range(4):
            t = e.hand_to_tensor(p)
            for card in e.hands[p]:
                assert t[JassEngine.card_to_idx(card)].item() == 1.0

    def test_decreases_after_card_played(self):
        e = make_engine()
        card = Card(Height.ACE, Color.SPADE)
        # Card must be in the hand before play_card() can remove it
        set_hands(
            e,
            [
                [card],
                [Card(Height.SIX, Color.HEART)],
                [Card(Height.SIX, Color.DIAMOND)],
                [Card(Height.SIX, Color.CLUB)],
            ],
        )
        e.play_card(0, card)
        assert e.hand_to_tensor(0).sum().item() == 0


# ---------------------------------------------------------------------------
# get_valid_moves
# ---------------------------------------------------------------------------


class TestValidMoves:
    def test_lead_can_play_anything(self):
        """First card of a trick: any card in hand is valid."""
        e = make_engine(trump=Color.SPADE)
        hand = [Card(Height.ACE, Color.HEART), Card(Height.KING, Color.DIAMOND)]
        set_hands(e, [hand, [], [], []])
        assert card_indices(e.get_valid_moves(0)) == card_indices(hand)

    def test_must_follow_trump_when_trump_led(self):
        """When trump is led, player must play trump if they have any."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.SPADE)
        spade_king = Card(Height.KING, Color.SPADE)
        heart_ace = Card(Height.ACE, Color.HEART)
        set_hands(e, [[lead], [spade_king, heart_ace], [], []])
        e.play_card(0, lead)
        valid = e.get_valid_moves(1)
        assert card_indices(valid) == card_indices([spade_king])

    def test_trump_jack_exception_when_trump_led(self):
        """If the player's only trump is the Jack, they may play anything."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.SPADE)
        trump_jack = Card(Height.JACK, Color.SPADE)
        heart_ace = Card(Height.ACE, Color.HEART)
        set_hands(e, [[lead], [trump_jack, heart_ace], [], []])
        e.play_card(0, lead)
        valid = e.get_valid_moves(1)
        assert card_indices(valid) == card_indices([trump_jack, heart_ace])

    def test_must_follow_suit_when_non_trump_led(self):
        """When non-trump is led, must follow that suit if possible."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.HEART)
        heart_king = Card(Height.KING, Color.HEART)
        diamond_ace = Card(Height.ACE, Color.DIAMOND)
        set_hands(e, [[lead], [heart_king, diamond_ace], [], []])
        e.play_card(0, lead)
        valid = e.get_valid_moves(1)
        assert card_indices(valid) == card_indices([heart_king])

    def test_void_in_lead_can_play_anything(self):
        """If void in the lead suit, any card (including trump) is valid."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.HEART)
        spade_ace = Card(Height.ACE, Color.SPADE)
        diamond_ace = Card(Height.ACE, Color.DIAMOND)
        p1_hand = [spade_ace, diamond_ace]
        set_hands(e, [[lead], p1_hand, [], []])
        e.play_card(0, lead)
        valid = e.get_valid_moves(1)
        assert card_indices(valid) == card_indices(p1_hand)

    def test_cannot_undertrump(self):
        """Cannot play a lower trump than one already in the trick if other options exist."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.HEART)
        spade_king = Card(Height.KING, Color.SPADE)  # strength 19
        spade_six = Card(Height.SIX, Color.SPADE)  # strength 12 < 19 → undertrump
        diamond_ace = Card(Height.ACE, Color.DIAMOND)
        set_hands(e, [[lead], [spade_king], [spade_six, diamond_ace], []])
        e.play_card(0, lead)
        e.play_card(1, spade_king)
        valid = e.get_valid_moves(2)
        valid_indices = card_indices(valid)
        assert JassEngine.card_to_idx(diamond_ace) in valid_indices
        assert JassEngine.card_to_idx(spade_six) not in valid_indices

    def test_undertrump_allowed_when_only_have_lower_trumps(self):
        """If the entire hand consists of lower trumps, undertrumping is forced."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.HEART)
        spade_king = Card(Height.KING, Color.SPADE)  # strength 19
        spade_six = Card(Height.SIX, Color.SPADE)  # strength 12
        spade_seven = Card(Height.SEVEN, Color.SPADE)  # strength 13
        set_hands(e, [[lead], [spade_king], [spade_six, spade_seven], []])
        e.play_card(0, lead)
        e.play_card(1, spade_king)
        valid = e.get_valid_moves(2)
        assert card_indices(valid) == card_indices([spade_six, spade_seven])

    def test_no_trump_in_hand_when_trump_led(self):
        """When trump is led and player has no trump, any card is valid."""
        e = make_engine(trump=Color.SPADE)
        lead = Card(Height.ACE, Color.SPADE)
        heart_ace = Card(Height.ACE, Color.HEART)
        diamond_ace = Card(Height.ACE, Color.DIAMOND)
        set_hands(e, [[lead], [heart_ace, diamond_ace], [], []])
        e.play_card(0, lead)
        valid = e.get_valid_moves(1)
        assert card_indices(valid) == card_indices([heart_ace, diamond_ace])


# ---------------------------------------------------------------------------
# resolve_trick — winner determination
# ---------------------------------------------------------------------------


class TestResolveTrick:
    def test_highest_lead_suit_wins(self):
        """With no trump played, the highest card of the lead suit wins."""
        e = make_engine(trump=Color.SPADE)
        winner = play_trick(
            e,
            [
                (0, Card(Height.TEN, Color.HEART)),  # lead
                (1, Card(Height.ACE, Color.HEART)),  # higher → wins
                (2, Card(Height.KING, Color.HEART)),
                (3, Card(Height.NINE, Color.DIAMOND)),  # off-suit, irrelevant
            ],
        )
        assert winner == 1

    def test_trump_beats_lead_suit(self):
        """A trump card beats any non-trump, regardless of height."""
        e = make_engine(trump=Color.SPADE)
        winner = play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),  # lead, highest heart
                (1, Card(Height.SIX, Color.SPADE)),  # lowest trump → still wins
                (2, Card(Height.KING, Color.HEART)),
                (3, Card(Height.QUEEN, Color.HEART)),
            ],
        )
        assert winner == 1

    def test_highest_trump_wins_when_multiple_trumps(self):
        """The highest trump card wins if multiple trump cards are played."""
        e = make_engine(trump=Color.SPADE)
        winner = play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),
                (1, Card(Height.KING, Color.SPADE)),  # trump, strength 19
                (2, Card(Height.ACE, Color.SPADE)),  # trump, strength 20 → wins
                (3, Card(Height.QUEEN, Color.SPADE)),  # trump, lower
            ],
        )
        assert winner == 2

    def test_jack_of_trump_is_highest(self):
        """The Jack of trump (strength 100) beats all other trump cards."""
        e = make_engine(trump=Color.SPADE)
        winner = play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),
                (1, Card(Height.ACE, Color.SPADE)),  # strength 20
                (2, Card(Height.NINE, Color.SPADE)),  # strength 99
                (3, Card(Height.JACK, Color.SPADE)),  # strength 100 → wins
            ],
        )
        assert winner == 3

    def test_nine_of_trump_beats_ace_of_trump(self):
        """The Nine of trump (strength 99) beats the Ace of trump (strength 20)."""
        e = make_engine(trump=Color.SPADE)
        winner = play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),
                (1, Card(Height.ACE, Color.SPADE)),  # strength 20
                (2, Card(Height.NINE, Color.SPADE)),  # strength 99 → wins
                (3, Card(Height.KING, Color.SPADE)),
            ],
        )
        assert winner == 2

    def test_off_suit_non_trump_never_wins(self):
        """A card that is neither the lead suit nor trump can never win."""
        e = make_engine(trump=Color.SPADE)
        winner = play_trick(
            e,
            [
                (0, Card(Height.SIX, Color.HEART)),  # lead (weakest heart)
                (1, Card(Height.ACE, Color.DIAMOND)),  # off-suit → cannot win
                (2, Card(Height.ACE, Color.CLUB)),  # off-suit → cannot win
                (3, Card(Height.KING, Color.DIAMOND)),  # off-suit → cannot win
            ],
        )
        assert winner == 0  # original lead wins by default


# ---------------------------------------------------------------------------
# resolve_trick — scoring
# ---------------------------------------------------------------------------


class TestScoring:
    def test_normal_card_points(self):
        """Point values for non-trump cards must match SCORING_NORMAL."""
        e = make_engine(trump=Color.SPADE)
        # Trick: all hearts (non-trump) — ACE(11) + KING(4) + TEN(10) + QUEEN(3) = 28
        play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),
                (1, Card(Height.KING, Color.HEART)),
                (2, Card(Height.TEN, Color.HEART)),
                (3, Card(Height.QUEEN, Color.HEART)),
            ],
        )
        assert e.team_scores[0] == 11 + 4 + 10 + 3  # P0 wins → Team 0

    def test_trump_card_points(self):
        """Point values for trump cards must match SCORING_TRUMP (Jack=20, Nine=14)."""
        e = make_engine(trump=Color.SPADE)
        # Trick: trump Jack wins; includes Nine of trump (14) and Ace of trump (11)
        play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),
                (1, Card(Height.JACK, Color.SPADE)),  # wins, 20 pts
                (2, Card(Height.NINE, Color.SPADE)),  # 14 pts
                (3, Card(Height.ACE, Color.SPADE)),  # 11 pts
            ],
        )
        # Heart Ace = 11 (normal), Trump Jack = 20, Trump Nine = 14, Trump Ace = 11
        assert e.team_scores[1] == 11 + 20 + 14 + 11  # P1 → Team 1

    def test_last_trick_bonus_five_points(self):
        """The last (9th) trick awards 5 extra points to the winner."""
        # Shortcut: inject fake history to put engine in "last trick" state
        e2 = make_engine(trump=Color.SPADE)
        e2.history = [[] for _ in range(8)]  # 8 fake completed tricks
        e2.winner_idxs = [0] * 8  # Team 0 won all so far
        # Play the 9th trick (all zero-point cards except the 5-point bonus)
        play_trick(
            e2,
            [
                (0, Card(Height.SIX, Color.HEART)),
                (1, Card(Height.SIX, Color.DIAMOND)),
                (2, Card(Height.SIX, Color.CLUB)),
                (3, Card(Height.SIX, Color.SPADE)),  # trump six wins (strength 12)
            ],
        )
        # P3 (Team 1) wins last trick: 0 pts from cards + 5 last-trick bonus
        assert e2.team_scores[1] == 5

    def test_match_bonus_100_points(self):
        """If one team wins all 9 tricks, they get an extra 100-point match bonus."""
        e = make_engine(trump=Color.SPADE)
        e.history = [[] for _ in range(8)]
        e.winner_idxs = [0] * 8  # Team 0 won all 8 previous tricks
        # Team 0 wins the last trick too (P0 leads trump ACE, wins)
        play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.SPADE)),  # wins
                (1, Card(Height.SIX, Color.HEART)),
                (2, Card(Height.SIX, Color.DIAMOND)),
                (3, Card(Height.SIX, Color.CLUB)),
            ],
        )
        # sum(winner_idxs) == 0 → match → 100 bonus + 5 last trick + 11 ace
        assert e.team_scores[0] == 11 + 5 + 100


# ---------------------------------------------------------------------------
# void_suits tracking
# ---------------------------------------------------------------------------


class TestVoidSuits:
    def test_void_recorded_when_discarding(self):
        """void_suits[player, lead_color] must be set when a player discards."""
        e = make_engine(trump=Color.SPADE)
        # P0 leads HEART; P1 plays DIAMOND (neither lead nor trump) → void in HEART
        play_trick(
            e,
            [
                (0, Card(Height.ACE, Color.HEART)),
                (1, Card(Height.ACE, Color.DIAMOND)),  # discard → void in HEART
                (2, Card(Height.SIX, Color.HEART)),
                (3, Card(Height.SIX, Color.HEART)),
            ],
        )
        assert e.void_suits[1, Color.HEART.value].item() == 1.0

    def test_void_not_set_for_lead_player(self):
        """The lead player's void status is never updated (they chose the suit)."""
        e = make_engine(trump=Color.SPADE)
        play_trick(
            e,
            [
                (0, Card(Height.SIX, Color.HEART)),
                (1, Card(Height.SIX, Color.HEART)),
                (2, Card(Height.SIX, Color.HEART)),
                (3, Card(Height.SIX, Color.HEART)),
            ],
        )
        assert e.void_suits[0, Color.HEART.value].item() == 0.0


# ---------------------------------------------------------------------------
# get_state_for_choice
# ---------------------------------------------------------------------------


class TestGetStateForChoice:
    def test_shape(self):
        e = JassEngine()
        e.distribute_cards()
        e.set_trump(Color.SPADE, first_player=0, trump_chooser=0)
        assert e.get_state_for_choice(0).shape == (1681,)

    def test_hand_section_matches_hand_to_tensor(self):
        """First 36 dims must equal hand_to_tensor for the same player."""
        e = JassEngine()
        e.distribute_cards()
        e.set_trump(Color.SPADE, first_player=0, trump_chooser=0)
        state = e.get_state_for_choice(0)
        assert torch.equal(state[:36], e.hand_to_tensor(0))

    def test_trump_section_reflects_trump_color(self):
        """The trump one-hot must match the set trump."""
        e = JassEngine()
        e.distribute_cards()
        e.set_trump(Color.HEART, first_player=0, trump_chooser=0)
        state = e.get_state_for_choice(0)
        # Layout: hand(36) + trick(160) + hist(1440) + chooser(4) = 1640, then trump(4)
        trump_vec = state[1640:1644]
        assert trump_vec[Color.HEART.value].item() == 1.0
        assert trump_vec.sum().item() == 1.0

    def test_schieben_flag_reflects_engine(self):
        """Last dim must be 1 when engine.schieben=True, 0 otherwise."""
        e = JassEngine()
        e.distribute_cards()
        e.set_trump(Color.SPADE, first_player=0, trump_chooser=0, schieben=False)
        assert e.get_state_for_choice(0)[-1].item() == 0.0

        e.schieben = True
        assert e.get_state_for_choice(0)[-1].item() == 1.0

    def test_relative_encoding_differs_by_perspective(self):
        """Players 0 and 1 must see different relative encodings of the same trick."""
        e = make_engine(trump=Color.SPADE)
        ace = Card(Height.ACE, Color.HEART)
        set_hands(
            e,
            [
                [ace],
                [Card(Height.KING, Color.HEART)],
                [Card(Height.QUEEN, Color.HEART)],
                [Card(Height.JACK, Color.HEART)],
            ],
        )
        e.play_card(0, ace)  # ace is in P0's hand, so remove works

        state_p0 = e.get_state_for_choice(0)
        state_p1 = e.get_state_for_choice(1)
        # The trick section (dims 36–195) must differ between the two perspectives
        assert not torch.equal(state_p0[36:196], state_p1[36:196])

    def test_scores_section_is_normalized(self):
        """Normalised score dims must equal team_scores / 157."""
        e = make_engine(trump=Color.SPADE)
        e.team_scores = [78, 79]
        state = e.get_state_for_choice(0)
        # Layout: hand(36) + trick(160) + hist(1440) + chooser(4) + trump(4) + void(16) = 1660
        scores = state[1660:1662]
        assert abs(scores[0].item() - 78 / 157.0) < 1e-5
        assert abs(scores[1].item() - 79 / 157.0) < 1e-5


# ---------------------------------------------------------------------------
# Full game integrity
# ---------------------------------------------------------------------------


class TestFullGame:
    def _play_random_game(self) -> JassEngine:
        """Play a complete random game and return the engine."""
        import random

        e = JassEngine()
        e.distribute_cards()
        e.set_trump(Color(random.randint(0, 3)), first_player=0, trump_chooser=0)
        current = 0
        for _ in range(9):
            for _ in range(4):
                valid = e.get_valid_moves(current)
                card = random.choice(valid)
                e.play_card(current, card)
                current = e.current_player
            winner = e.resolve_trick()
            current = winner
        return e

    def test_scores_sum_to_157_or_257(self):
        """Total points across both teams must be 157 (normal) or 257 (match bonus)."""
        for _ in range(50):
            e = self._play_random_game()
            total = sum(e.team_scores)
            assert total in (157, 257), f"Unexpected total: {total}"

    def test_all_cards_played(self):
        """After a full game, all hands must be empty."""
        for _ in range(20):
            e = self._play_random_game()
            for hand in e.hands:
                assert len(hand) == 0

    def test_nine_tricks_in_history(self):
        """History must contain exactly 9 completed tricks."""
        for _ in range(20):
            e = self._play_random_game()
            assert len(e.history) == 9
