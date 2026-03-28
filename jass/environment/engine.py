import random

import torch
from typing import List
from jass.constant import Card, Color, Height, SCORING_NORMAL, SCORING_TRUMP


class JassEngine:
    def __init__(self):
        self.card_collections = [
            Card(height=height, color=col) for col in Color for height in Height
        ]
        self.nb_cards = len(self.card_collections)
        self.reset()

    @staticmethod
    def idx_to_card(idx: int) -> Card:
        """Return the card corresponding to an index."""
        return Card(height=Height(idx % 9), color=Color(idx // 9))

    @staticmethod
    def card_to_idx(card: Card) -> int:
        return card.color * 9 + card.height

    def reset(self):
        self.hands = [[] for _ in range(4)]
        self.history = []  # List of completed tricks
        self.current_trick: List[tuple[int, Card]] = []
        self.void_suits = torch.zeros((4, 4))  # [Player, Color] - 1 if player is void
        self.trump = None
        self.current_player = 0
        self.team_scores = [0, 0]  # Team 0 (P0, P2), Team 1 (P1, P3)
        self.trump_chooser = None
        self.winner_idxs = []
        self.schieben = False  # True if trump was determined via Schieben

    def clone(self) -> "JassEngine":
        """
        Fast clone of the engine state for MCTS simulation.

        Card objects are shared across the original and the clone — this is
        safe because cards are never mutated in place (play_card only removes
        them from hand lists).
        """
        c = object.__new__(JassEngine)
        c.card_collections = self.card_collections  # shared, never mutated
        c.nb_cards = self.nb_cards
        c.hands = [list(h) for h in self.hands]
        c.history = [list(trick) for trick in self.history]
        c.current_trick = list(self.current_trick)
        c.void_suits = self.void_suits.clone()  # tensor: must clone
        c.trump = self.trump
        c.current_player = self.current_player
        c.team_scores = list(self.team_scores)
        c.trump_chooser = self.trump_chooser
        c.winner_idxs = list(self.winner_idxs)
        c.schieben = self.schieben
        return c

    def distribute_cards(self):
        """Distribute the cards by randomly shuffling the collection and selecting the hands by slice of 9"""
        deck = self.card_collections.copy()
        random.shuffle(deck)
        self.hands = [deck[i * 9 : (i + 1) * 9] for i in range(4)]

    def set_trump(
        self,
        trump: Color,
        first_player: int,
        trump_chooser: int,
        schieben: bool = False,
    ):
        """After decision, set the trump, who chose and who is the first to play."""
        self.trump = trump
        self.trump_chooser = trump_chooser
        self.current_player = first_player
        self.schieben = schieben

    def hand_to_tensor(self, player_idx: int) -> torch.Tensor:
        """Cast the hand to a one-hot encoded vector."""
        tensor = torch.zeros(36)
        for card in self.hands[player_idx]:
            tensor[self.card_to_idx(card)] = 1
        return tensor

    def get_valid_moves(self, player_idx: int) -> List[Card]:
        hand = self.hands[player_idx]
        if not self.current_trick:
            # First player can play anything
            return hand

        lead_card = self.current_trick[0][1]
        lead_color = lead_card.color

        # Check hand composition
        trumps_in_hand = [c for c in hand if c.color == self.trump]
        has_lead_color = any(c.color == lead_color for c in hand)

        # Special check: Does player only have the Jack of Trump?
        has_only_trump_jack = (
            len(trumps_in_hand) == 1 and trumps_in_hand[0].height == Height.JACK
        )

        # --- CASE 1: TRUMP IS LED ---
        if lead_color == self.trump:
            # If trump is led, must follow suit unless your only trump is the Jack.
            if has_lead_color:
                if has_only_trump_jack:
                    return hand
                else:
                    return trumps_in_hand
            else:
                # If no trump is in our hands, play anything.
                return hand

        # --- CASE 2: NON-TRUMP IS LED ---
        valid_moves = []

        # Determine if somebody has already played trump and get the highest trump card
        highest_trump_val = -1
        for _, c in self.current_trick:
            if c.color == self.trump:
                highest_trump_val = max(highest_trump_val, self._get_card_strength(c))

        for card in hand:
            # A) Following suit is always valid (as lead color is not trump)
            if card.color == lead_color:
                valid_moves.append(card)
                continue

            # B) Playing a Trump (Trumping)
            if card.color == self.trump:
                # Rule:
                # If someone already trumped, you cannot play a lower trump
                # unless you only have trumps left in your hand.
                if highest_trump_val != -1:
                    if self._get_card_strength(card) < highest_trump_val:
                        # This is an undertrump. Only allowed if hand is ONLY trumps.
                        if all(
                            c.color == self.trump
                            and self._get_card_strength(c) < highest_trump_val
                            for c in hand
                        ):
                            valid_moves.append(card)
                    else:
                        valid_moves.append(card)  # Overtrumping is allowed
                else:
                    valid_moves.append(
                        card
                    )  # First trump in the trick is always allowed
                continue

            # C) no card of the lead color
            if not has_lead_color:
                valid_moves.append(card)

        return valid_moves

    def get_valid_move_mask(self, player_idx: int) -> torch.Tensor:
        valid_moves = self.get_valid_moves(player_idx=player_idx)
        mask = torch.zeros(self.nb_cards)
        for m in valid_moves:
            mask[self.card_to_idx(m)] = 1
        return mask

    def _get_card_strength(self, card: Card) -> int:
        """Returns relative strength for winning a trick."""
        if card.color == self.trump:
            if card.height == Height.JACK:
                return 100
            if card.height == Height.NINE:
                return 99
            # Trump higher than any other color
            return 20 - card.height.value
        # All color weaker than trump
        return 10 - card.height.value

    def play_card(self, player_idx: int, card: Card):
        """Play the given card, record it in the trick and remove it from hand."""
        self.current_trick.append((player_idx, card))
        self.hands[player_idx].remove(card)
        # move to the next player
        self.current_player = (player_idx + 1) % 4

    def resolve_trick(self) -> int:
        # To start, the first card played is the best
        lead_color = self.current_trick[0][1].color
        winner_idx, best_card = self.current_trick[0]
        for p_idx, card in self.current_trick[1:]:
            is_better = False
            if card.color == self.trump:
                # if the color of the card is trump, then it beats only if the card strength is greater than the best_card
                is_better = best_card.color != self.trump or self._get_card_strength(
                    card
                ) > self._get_card_strength(best_card)
            elif card.color == lead_color and best_card.color != self.trump:
                # if the card color is not trump but it is the lead card color,
                # then it beats if the card strength is greater
                # than the best card
                is_better = self._get_card_strength(card) > self._get_card_strength(
                    best_card
                )
            else:
                # The card is not trump and either doesn't match the lead color
                # or matches but can't beat a trump best card.
                if card.color != lead_color:
                    # Player didn't follow the lead color nor play trump —
                    # they are void in the lead suit, record it.
                    self.void_suits[p_idx, lead_color.value] = 1
                is_better = False
            if is_better:
                best_card, winner_idx = card, p_idx

        self.winner_idxs.append(winner_idx % 2)
        points = sum(
            (SCORING_TRUMP if c.color == self.trump else SCORING_NORMAL)[c.height]
            for _, c in self.current_trick
        )
        if len(self.history) == 8:
            # if it is the last trick, add the 5 last points
            points += 5

            if sum(self.winner_idxs) == 8 or sum(self.winner_idxs) == 0:
                # if all the tricks have been won by the same team
                # 100 bonus points 'match'
                points += 100

        self.team_scores[winner_idx % 2] += points
        self.history.append(list(self.current_trick))
        # Reset the trick
        self.current_trick = []
        return winner_idx

    def _get_card_points(self, card: Card) -> int:
        if card.color == self.trump:
            return SCORING_TRUMP[card.height.value]
        return SCORING_NORMAL[card.height.value]

    def get_state_for_choice(self, player_id: int) -> torch.Tensor:
        """
        Returns a 1681-dim state vector from the perspective of player_id.

        All player indices are encoded relatively:
            0 = self (player_id)
            1 = left opponent  ((player_id + 1) % 4)
            2 = teammate       ((player_id + 2) % 4)
            3 = right opponent ((player_id + 3) % 4)

        Layout (dims):
            hand_vec        36   one-hot cards in hand
            trick_tensor   160   current trick by play order; each slot = rel_player(4) + card(36)
            hist_tensor   1440   history by play order;       each slot = rel_player(4) + card(36)
            chooser_vec      4   one-hot relative trump chooser
            trump_vec        4   one-hot trump suit
            void_relative   16   void-suit matrix reordered by relative player
            scores_vec       2   [my_score, opp_score] normalised by 157
            played_mask      9   1 if trick t has been played
            winner_vec       9   0 = my team won trick t, 1 = opponent won (0 for unplayed)
            schieben_vec     1   1 if trump was determined via Schieben
            ──────────────────
            Total         1681
        """

        def rel(p_idx: int) -> int:
            return (p_idx - player_id) % 4

        my_team = player_id % 2

        # --- Hand (36) ---
        hand_vec = self.hand_to_tensor(player_id)

        # --- Current trick by play order (4 × 40 = 160) ---
        # slot index = order of play (0 = lead card, 1 = second, ...)
        # each slot: relative_player one-hot (4) + card one-hot (36)
        trick_tensor = torch.zeros(4, 40)
        for slot_idx, (p_idx, card) in enumerate(self.current_trick):
            trick_tensor[slot_idx, rel(p_idx)] = 1
            trick_tensor[slot_idx, 4 + self.card_to_idx(card)] = 1

        # --- History by play order (9 × 4 × 40 = 1440) ---
        hist_tensor = torch.zeros(9, 4, 40)
        for t_idx, trick in enumerate(self.history):
            for slot_idx, (p_idx, card) in enumerate(trick):
                hist_tensor[t_idx, slot_idx, rel(p_idx)] = 1
                hist_tensor[t_idx, slot_idx, 4 + self.card_to_idx(card)] = 1

        # --- Trump chooser (4) — relative index ---
        chooser_vec = torch.zeros(4)
        if self.trump_chooser is not None:
            chooser_vec[rel(self.trump_chooser)] = 1

        # --- Trump color (4) ---
        trump_vec = torch.zeros(4)
        if self.trump is not None:
            trump_vec[self.trump.value] = 1

        # --- Void suits (4 × 4 = 16) — rows reordered by relative player ---
        void_relative = torch.zeros(4, 4)
        for p_idx in range(4):
            void_relative[rel(p_idx)] = self.void_suits[p_idx]

        # --- Team scores normalised (2) — [my_score, opponent_score] ---
        scores_vec = torch.tensor(
            [
                self.team_scores[my_team] / 157.0,
                self.team_scores[1 - my_team] / 157.0,
            ]
        )

        # --- Trick winner history (9 + 9 = 18) ---
        # played_mask: 1 if trick t has been completed
        # winner_vec:  0 = my team won, 1 = opponent team won (0 for unplayed slots)
        played_mask = torch.zeros(9)
        winner_vec = torch.zeros(9)
        for t_idx, team_winner in enumerate(self.winner_idxs):
            played_mask[t_idx] = 1.0
            winner_vec[t_idx] = 0.0 if team_winner == my_team else 1.0

        # --- Schieben flag (1) ---
        schieben_vec = torch.tensor([1.0 if self.schieben else 0.0])

        return torch.cat(
            [
                hand_vec,  # 36
                trick_tensor.flatten(),  # 160
                hist_tensor.flatten(),  # 1440
                chooser_vec,  # 4
                trump_vec,  # 4
                void_relative.flatten(),  # 16
                scores_vec,  # 2
                played_mask,  # 9
                winner_vec,  # 9
                schieben_vec,  # 1
            ]
        )
