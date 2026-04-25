"""
env.py — JassEnv: Gymnasium wrapper around JassEngine.

This is the backbone shared by all RL approaches (DQN, PPO, MCTS, AlphaZero).
Every training loop and search algorithm interacts with the game exclusively through
this interface; the raw JassEngine is never touched directly during training.
"""

import random
import gymnasium as gym
import torch

from jass.constant import Color, Card, Height, Phase
from jass.environment.engine import JassEngine

# ---------------------------------------------------------------------------
# Trump action constants (phase 0a)
# ---------------------------------------------------------------------------
# Actions 0-3 map directly to Color(int): SPADE=0, HEART=1, CLUB=2, DIAMOND=3.
# Action 4 is Schieben (pass to partner); only available to the initial chooser.
SCHIEBEN = 4


class JassEnv(gym.Env):
    """
    Gymnasium environment for the Swiss card game Jass (Schieber variant).

    Episode structure — 3 phases in order:
    ┌──────────────────┬──────────────────────────────────────────────────────┐
    │ Phase.TRUMP_0A   │ Trump chooser selects from 5 actions: 4 suits + SCH. │
    │ Phase.TRUMP_0B   │ Partner selects from 4 suits (only if chooser SCH'd).│
    │ Phase.CARD       │ 36 card-play steps; invalid cards masked out.         │
    └──────────────────┴──────────────────────────────────────────────────────┘

    Observation dimensions (varies by phase):
        Phase.TRUMP_0A : 36   = hand(36)
        Phase.TRUMP_0B : 37   = hand(36) + schieben_flag(1)
        Phase.CARD     : 1681 = engine.get_state_for_choice()

    Action spaces:
        Phase.TRUMP_0A : 5  actions  (SPADE, HEART, CLUB, DIAMOND, SCHIEBEN)
        Phase.TRUMP_0B : 4  actions  (SPADE, HEART, CLUB, DIAMOND — no second Schieben)
        Phase.CARD     : 36 actions  (card index 0-35; invalid ones are masked)

    Reward signal — always from Team 0's perspective (seats 0 and 2):
        Per trick  : +trick_pts/157  if Team 0 won the trick
                     -trick_pts/157  if Team 1 won the trick
        Terminal   : +0.5 if team_scores[0] > team_scores[1], else -0.5
        Trump steps: 0.0 immediately. The reward for trump selection is entirely delayed until the card-play phase,
                        because the value of a trump choice depends on how the tricks actually play out.
    The `info` dict returned by reset() and step() always contains:
        "phase"          : Phase — Phase.TRUMP_0A | Phase.TRUMP_0B | Phase.CARD
        "action_mask"    : torch.Tensor — 1 where action is valid, 0 elsewhere
        "current_player" : int  — absolute seat index of the player to act next
    """

    def __init__(self):
        super().__init__()
        self.engine = JassEngine()

        # These are all set properly in reset();
        self.phase: Phase = Phase.TRUMP_0A
        self.trump_chooser: int = (
            0  # seat of the *original* chooser; fixed for the episode
        )
        self.first_player: int = (
            0  # same as trump_chooser; always leads the first trick
        )
        self.current_player: int = 0  # seat that must act on the next step()

    # ---------------------------------------------------------------------------
    # Core gym interface
    # ---------------------------------------------------------------------------

    def reset(self, real_game: bool = False, starting_player: int | None = None):
        """
        Start a new episode.

        Args:
            real_game       : If False (training default), the trump chooser is assigned
                              randomly so every seat gets equal exposure as chooser.
                              If True, the holder of the 7 of diamonds leads trump
                              selection as per official Jass rules.
            starting_player : If given, override the trump chooser with this seat index.
                              Takes precedence over real_game.

        Returns:
            obs  : 36-dim trump_0a observation for the initial chooser.
            info : Standard info dict (see class docstring).
        """

        self.engine.reset()
        self.engine.distribute_cards()

        self.phase = Phase.TRUMP_0A
        if starting_player is not None:
            self.trump_chooser = starting_player
        else:
            self.trump_chooser = self._find_trump_chooser(real_game)
        # first_player stays the original chooser even when Schieben occurs —
        # the person who passed still leads the first trick.
        self.first_player = self.trump_chooser
        self.current_player = self.trump_chooser

        obs = self._obs_trump_0a(self.current_player)
        mask = torch.ones(5)  # all 5 trump actions are always valid in phase 0a
        return obs, self._info(Phase.TRUMP_0A, mask)

    def step(self, action: int):
        """
        Advance the environment by one decision.

        Args:
            action : Integer action. Valid range depends on the current phase
                     (see class docstring). Illegal actions are not checked here —
                     the caller is responsible for respecting the action_mask.

        Returns:
            obs        : Next observation for the player who must act next.
            reward     : Float reward from Team 0's perspective.
            terminated : True when all 9 tricks have been played.
            truncated  : Always False (no step-count limit), make the environment compliant with Gymnasium API.
            info       : Standard info dict (see class docstring).
        """
        if self.phase == Phase.TRUMP_0A:
            return self._step_trump_0a(action)
        if self.phase == Phase.TRUMP_0B:
            return self._step_trump_0b(action)
        return self._step_card(action)

    # ---------------------------------------------------------------------------
    # Phase handlers
    # ---------------------------------------------------------------------------

    def _step_trump_0a(self, action: int):
        """Initial trump selection by the designated chooser."""
        if action == SCHIEBEN:
            # Chooser passes to their partner
            self.phase = Phase.TRUMP_0B
            partner = (self.trump_chooser + 2) % 4
            self.current_player = partner

            obs = self._obs_trump_0b(partner)
            mask = torch.ones(5)
            mask[4] = 0  # 4 suits only; a second Schieben is not allowed
            return obs, 0.0, False, False, self._info(Phase.TRUMP_0B, mask)

        # Chooser commits to a suit
        self._commit_trump(Color(action), schieben=False)
        obs = self._obs_card(self.current_player)
        mask = self.engine.get_valid_move_mask(self.current_player)
        return obs, 0.0, False, False, self._info(Phase.CARD, mask)

    def _step_trump_0b(self, action: int):
        """Forced trump selection by the partner after Schieben. No pass option."""
        self._commit_trump(Color(action), schieben=True)
        obs = self._obs_card(self.current_player)
        mask = self.engine.get_valid_move_mask(self.current_player)
        return obs, 0.0, False, False, self._info(Phase.CARD, mask)

    def _step_card(self, action: int):
        """
        Single card-play step.

        Reward is computed at the trick level (every 4 steps), not per card,
        because individual cards have no point value outside of the trick context.
        The trick-level reward is shaped (normalised by 157, the max game score)
        so values stay in a consistent range across the episode regardless of which
        tricks happen to be high-value.

        It is assumed that we are only playing for Team 0 (seats 0 and 2),
        so rewards are positive when Team 0 wins the trick and negative when Team 1 wins.
        This keeps the reward signal consistent across all seats, which is important for learning.
        If we were to flip the reward for seats 1 and 3, the agent would have to learn two separate policies
        for "play as Team 0" and "play as Team 1", which would be less efficient and could lead to worse
        performance when training data from different seats gets mixed together.
        """
        card = self.engine.idx_to_card(action)
        self.engine.play_card(self.current_player, card)
        reward = 0.0
        terminated = False

        if len(self.engine.current_trick) == 4:
            # engine.resolve_trick() updates team_scores in place and clears current_trick.
            scores_before = list(self.engine.team_scores)
            winner_idx = self.engine.resolve_trick()  # returns player index (0-3)
            team_winner = winner_idx % 2  # 0 = Team 0, 1 = Team 1
            trick_pts = (
                self.engine.team_scores[team_winner] - scores_before[team_winner]
            )
            reward = trick_pts / 157.0 if team_winner == 0 else -trick_pts / 157.0

            # The trick winner leads the next trick
            self.current_player = winner_idx

            if len(self.engine.history) == 9:
                # All 9 tricks done — add win/loss terminal bonus.
                # The 0.5 magnitude matches the scale of a single high-value trick
                # (~14 pts / 157 ≈ 0.09) so it is meaningful without dominating.
                terminated = True
                reward += (
                    0.5
                    if self.engine.team_scores[0] > self.engine.team_scores[1]
                    else -0.5
                )
        else:
            # Mid-trick: play passes clockwise to the next seat.
            self.current_player = self.engine.current_player

        if terminated:
            # Gym requires an observation even at terminal states; zeros are fine
            # because training loops check `terminated` before consuming the obs.
            obs = torch.zeros(1681)
            mask = torch.zeros(36)
        else:
            obs = self._obs_card(self.current_player)
            mask = self.engine.get_valid_move_mask(self.current_player)

        return obs, reward, terminated, False, self._info(Phase.CARD, mask)

    # ---------------------------------------------------------------------------
    # Observations
    # ---------------------------------------------------------------------------

    def _obs_trump_0a(self, player_idx: int) -> torch.Tensor:
        """
        37-dim observation for the initial trump chooser.

        hand(36) + schieben_flag(1) = 0.0 (free choice — SCHIEBEN is available).
        Matches _obs_trump_0b layout so both phases feed the same network head.
        """
        hand = self.engine.hand_to_tensor(player_idx)  # (36,)
        flag = torch.tensor([0.0])  # (1,) — free choice marker
        return torch.cat([hand, flag])

    def _obs_trump_0b(self, player_idx: int) -> torch.Tensor:
        """
        37-dim observation for the partner acting after Schieben.

        The schieben_flag (1.0) is the only extra context that genuinely changes
        the decision: it tells the network that the original chooser was weak across
        all suits, which shifts which trump colour is safest to commit to.
        """
        hand = self.engine.hand_to_tensor(player_idx)  # (36,)
        flag = torch.tensor([1.0])  # (1,) — forced-choice marker
        return torch.cat([hand, flag])

    def _obs_card(self, player_idx: int) -> torch.Tensor:
        """
        1681-dim observation for card play.
        Delegates entirely to engine.get_state_for_choice(), which encodes the full
        observable game state from player_idx's perspective (see engine.py for layout).
        """
        return self.engine.get_state_for_choice(player_idx)

    # ---------------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------------

    def _commit_trump(self, trump: Color, schieben: bool):
        """
        Finalise trump selection and transition to the card-play phase.

        first_player is always the original trump_chooser, even when Schieben
        occurred and a different player (the partner) picked the suit. This is the
        official Jass rule: the person who pushed is still first to play, which is
        what makes Schieben a strategic risk rather than a costless pass.

        trump_chooser is self.current_player — the player who actually commits to
        the suit.  In phase 0A this equals self.trump_chooser (original chooser).
        In phase 0B it is the partner ((trump_chooser + 2) % 4).
        """
        self.engine.set_trump(
            trump,
            first_player=self.first_player,
            trump_chooser=self.current_player,
            schieben=schieben,
        )
        self.current_player = self.first_player
        self.phase = Phase.CARD

    def _find_trump_chooser(self, real_game: bool) -> int:
        """
        Determine which seat selects trump at the start of the episode.

        Training (real_game=False): random seat.
            All 4 seats must be equally trained as trump chooser, otherwise the
            agent will be systematically worse when placed in non-default seats
            during self-play or evaluation.

        Real game (real_game=True): holder of the 7 of diamonds
            If Schieben occurs, the *partner* of seat p is (p + 2) % 4.
            Counter-clockwise fallback order would be (p + 3) % 4, but that
            logic belongs in the tournament runner, not in this env.
        """
        if not real_game:
            # Keep the random for training so that we can experiment with different position, i.e.
            # even when we don't choose the trump, we must learn how to play.
            return random.randint(0, 3)

        seven_of_diamonds = Card(Height.SEVEN, Color.DIAMOND)
        for p in range(4):
            if seven_of_diamonds in self.engine.hands[p]:
                return p

    def _info(self, phase: Phase, mask: torch.Tensor) -> dict:
        """Convenience helper to build the standard info dict."""
        return {
            "phase": phase,
            "action_mask": mask,
            "current_player": self.current_player,
        }
