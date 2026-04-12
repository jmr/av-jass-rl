"""
jass/training/ppo_rollout.py — On-policy rollout collection for PPO.

RolloutCollector
    Manages N parallel JassEnvs and fills both the card and trump buffers.

    Key design choices
    ──────────────────
    Separate trump / card buffers
        Trump uses V_trump (149-dim critic) and card uses V_card (1789-dim
        critic).  These are two different network heads.  Mixing them in one
        buffer would cause GAE to bootstrap from V_trump into V_card (or vice
        versa), which is mathematically wrong.  Instead:
          - trump → TrumpRolloutBuffer (Monte-Carlo returns)
          - card  → CardRolloutBuffer  (GAE returns)

    Trump reward attribution
        The trump critic head produces a value estimate V_trump(s) at the
        moment of the trump decision.  The true return is only known at the
        end of the game (score_diff / 157).  We store reward=0.0 and patch all
        trump entries for an episode when the episode terminates.

    Trick-level card reward attribution
        JassEnv only returns a non-zero reward when the 4th card of a trick is
        played.  We track all card-buffer indices belonging to the current
        in-progress trick per env.  When the trick resolves we retroactively
        write the reward to all those entries — equal credit to every live
        player who contributed.

    Episode-boundary `done` flag (card buffer only)
        When an episode terminates, all card entries in the *final* trick
        receive done=True.  This zeroes out the V_{t+1} bootstrap in GAE for
        every transition in the last trick.

    Per-env rollout buffers
        Each env writes into its own buffer so GAE / Monte-Carlo is computed
        independently.  Episode boundaries from one env never affect advantage
        estimates of another.
"""

from collections import defaultdict

import torch
import torch.nn.functional as F

from jass.buffers.ppo_card import CardRolloutBuffer
from jass.buffers.ppo_trump import TrumpRolloutBuffer
from jass.constant import Phase
from jass.environment.env import JassEnv, SCHIEBEN
from jass.networks.actor_critic import ActorCritic

# Maximum total points in a Jass game — used to normalise rewards to [-1, 1].
_MAX_SCORE = 157.0


# ---------------------------------------------------------------------------
# Critic-observation builder
# ---------------------------------------------------------------------------


def build_critic_obs(env: JassEnv, phase: Phase) -> torch.Tensor:
    """
    Build the centralized critic observation.

    The critic sees more than the actor: it receives all 4 hands concatenated
    with the game state.  This privileged view (CTDE — Centralized Training,
    Decentralized Execution) lets the critic estimate value more accurately
    during training. At inference only the actor is used, so no information
    leaks to the deployed agent.

    trump: 4*hand(144) + chooser_onehot(4) + schieben_flag(1) = 149 dims
    card : 4*hand(144) + game_state_excl_hand(1645) = 1789 dims

    All inputs are encoded relative to the acting player (identical convention
    to the actor observation), so transitions from seat 0 and seat 2 share the
    same representation and train a single unified value function.
    """
    engine = env.engine
    current = env.current_player

    # Hands in relative order: self(0), left_opp(1), teammate(2), right_opp(3).
    # This mirrors the relative encoding used throughout get_state_for_choice(),
    # so the critic's hand block is always anchored to the acting player.
    all_hands = torch.cat(
        [engine.hand_to_tensor((current + r) % 4) for r in range(4)]
    )  # (144,)

    if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
        # The critic is always called for the acting player, so the chooser is
        # always "self" (relative index 0). The one-hot is kept for dimension
        # compatibility but is now a constant [1, 0, 0, 0].
        chooser_oh = F.one_hot(torch.tensor(0), 4).float()  # (4,)
        schieben_flag = torch.tensor([1.0 if phase == Phase.TRUMP_0B else 0.0])  # (1,)
        return torch.cat([all_hands, chooser_oh, schieben_flag])  # (149,)

    # Card phase: game state relative to the acting player — consistent with the
    # actor observation and with the relative hand ordering above.
    # Exclude the per-player hand (index 0:36) since all_hands already covers it.
    game_no_hand = engine.get_state_for_choice(current)[36:]  # (1645,)
    return torch.cat([all_hands, game_no_hand])  # (1789,)


# ---------------------------------------------------------------------------
# Rollout collector
# ---------------------------------------------------------------------------


class RolloutCollector:
    """
    Manages N parallel JassEnvs and fills both the card and trump buffers.

    Live network   → seats 0 and 2 (Team 0): stochastic actions, stored in rollout.
    Frozen network → seats 1 and 3 (Team 1): greedy actions, not stored.

    Trump transitions go into per_env_trump_rollouts[i] (one per env).
    Card  transitions go into per_env_card_rollouts[i]  (one per env).

    Call fill() to collect at least `rollout_steps` total live-player
    transitions.  Episode statistics accumulated since the last reset_stats()
    call are available via episode_stats().
    """

    def __init__(self, envs: list[JassEnv], device: torch.device):
        self.envs = envs
        self.device = device
        self.num_envs = len(envs)

        # Per-env state
        self._card_step: list[int] = [0] * self.num_envs
        self._did_schieb: list[bool] = [False] * self.num_envs

        # Indices into per_env_card_rollouts[i] for the current in-progress trick.
        # When the trick resolves we retroactively write the reward to all of them.
        self._pending_trick_idxs: list[list[int]] = [[] for _ in range(self.num_envs)]

        # Indices into per_env_trump_rollouts[i] for the current episode.
        # At episode end these entries are patched with the final score outcome.
        self._pending_trump_idxs: list[list[int]] = [[] for _ in range(self.num_envs)]

        # Episode-level accumulators (reset by reset_stats)
        self._ep_wins: list[float] = []
        self._ep_score_diffs: list[float] = []
        self._ep_team0_points: list[float] = []
        self._ep_schiebs: list[float] = []
        self._ep_trumps: list[int] = []

        # Per-env rollout buffers.  One card buffer and one trump buffer per env
        self.per_env_card_rollouts: list[CardRolloutBuffer] = [
            CardRolloutBuffer() for _ in range(self.num_envs)
        ]
        self.per_env_trump_rollouts: list[TrumpRolloutBuffer] = [
            TrumpRolloutBuffer() for _ in range(self.num_envs)
        ]

        # Initial reset
        self.obs_list: list[torch.Tensor] = [None] * self.num_envs  # type: ignore[list-item]
        self.info_list: list[dict] = [None] * self.num_envs  # type: ignore[list-item]
        for i, env in enumerate(self.envs):
            self.obs_list[i], self.info_list[i] = env.reset()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fill(
        self,
        net: ActorCritic,
        opponent_net: ActorCritic,
        rollout_steps: int,
    ) -> int:
        """
        Collect live-player transitions until `rollout_steps` total entries are
        stored across all per-env buffers (card + trump combined).

        Trump transitions are stored in per_env_trump_rollouts[i] with
        reward=0.0 and patched with score_diff / 157 at episode end.
        Card transitions are stored in per_env_card_rollouts[i] and receive
        trick rewards retroactively when each trick resolves.

        Returns the number of complete episodes finished during this fill.
        """
        newly_completed = 0

        # Clear per-env buffers and stale pending indices from the previous fill.
        for i in range(self.num_envs):
            self.per_env_card_rollouts[i].clear()
            self.per_env_trump_rollouts[i].clear()
            self._pending_trick_idxs[i].clear()
            self._pending_trump_idxs[i].clear()

        while True:
            # ----------------------------------------------------------
            # Determine who acts in each env this step
            # ----------------------------------------------------------
            # Group environments by which player must act and whether that
            # player belongs to the live (Team 0) or frozen (Team 1) network.
            # Grouping by phase lets us batch-forward each head once per step.
            live_by_phase: dict[Phase, list[int]] = defaultdict(list)
            frozen_by_phase: dict[Phase, list[int]] = defaultdict(list)

            for i in range(self.num_envs):
                phase = self.info_list[i]["phase"]
                is_live = self.info_list[i]["current_player"] % 2 == 0  # seats 0, 2
                (live_by_phase if is_live else frozen_by_phase)[phase].append(i)

            # Store all the actions chosen by the networks
            actions: list[int | None] = [None] * self.num_envs

            # ----------------------------------------------------------
            # Live players — stochastic, stored in rollout
            # ----------------------------------------------------------
            net.eval()
            with torch.no_grad():
                for phase, idxs in live_by_phase.items():
                    obs_b = torch.stack([self.obs_list[j] for j in idxs]).to(
                        self.device
                    )
                    masks_b = torch.stack(
                        [self.info_list[j]["action_mask"] for j in idxs]
                    ).to(self.device)
                    cobs_b = torch.stack(
                        [build_critic_obs(self.envs[j], phase) for j in idxs]
                    ).to(self.device)

                    acts, lps, _, vals = net.act(obs_b, phase, masks_b, cobs_b)

                    for k, j in enumerate(idxs):
                        actions[j] = acts[k].item()

                        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
                            # Trump transition → trump buffer (reward patched at episode end)
                            buf = self.per_env_trump_rollouts[j]
                            buf.obs.append(self.obs_list[j].cpu())
                            buf.critic_obs.append(cobs_b[k].cpu())
                            buf.actions.append(actions[j])
                            buf.log_probs.append(lps[k].item())
                            buf.values.append(vals[k].item())
                            buf.rewards.append(0.0)  # patched at episode end
                            buf.masks.append(masks_b[k].cpu())

                            # Remember this index so we can patch the reward at episode end.
                            entry_idx = len(buf) - 1
                            self._pending_trump_idxs[j].append(entry_idx)

                        else:
                            # Card transition → card buffer (reward patched when trick resolves)
                            buf = self.per_env_card_rollouts[j]
                            buf.obs.append(self.obs_list[j].cpu())
                            buf.critic_obs.append(cobs_b[k].cpu())
                            buf.actions.append(actions[j])
                            buf.log_probs.append(lps[k].item())
                            buf.rewards.append(0.0)  # patched when trick resolves
                            buf.dones.append(False)  # patched on episode end
                            buf.values.append(vals[k].item())
                            buf.masks.append(masks_b[k].cpu())

                            # Track card entries so we can retroactively write the trick reward.
                            entry_idx = len(buf) - 1
                            self._pending_trick_idxs[j].append(entry_idx)

            # ----------------------------------------------------------
            # Frozen opponents — greedy, not stored
            # ----------------------------------------------------------
            with torch.no_grad():
                for phase, idxs in frozen_by_phase.items():
                    obs_b = torch.stack([self.obs_list[j] for j in idxs]).to(
                        self.device
                    )
                    masks_b = torch.stack(
                        [self.info_list[j]["action_mask"] for j in idxs]
                    ).to(self.device)
                    logits = opponent_net.actor_logits(obs_b, phase)
                    logits = logits.masked_fill(~masks_b.bool(), float("-inf"))
                    for k, j in enumerate(idxs):
                        actions[j] = logits[k].argmax().item()

            # ----------------------------------------------------------
            # Step every env
            # ----------------------------------------------------------
            for i in range(self.num_envs):
                phase = self.info_list[i]["phase"]
                current = self.info_list[i]["current_player"]
                is_live = current % 2 == 0
                action = actions[i]

                if is_live and phase == Phase.TRUMP_0A and action == SCHIEBEN:
                    self._did_schieb[i] = True

                obs, reward, terminated, _, info = self.envs[i].step(action)

                if phase == Phase.CARD:
                    self._card_step[i] += 1
                    # A trick completes every 4 card steps, or at game end.
                    trick_done = (self._card_step[i] % 4 == 0) or terminated

                    if trick_done:
                        # Retroactively write this trick's reward to all live
                        # players who contributed to it (trick-attribution).
                        card_buf = self.per_env_card_rollouts[i]
                        for idx in self._pending_trick_idxs[i]:
                            card_buf.update_reward(idx, reward)
                            if terminated:
                                # Terminal flag on the last trick's entries so
                                # GAE correctly zeroes out the next-step bootstrap.
                                card_buf.set_done(idx)
                        self._pending_trick_idxs[i].clear()

                if terminated:
                    scores = self.envs[i].engine.team_scores
                    score_diff = scores[0] - scores[1]
                    self._ep_wins.append(1.0 if score_diff > 0 else 0.0)
                    self._ep_score_diffs.append(float(score_diff))
                    self._ep_team0_points.append(float(scores[0]))
                    self._ep_schiebs.append(1.0 if self._did_schieb[i] else 0.0)
                    self._ep_trumps.append(int(self.envs[i].engine.trump))

                    # Patch trump entries from this episode with the final outcome.
                    # Normalise to [-1, 1] so the scale matches the card rewards.
                    trump_reward = score_diff / _MAX_SCORE
                    trump_buf = self.per_env_trump_rollouts[i]
                    for idx in self._pending_trump_idxs[i]:
                        trump_buf.update_reward(idx, trump_reward)
                    self._pending_trump_idxs[i].clear()

                    # Reset per-env bookkeeping for the next episode
                    self._card_step[i] = 0
                    self._did_schieb[i] = False
                    self._pending_trick_idxs[i] = []

                    obs, info = self.envs[i].reset()
                    newly_completed += 1

                self.obs_list[i] = obs
                self.info_list[i] = info

            total = sum(len(b) for b in self.per_env_card_rollouts) + sum(
                len(b) for b in self.per_env_trump_rollouts
            )
            if total >= rollout_steps:
                break

        return newly_completed

    # ------------------------------------------------------------------
    # Bootstrap values for GAE (card only)
    # ------------------------------------------------------------------

    def last_card_values(self, net: ActorCritic) -> list[float]:
        """
        V_card(s) for every env's current state — one bootstrap value per env.

        Used to bootstrap GAE for the card buffer when the rollout ends
        mid-episode.  Envs currently in a trump phase have no pending card
        transitions (the game hasn't started card play yet), so we return 0.0
        for them — their card buffer is empty and the value won't be used.

        Envs are grouped by phase and forwarded in one batch per phase.
        """
        vals: list[float] = [0.0] * self.num_envs
        net.eval()
        with torch.no_grad():
            # Only query card-phase envs; trump-phase envs get 0.0.
            card_idxs = [
                i
                for i in range(self.num_envs)
                if self.info_list[i]["phase"] == Phase.CARD
            ]
            if not card_idxs:
                return vals

            obs_b = torch.stack([self.obs_list[j] for j in card_idxs]).to(self.device)
            masks_b = torch.stack(
                [self.info_list[j]["action_mask"] for j in card_idxs]
            ).to(self.device)
            cobs_b = torch.stack(
                [build_critic_obs(self.envs[j], Phase.CARD) for j in card_idxs]
            ).to(self.device)
            _, _, _, v = net.act(obs_b, Phase.CARD, masks_b, cobs_b)
            for k, j in enumerate(card_idxs):
                vals[j] = v[k].item()
        return vals

    # ------------------------------------------------------------------
    # Episode statistics
    # ------------------------------------------------------------------

    def episode_stats(self) -> dict:
        """Returns aggregated stats since the last reset_stats() call."""
        n = len(self._ep_wins)
        if n == 0:
            return {}
        stats: dict = {
            "win_rate": sum(self._ep_wins) / n,
            "avg_score_diff": sum(self._ep_score_diffs) / n,
            "avg_team0_points": sum(self._ep_team0_points) / n,
            "schieben_rate": sum(self._ep_schiebs) / n,
        }
        for suit in range(4):
            stats[f"trump_rate_{suit}"] = self._ep_trumps.count(suit) / n
        return stats

    def reset_stats(self):
        self._ep_wins.clear()
        self._ep_score_diffs.clear()
        self._ep_team0_points.clear()
        self._ep_schiebs.clear()
        self._ep_trumps.clear()
