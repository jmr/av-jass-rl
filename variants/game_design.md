# Game Design: Jass (Schieber Variant)

This document describes how the Jass environment is modelled for reinforcement learning — the episode structure, observation space, action spaces, reward function, and valid-move rules. The implementation lives in `jass/environment/env.py` and `jass/environment/engine.py`.

---

## Episode Structure

Each episode consists of three sequential phases:

```
Phase.TRUMP_0A  →  (optional) Phase.TRUMP_0B  →  Phase.CARD × 36 steps
```

| Phase | Who acts | Actions | Condition |
|---|---|---|---|
| `TRUMP_0A` | Trump chooser | 4 suits + SCHIEBEN | Always |
| `TRUMP_0B` | Chooser's partner | 4 suits only | Only if chooser played SCHIEBEN |
| `CARD` | Rotating winner | 36 cards (masked) | 36 times (9 tricks × 4 players) |

**Trump chooser assignment:**
- *Training* (`real_game=False`): random seat, so all four seats get equal exposure as the chooser.
- *Real game* (`real_game=True`): the holder of the 7 diamond leads trump selection, as per official Jass rules.

**Schieben rule:** the original chooser may pass (`SCHIEBEN`) to their partner, who must then pick a suit (no second pass). Critically, the *original* chooser still leads the first trick even after Schieben — this is what makes Schieben a strategic risk rather than a free pass.

---

## Observation Space

The observation dimension varies by phase because the relevant information differs:

| Phase | Dim | Contents |
|---|---|---|
| `TRUMP_0A` | 37 | `hand(36)` + `schieben_flag=0.0` |
| `TRUMP_0B` | 37 | `hand(36)` + `schieben_flag=1.0` |
| `CARD` | 1681 | Full game state (see below) |

Both trump phases share the same 37-dim layout so they can feed the same network head. The schieben flag is the only contextual difference: `0.0` means the chooser has a free choice; `1.0` means the partner was forced to pick because the original chooser was weak across all suits.

### Card-Phase State Vector (1681 dims)

All player indices are encoded **relative to the acting player**:

| Relative index | Meaning |
|---|---|
| 0 | Self |
| 1 | Left opponent |
| 2 | Teammate |
| 3 | Right opponent |

This relative encoding is what makes the same network weights work for any seat on any team without adaptation. When the network acts as seat 1, it still sees itself at relative index 0 and its teammate at relative index 2 — identical layout to training. Every feature that involves a player (trick history, void suits, trump chooser, scores, trick winners) uses this relative mapping, so the state is structurally identical regardless of which absolute seat the agent occupies.

Full layout:

| Section | Dims | Description |
|---|---|---|
| `hand_vec` | 36 | One-hot: cards currently in hand |
| `trick_tensor` | 160 | Current trick: 4 slots × (rel\_player(4) + card(36) = 40) |
| `hist_tensor` | 1440 | Completed tricks: 9 tricks × 4 slots × 40 |
| `chooser_vec` | 4 | One-hot: relative seat of the trump chooser |
| `trump_vec` | 4 | One-hot: trump suit (SPADE=0, HEART=1, CLUB=2, DIAMOND=3) |
| `void_relative` | 16 | $4 \times 4$ void-suit matrix, rows reordered by relative player |
| `scores_vec` | 2 | `[my_score / 157, opp_score / 157]` |
| `played_mask` | 9 | $1$ if trick $t$ has been completed, else $0$ |
| `winner_vec` | 9 | $0$ if my team won trick $t$, $1$ if opponent (0 for unplayed) |
| `schieben_vec` | 1 | $1$ if trump was determined via Schieben |
| **Total** | **1681** | |

#### Void-suit inference

`void_suits[p, c] = 1` is set automatically when player `p` neither follows the lead colour `c` nor plays trump. This is the only reliable inference that can be drawn from a card not being played — it tells us the player is void in that suit and can be exploited in future tricks.

---

## Action Spaces

| Phase | Size | Encoding |
|---|---|---|
| `TRUMP_0A` | 5 | Actions 0–3 map to `Color(int)` (SPADE/HEART/CLUB/DIAMOND); action 4 = SCHIEBEN |
| `TRUMP_0B` | 4 | Actions 0–3 only (no second pass) |
| `CARD` | 36 | Card index = `color × 9 + height`; invalid cards are **masked** (set to $-\infty$ before softmax/argmax) |

The action mask is returned in `info["action_mask"]` at every step and must be respected by the agent.

---

## Card Scoring

Cards are scored at trick resolution. Each card contributes its point value depending on whether the suit is trump.

**Height encoding** (`Height` enum): ACE=0, KING=1, QUEEN=2, JACK=3, TEN=4, NINE=5, EIGHT=6, SEVEN=7, SIX=8.

| Height | Normal pts | Trump pts |
|---|---|---|
| Ace | 11 | 11 |
| King | 4 | 4 |
| Queen | 3 | 3 |
| **Jack** | 2 | **20** |
| Ten | 10 | 10 |
| **Nine** | 0 | **14** |
| Eight | 0 | 0 |
| Seven | 0 | 0 |
| Six | 0 | 0 |


**Special bonuses applied at the last trick:**

$$\text{points}_{\text{last trick}} = \text{card points} + 5 + \begin{cases} 100 & \text{if one team won all 9 tricks (Match)} \\ 0 & \text{otherwise} \end{cases}$$

The maximum possible score in a single game is therefore $157 + 100 = 257$, but the normalisation constant 157 is the "normal game" ceiling (all tricks, no match bonus), which is what rewards are scaled by.

---

## Valid Move Rules

Rules are enforced in `engine.get_valid_moves()`:

**Case 1 — Trump is led:**
- Must follow trump, *except* when the only trump card in hand is the Jack (Buur), which may be withheld.
- If the player has no trump at all, any card is playable.

**Case 2 — Non-trump is led:**
1. If the player has cards of the lead colour, they *must* follow suit or trump.
2. If void in the lead colour:
   - If no trump cards in hand → any card is playable.
   - If trump cards are present → **under-trump restriction** applies: the player may not play a trump that is weaker than the highest trump already in the trick, *unless* all trump cards in hand are weaker (forced under-trump).

**Trick resolution priority:**
1. Trump beats non-trump unconditionally.
2. Among trump cards, higher strength wins (Jack=100, Nine=99, then $20 - \text{height.value}$).
3. Among non-trump cards following the lead colour, higher strength wins ($10 - \text{height.value}$).
4. Off-suit, non-trump cards never win.

---

## Reward Function

Rewards are always from **Team 0's perspective** (seats 0 and 2). Seats 1 and 3 never receive a reversed reward — this keeps the reward signal consistent across all seats in the self-play buffer and prevents the agent from having to learn two separate policies.

**Per-trick reward** (emitted after every 4th card step):

$$r_{\text{trick}} = \begin{cases} +\dfrac{\text{trick\_pts}}{157} & \text{Team 0 won the trick} \\[6pt] -\dfrac{\text{trick\_pts}}{157} & \text{Team 1 won the trick} \end{cases}$$

**Terminal bonus** (added to the last trick's reward):

$$r_{\text{terminal}} = \begin{cases} +0.5 & \text{team\_scores}[0] > \text{team\_scores}[1] \\ -0.5 & \text{otherwise} \end{cases}$$

**Trump steps:** reward is always $0.0$ immediately. The value of a trump choice depends entirely on how the tricks play out, so the reward is **retroactively patched** onto the stored trump transition once the episode terminates. See `DQNAgent.assign_trump_reward()` and `done=True` buffering in the training loops.

### Support bounds for C51 / Rainbow

The total reward an episode can accumulate determines the support $[v_{\min}, v_{\max}]$ for the C51 atom grid. Summing the worst-case trick rewards:

$$\sum_{t=1}^{9} r_t \in [-1, +1] \quad \text{(all trick points normalised to 157)}$$

Adding the terminal bonus:

$$v_{\min} = -1 - 0.5 = -1.5, \qquad v_{\max} = +1 + 0.5 = +1.5$$

These bounds are **analytically determined by the game rules**, not tunable hyperparameters, and are therefore excluded from the Optuna search space.

---

## Team Structure

Seats 0 and 2 form **Team 0**; seats 1 and 3 form **Team 1**. A player's teammate is always `(seat + 2) % 4` and their opponents are `(seat + 1) % 4` and `(seat + 3) % 4`. This modular structure is used throughout the state encoding (relative player indices) and the reward calculation.
