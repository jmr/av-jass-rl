from jass.environment.engine import JassEngine, Color
from jass.constant import SUIT_SYMBOLS


def play_game():
    engine = JassEngine()
    engine.distribute_cards()

    print("\n" + "=" * 50)
    print("      JASS ENGINE: HUMAN INTERACTIVE MODE      ")
    print("=" * 50)

    t_val = int(input("Choose Trump (0:♠, 1:♥, 2:♣, 3:♦): "))
    engine.trump = Color(t_val)

    current_player = 0
    for t_idx in range(9):
        print(f"\n>>> TRICK {t_idx + 1}/9 | Trump: {SUIT_SYMBOLS[engine.trump.value]}")

        for _ in range(4):
            # Clean Table View
            table_view = " | ".join([f"P{p}: {c}" for p, c in engine.current_trick])
            print(f"\nCards on table: [{table_view if table_view else 'Empty'}]")

            hand = engine.hands[current_player]
            valid_moves = engine.get_valid_moves(current_player)

            # --- Aligned HUD ---
            col_w = 9
            idx_row = "INDEX: " + " | ".join(
                [f"{i:^{col_w}}" for i in range(len(hand))]
            )
            hand_row = "HAND:  " + " | ".join([f"{str(c):^{col_w}}" for c in hand])
            mask_row = "MASK:  " + " | ".join(
                [
                    f"{('VALID' if c in valid_moves else 'INVALID'):^{col_w}}"
                    for c in hand
                ]
            )

            print(f"\nPlayer {current_player}'s turn:")
            print(idx_row)
            print(hand_row)
            print(mask_row)

            choice = -1
            while choice < 0 or choice >= len(hand) or hand[choice] not in valid_moves:
                try:
                    choice = int(input(f"Choose card index (0-{len(hand) - 1}): "))
                except:  # noqa: E722
                    continue

            engine.current_trick.append((current_player, hand.pop(choice)))
            current_player = (current_player + 1) % 4

        winner = engine.resolve_trick()
        print(f"\n*** Trick Winner: Player {winner} ***")
        print(
            f"Scores: Team 0 [P0/P2]: {engine.team_scores[0]} | Team 1 [P1/P3]: {engine.team_scores[1]}"
        )
        current_player = winner

    print("\n" + "=" * 50)
    print("FINAL GAME SUMMARY")
    print(f"Team 0 (P0 & P2): {engine.team_scores[0]} pts")
    print(f"Team 1 (P1 & P3): {engine.team_scores[1]} pts")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    play_game()
