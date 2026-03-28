from enum import StrEnum, IntEnum
from dataclasses import dataclass


class Color(IntEnum):
    SPADE = 0
    HEART = 1
    CLUB = 2
    DIAMOND = 3


class Height(IntEnum):
    ACE = 0
    KING = 1
    QUEEN = 2
    JACK = 3
    TEN = 4
    NINE = 5
    EIGHT = 6
    SEVEN = 7
    SIX = 8


class Phase(StrEnum):
    TRUMP_0A = "trump_0a"
    TRUMP_0B = "trump_0b"
    CARD = "card"


SUIT_SYMBOLS = {0: "♠", 1: "♥", 2: "♣", 3: "♦"}
HEIGHT_LABELS = {
    0: "A",
    1: "K",
    2: "Q",
    3: "J",
    4: "10",
    5: "9",
    6: "8",
    7: "7",
    8: "6",
}


@dataclass(frozen=True)
class Card:
    height: Height
    color: Color

    def __repr__(self):
        # Returns something like "♥J" or "♠10"
        return f"{SUIT_SYMBOLS[self.color.value]}{HEIGHT_LABELS[self.height.value]}"


# Constants for Jass scoring
# Order: ACE, KING, QUEEN, JACK, TEN, NINE, EIGHT, SEVEN, SIX
SCORING_NORMAL = [11, 4, 3, 2, 10, 0, 0, 0, 0]
SCORING_TRUMP = [11, 4, 3, 20, 10, 14, 0, 0, 0]  # Jack=20, Nine=14
