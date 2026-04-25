"""
gui/config_screen.py - Configuration screen for selecting agents and player names.
"""

import sys
from pathlib import Path
import pygame

# ─── Colors ───────────────────────────────────────────────────────────────────
BG = (22, 32, 52)
PANEL = (32, 46, 72)
TEXT = (220, 225, 235)
MUTED = (130, 140, 160)
ACCENT = (60, 120, 200)
GREEN = (50, 160, 80)
GREEN_H = (70, 190, 100)
RED_C = (170, 50, 50)
INPUT_BG = (42, 58, 88)
INPUT_ACTIVE = (55, 80, 125)
BORDER = (70, 90, 130)
DISABLED = (38, 50, 72)

AGENT_TYPES_P0 = [
    "Human",
    "Random",
    "Rule-Based",
    "PIMC",
    "DQN",
    "PPO",
    "Rainbow",
    "AlphaZero",
]
AGENT_TYPES_OTHER = [
    "Random",
    "Rule-Based",
    "PIMC",
    "DQN",
    "PPO",
    "Rainbow",
    "AlphaZero",
]
NEEDS_CKPT = {"DQN", "PPO", "Rainbow", "AlphaZero"}


def _default_name(p: int, agent: str) -> str:
    """Default player name = agent type (with '(You)' suffix for seat 0 Human)."""
    if p == 0 and agent == "Human":
        return "You"
    return agent


class _TextInput:
    def __init__(
        self,
        rect: pygame.Rect,
        font: pygame.font.Font,
        placeholder: str = "",
        initial: str = "",
    ):
        self.rect = rect
        self.font = font
        self.placeholder = placeholder
        self.text = initial
        self.active = False
        self._cursor = True
        self._t = 0

    def handle(self, event: pygame.event.Event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
        if event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif event.unicode and event.key not in (pygame.K_RETURN, pygame.K_ESCAPE):
                self.text += event.unicode

    def tick(self, dt: int):
        self._t += dt
        if self._t > 500:
            self._cursor = not self._cursor
            self._t = 0

    def draw(self, surf: pygame.Surface, enabled: bool = True):
        if not enabled:
            pygame.draw.rect(surf, DISABLED, self.rect, border_radius=4)
            lbl = self.font.render("N/A", True, (70, 80, 100))
            surf.blit(lbl, lbl.get_rect(midleft=(self.rect.x + 8, self.rect.centery)))
            return
        bg = INPUT_ACTIVE if self.active else INPUT_BG
        pygame.draw.rect(surf, bg, self.rect, border_radius=4)
        pygame.draw.rect(
            surf, ACCENT if self.active else BORDER, self.rect, 1, border_radius=4
        )
        display = self.text or self.placeholder
        color = TEXT if self.text else MUTED
        txt = self.font.render(display, True, color)
        clip = self.rect.inflate(-10, -4)
        surf.set_clip(clip)
        tx = self.rect.x + 6
        if txt.get_width() > clip.width:
            tx = self.rect.right - 6 - txt.get_width()
        surf.blit(txt, (tx, self.rect.y + (self.rect.height - txt.get_height()) // 2))
        surf.set_clip(None)
        if self.active and self._cursor:
            cx = min(tx + txt.get_width() + 1, self.rect.right - 4)
            pygame.draw.line(
                surf, TEXT, (cx, self.rect.y + 5), (cx, self.rect.bottom - 5)
            )


class ConfigScreen:
    """
    Pygame config screen.
    Returns list[(agent_name, ckpt_path|None, player_name)] on OK.
    """

    W, H = 1050, 640

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.W, self.H))
        pygame.display.set_caption("Jass – Configuration")
        self.clock = pygame.time.Clock()

        self.f_title = pygame.font.SysFont("Arial", 34, bold=True)
        self.f_sub = pygame.font.SysFont("Arial", 16)
        self.f_label = pygame.font.SysFont("Arial", 17)
        self.f_small = pygame.font.SysFont("Arial", 13)

        self._types_idx = [0, 0, 0, 0]
        self._name_customized = [False, False, False, False]

        # Row layout: y baseline per player row
        ROW_Y = [235, 315, 395, 475]

        # Name inputs — initialised to agent-type name
        self._name_inputs: list[_TextInput] = []
        for i, y in enumerate(ROW_Y):
            r = pygame.Rect(215, y - 13, 120, 28)
            init = _default_name(
                i, AGENT_TYPES_P0[0] if i == 0 else AGENT_TYPES_OTHER[0]
            )
            self._name_inputs.append(_TextInput(r, self.f_small, "Name…", initial=init))

        # Checkpoint inputs (right side)
        self._ckpt_inputs: list[_TextInput] = []
        for y in ROW_Y:
            r = pygame.Rect(560, y - 13, 450, 28)
            self._ckpt_inputs.append(
                _TextInput(r, self.f_small, "path/to/checkpoint.pt")
            )

        self._start_btn = pygame.Rect(self.W // 2 - 110, 555, 220, 48)
        self._err = ""
        self._ROW_Y = ROW_Y

    # ── helpers ──────────────────────────────────────────────────────────────

    def _types(self, p: int):
        return AGENT_TYPES_P0 if p == 0 else AGENT_TYPES_OTHER

    def _agent_name(self, p: int) -> str:
        return self._types(p)[self._types_idx[p] % len(self._types(p))]

    def _cycle(self, p: int, d: int):
        n = len(self._types(p))
        self._types_idx[p] = (self._types_idx[p] + d) % n
        # Auto-update name unless the user has manually customised it
        if not self._name_customized[p]:
            self._name_inputs[p].text = _default_name(p, self._agent_name(p))

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self) -> list[tuple[str, str | None, str]]:
        while True:
            dt = self.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                for i, inp in enumerate(self._name_inputs):
                    before = inp.text
                    inp.handle(event)
                    if inp.text != before:
                        self._name_customized[i] = True
                for inp in self._ckpt_inputs:
                    inp.handle(event)
                if event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = event.pos
                    for p, ry in enumerate(self._ROW_Y):
                        if pygame.Rect(355, ry - 13, 26, 28).collidepoint(mx, my):
                            self._cycle(p, -1)
                        if pygame.Rect(499, ry - 13, 26, 28).collidepoint(mx, my):
                            self._cycle(p, 1)
                    if self._start_btn.collidepoint(mx, my):
                        result = self._validate()
                        if result is not None:
                            return result
            for inp in self._name_inputs:
                inp.tick(dt)
            for inp in self._ckpt_inputs:
                inp.tick(dt)
            self._draw()

    def _validate(self) -> list[tuple[str, str | None, str]] | None:
        out = []
        for p in range(4):
            name = self._agent_name(p)
            ckpt = self._ckpt_inputs[p].text.strip() or None
            player_name = self._name_inputs[p].text.strip() or _default_name(
                p, self._agent_name(p)
            )
            if name in NEEDS_CKPT:
                if not ckpt:
                    self._err = f"Player {p} ({name}) needs a checkpoint path."
                    return None
                if not Path(ckpt).exists():
                    self._err = f"File not found: {ckpt}"
                    return None
            out.append((name, ckpt, player_name))
        self._err = ""
        return out

    # ── drawing ──────────────────────────────────────────────────────────────

    def _draw(self):
        self.screen.fill(BG)

        # Title
        t = self.f_title.render("Jass – Schieber", True, TEXT)
        self.screen.blit(t, t.get_rect(centerx=self.W // 2, y=50))
        s = self.f_sub.render(
            "Set a name and agent type for each seat, then click Start.", True, MUTED
        )
        self.screen.blit(s, s.get_rect(centerx=self.W // 2, y=98))

        # Team legend
        for lbl, col, x in [
            ("Team A: seats 0 & 2", GREEN, 220),
            ("Team B: seats 1 & 3", RED_C, 620),
        ]:
            sl = self.f_sub.render(lbl, True, col)
            self.screen.blit(sl, sl.get_rect(centerx=x, y=132))

        # Column headers
        pygame.draw.line(self.screen, BORDER, (80, 205), (self.W - 80, 205), 1)
        for lbl, cx in [
            ("Seat", 110),
            ("Name", 275),
            ("Agent", 430),
            ("Checkpoint", 785),
        ]:
            h = self.f_sub.render(lbl, True, MUTED)
            self.screen.blit(h, h.get_rect(centerx=cx, y=185))

        # Player rows
        mx, my = pygame.mouse.get_pos()
        for p, ry in enumerate(self._ROW_Y):
            team_col = GREEN if p % 2 == 0 else RED_C

            # Seat label
            plbl = f"Seat {p}" + (" (You)" if p == 0 else "")
            self.screen.blit(self.f_label.render(plbl, True, TEXT), (82, ry - 10))
            self.screen.blit(
                self.f_small.render(
                    "Team A" if p % 2 == 0 else "Team B", True, team_col
                ),
                (82, ry + 12),
            )

            # Name input
            self._name_inputs[p].draw(self.screen)

            # Agent selector: < [Name] >
            arrow_l = pygame.Rect(355, ry - 13, 26, 28)
            arrow_r = pygame.Rect(499, ry - 13, 26, 28)
            name_box = pygame.Rect(385, ry - 13, 110, 28)
            pygame.draw.rect(self.screen, PANEL, arrow_l, border_radius=4)
            pygame.draw.rect(self.screen, PANEL, arrow_r, border_radius=4)
            pygame.draw.rect(self.screen, ACCENT, name_box, border_radius=4)
            # Draw left triangle
            cx_l, cy_l = arrow_l.center
            pygame.draw.polygon(
                self.screen,
                TEXT,
                [(cx_l - 5, cy_l), (cx_l + 4, cy_l - 6), (cx_l + 4, cy_l + 6)],
            )
            # Draw right triangle
            cx_r, cy_r = arrow_r.center
            pygame.draw.polygon(
                self.screen,
                TEXT,
                [(cx_r + 5, cy_r), (cx_r - 4, cy_r - 6), (cx_r - 4, cy_r + 6)],
            )
            ns = self.f_label.render(self._agent_name(p), True, (255, 255, 255))
            self.screen.blit(ns, ns.get_rect(center=name_box.center))

            # Checkpoint input
            enabled = self._agent_name(p) in NEEDS_CKPT
            self._ckpt_inputs[p].draw(self.screen, enabled)

            pygame.draw.line(
                self.screen, (45, 58, 82), (80, ry + 40), (self.W - 80, ry + 40), 1
            )

        # Error
        if self._err:
            e = self.f_sub.render(self._err, True, (220, 80, 80))
            self.screen.blit(e, e.get_rect(centerx=self.W // 2, y=528))

        # Start button
        bc = GREEN_H if self._start_btn.collidepoint(mx, my) else GREEN
        pygame.draw.rect(self.screen, bc, self._start_btn, border_radius=8)
        bs = self.f_label.render("Start Game", True, (255, 255, 255))
        text_rect = bs.get_rect(center=self._start_btn.center)
        text_rect.x += 10  # shift text right to make room for triangle
        self.screen.blit(bs, text_rect)
        # Draw play triangle to the left of text
        tx = text_rect.left - 14
        ty = self._start_btn.centery
        pygame.draw.polygon(
            self.screen, (255, 255, 255), [(tx, ty - 7), (tx + 10, ty), (tx, ty + 7)]
        )

        pygame.display.flip()
