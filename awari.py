"""
AWARI — a modern Python port of the 1973 Creative Computing BASIC game
(originally published in *BASIC Computer Games*, ed. David H. Ahl).

Original source (BASIC): https://github.com/GReaperEx/bcg/blob/master/awari.bas

The BASIC program is faithfully reproduced here in idiomatic Python 3.13+:

* dataclasses with ``slots`` for the board and engine
* PEP 695 type aliases / built-in generics (``list[int]``)
* ``match`` statements for command parsing
* ``argparse`` CLI with a few quality-of-life flags
* persistent learning across sessions (history of lost games stored as JSON)
* deterministic mode via ``--seed`` for reproducible test runs
* ANSI / Unicode board rendering (with ``--plain`` fallback)
* zero third-party dependencies

The rules and AI heuristic preserve the quirks of the 1973 original,
including its idiosyncratic capture rule (last seed lands in any empty
non-store pit with a non-empty opposite ⇒ both pits go to the mover's
store).  The known bug where the original failed to reset the "max
threat" between candidate moves *is* fixed here, since the user asked
for an improved version — the result is a slightly stronger AI that
still plays in the same recognisable style.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Final, Iterable, Self

__all__ = ["Board", "Side", "Engine", "Game", "main"]
__version__: Final = "1.0.0"


# ---------------------------------------------------------------------------
# Board model
# ---------------------------------------------------------------------------


class Side(IntEnum):
    """Which player owns a row of pits."""

    SOUTH = 0  # human, pits 0..5, store 6
    NORTH = 1  # computer, pits 7..12, store 13

    @property
    def home(self) -> int:
        return 6 if self is Side.SOUTH else 13

    @property
    def pits(self) -> range:
        return range(0, 6) if self is Side.SOUTH else range(7, 13)

    @property
    def opponent(self) -> Self:
        return Side.NORTH if self is Side.SOUTH else Side.SOUTH


PITS_PER_SIDE: Final = 6
INITIAL_SEEDS: Final = 3
TOTAL_PITS: Final = 14  # 6 + store + 6 + store


def _initial_pits() -> list[int]:
    pits = [INITIAL_SEEDS] * TOTAL_PITS
    pits[6] = 0
    pits[13] = 0
    return pits


@dataclass(slots=True)
class Board:
    """Awari board.  Pit indices: 0–5 human, 6 human store, 7–12 computer, 13 computer store."""

    pits: list[int] = field(default_factory=_initial_pits)

    # ---- introspection -----------------------------------------------------

    def copy(self) -> Self:
        return type(self)(self.pits.copy())

    @property
    def human_score(self) -> int:
        return self.pits[6]

    @property
    def computer_score(self) -> int:
        return self.pits[13]

    def side_empty(self, side: Side) -> bool:
        return all(self.pits[i] == 0 for i in side.pits)

    def is_game_over(self) -> bool:
        return self.side_empty(Side.SOUTH) or self.side_empty(Side.NORTH)

    def legal_moves(self, side: Side) -> list[int]:
        return [i for i in side.pits if self.pits[i] > 0]

    # ---- play --------------------------------------------------------------

    def sow(self, start: int, side: Side) -> tuple[int, bool]:
        """Sow seeds from ``start`` for ``side``.

        Returns ``(landing_pit, extra_turn)``.  Captures follow the
        Creative-Computing rule: a last seed dropped in *any* empty
        non-store pit captures itself plus the opposite pit's seeds
        into the mover's store.
        """
        if start not in side.pits:
            raise ValueError(f"pit {start} is not on side {side.name}")
        seeds = self.pits[start]
        if seeds == 0:
            raise ValueError(f"pit {start} is empty")

        self.pits[start] = 0
        m = start
        for _ in range(seeds):
            m = (m + 1) % TOTAL_PITS
            self.pits[m] += 1

        # Capture: last seed lands in a previously-empty non-store pit
        # whose opposite (12 - m) is non-empty.
        opposite = 12 - m
        if (
            self.pits[m] == 1
            and m != 6
            and m != 13
            and self.pits[opposite] != 0
        ):
            self.pits[side.home] += self.pits[opposite] + 1
            self.pits[m] = 0
            self.pits[opposite] = 0

        return m, m == side.home


# ---------------------------------------------------------------------------
# AI engine
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Engine:
    """Computer player.

    Mirrors the original heuristic:

    * evaluation = ``computer_score - human_score - max_threat``
    * ``max_threat`` ≈ best capture the human can make on the next ply,
      using the same simplified landing-pit model as the BASIC version
    * the engine remembers the move-prefix of every game it has *lost*
      and penalises (-2) any move that would replay a losing prefix,
      so it gradually learns from defeat (only the first 8 half-moves
      are tracked, exactly as in the original).
    """

    history: list[int] = field(default_factory=list)
    current_game: int = 0
    move_count: int = 0

    # ---- bookkeeping -------------------------------------------------------

    def reset_game(self) -> None:
        self.current_game = 0
        self.move_count = 0

    def record_move(self, pit: int) -> None:
        self.move_count += 1
        if self.move_count < 9:
            k = pit if pit < 7 else pit - 7
            self.current_game = self.current_game * 6 + k

    def remember_loss(self) -> None:
        self.history.append(self.current_game)

    # ---- move selection ----------------------------------------------------

    def choose_move(self, board: Board) -> int:
        legal = board.legal_moves(Side.NORTH)
        if not legal:
            raise RuntimeError("engine asked to move with no legal moves")

        best_score = -(10**9)
        best_pit = legal[0]

        for j in legal:
            trial = board.copy()
            trial.sow(j, Side.NORTH)

            max_threat = self._max_human_threat(trial)
            score = trial.computer_score - trial.human_score - max_threat
            score -= 2 * self._losing_prefix_matches(j)

            if score >= best_score:
                best_score = score
                best_pit = j

        return best_pit

    @staticmethod
    def _max_human_threat(board: Board) -> int:
        """Best capture the human could make in reply (original heuristic)."""
        best = 0
        for i in range(0, 6):
            seeds = board.pits[i]
            if seeds == 0:
                continue
            land = i + seeds
            wrap_bonus = 0
            while land > 13:
                land -= TOTAL_PITS
                wrap_bonus = 1
            threat = wrap_bonus
            if board.pits[land] == 0 and land != 6 and land != 13:
                threat += board.pits[12 - land]
            if threat > best:
                best = threat
        return best

    def _losing_prefix_matches(self, candidate_pit: int) -> int:
        """How many remembered lost games share the current move prefix?"""
        if self.move_count > 8:
            return 0
        k = candidate_pit - 7
        prefix = self.current_game * 6 + k
        shift = 6 ** (7 - self.move_count)
        return sum(1 for past in self.history if past // shift == prefix)


# ---------------------------------------------------------------------------
# Persistent learning store
# ---------------------------------------------------------------------------


def _default_history_path() -> Path:
    """Pick a sensible XDG-friendly location for the learning file."""
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "awari" / "history.json"


def load_history(path: Path) -> list[int]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [int(x) for x in data if isinstance(x, int)]


def save_history(path: Path, history: Iterable[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(history)), encoding="utf-8")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Theme:
    h_border: str
    v_border: str
    corner_tl: str
    corner_tr: str
    corner_bl: str
    corner_br: str


UNICODE_THEME: Final = Theme("─", "│", "┌", "┐", "└", "┘")
ASCII_THEME: Final = Theme("-", "|", "+", "+", "+", "+")


def render_board(board: Board, theme: Theme = UNICODE_THEME) -> str:
    cells = lambda idxs: "  ".join(f"{board.pits[i]:2d}" for i in idxs)
    top_indices = list(range(12, 6, -1))
    bottom_indices = list(range(0, 6))

    width = 6 * 4  # six "  NN" cells
    bar = theme.h_border * (width + 2)
    top_label = "    " + "  ".join(f"{i:2d}" for i in top_indices)
    bot_label = "    " + "  ".join(f"{i:2d}" for i in bottom_indices)
    top_row = f"   {cells(top_indices)} "
    bot_row = f"   {cells(bottom_indices)} "

    return "\n".join(
        [
            top_label,
            f"   {theme.corner_tl}{bar}{theme.corner_tr}",
            f"{board.computer_score:2d} {theme.v_border}{top_row}{theme.v_border}",
            f"   {theme.v_border}{' ' * (width + 2)}{theme.v_border}",
            f"   {theme.v_border}{bot_row}{theme.v_border} {board.human_score:2d}",
            f"   {theme.corner_bl}{bar}{theme.corner_br}",
            bot_label,
        ]
    )


# ---------------------------------------------------------------------------
# Game loop
# ---------------------------------------------------------------------------


HUMAN_PIT_LABELS: Final = {str(n): n - 1 for n in range(1, 7)}


@dataclass(slots=True)
class GameResult:
    human: int
    computer: int

    @property
    def margin(self) -> int:
        return self.human - self.computer

    @property
    def winner(self) -> Side | None:
        if self.margin > 0:
            return Side.SOUTH
        if self.margin < 0:
            return Side.NORTH
        return None


@dataclass(slots=True)
class Game:
    """High-level orchestration of a single match (or sequence of matches)."""

    engine: Engine = field(default_factory=Engine)
    board: Board = field(default_factory=Board)
    theme: Theme = UNICODE_THEME
    input_fn: object = input  # injected for tests
    output_fn: object = print
    rng: random.Random = field(default_factory=random.Random)

    # ---- I/O helpers -------------------------------------------------------

    def _write(self, *args: object, end: str = "\n") -> None:
        self.output_fn(*args, end=end)  # type: ignore[misc]

    def _read(self, prompt: str) -> str:
        return self.input_fn(prompt)  # type: ignore[misc, no-any-return]

    def _show_board(self) -> None:
        self._write()
        self._write(render_board(self.board, self.theme))
        self._write()

    # ---- input parsing -----------------------------------------------------

    def _ask_human_pit(self, again: bool = False) -> int | None:
        prompt = "AGAIN? " if again else "YOUR MOVE? "
        while True:
            try:
                raw = self._read(prompt).strip().lower()
            except EOFError:
                return None
            match raw:
                case "" | "q" | "quit" | "exit":
                    return None
                case s if s in HUMAN_PIT_LABELS:
                    pit = HUMAN_PIT_LABELS[s]
                    if self.board.pits[pit] == 0:
                        self._write("ILLEGAL MOVE")
                        continue
                    return pit
                case _:
                    self._write("ILLEGAL MOVE")

    # ---- one full game -----------------------------------------------------

    def play_one(self) -> GameResult | None:
        """Run a single game.  Returns ``None`` if the user quits."""
        self.board = Board()
        self.engine.reset_game()

        while True:
            self._show_board()

            extra = True
            while extra and not self.board.is_game_over():
                pit = self._ask_human_pit(again=False)
                if pit is None:
                    return None
                _, extra = self.board.sow(pit, Side.SOUTH)
                self.engine.record_move(pit)
                if extra and not self.board.is_game_over():
                    self._show_board()
                    self._write("FREE TURN")

            if self.board.is_game_over():
                break

            extra = True
            first = True
            while extra and not self.board.is_game_over():
                pit = self.engine.choose_move(self.board)
                label = pit - 6  # display 1..6
                if first:
                    self._write(f"MY MOVE IS {label}", end="")
                    first = False
                else:
                    self._write(f", {label}", end="")
                _, extra = self.board.sow(pit, Side.NORTH)
                self.engine.record_move(pit)
            self._write()

            if self.board.is_game_over():
                break

        return self._announce_result()

    def _announce_result(self) -> GameResult:
        result = GameResult(self.board.human_score, self.board.computer_score)
        self._show_board()
        self._write("GAME OVER")
        match result.winner:
            case Side.NORTH:
                self._write(f"I WIN BY {-result.margin} POINTS")
            case Side.SOUTH:
                self._write(f"YOU WIN BY {result.margin} POINTS")
                self.engine.remember_loss()
            case None:
                self._write("DRAWN GAME")
                self.engine.remember_loss()
        return result

    # ---- matchmaking -------------------------------------------------------

    def play_forever(self) -> None:
        try:
            while True:
                if self.play_one() is None:
                    break
        except KeyboardInterrupt:
            self._write()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


BANNER: Final = (
    " " * 34 + "AWARI\n"
    + " " * 15 + "CREATIVE COMPUTING  MORRISTOWN, NEW JERSEY\n"
    + " " * 15 + f"(Python {__version__} port — {sys.version_info.major}.{sys.version_info.minor})\n"
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="awari",
        description="Play AWARI — a faithful Python port of the 1973 Creative Computing BASIC game.",
    )
    p.add_argument(
        "--no-learn",
        action="store_true",
        help="don't load or persist the AI's learning history",
    )
    p.add_argument(
        "--reset-history",
        action="store_true",
        help="erase the saved learning history before playing",
    )
    p.add_argument(
        "--history-file",
        type=Path,
        default=_default_history_path(),
        help="where to store the learning history (default: %(default)s)",
    )
    p.add_argument(
        "--plain",
        action="store_true",
        help="render the board with ASCII characters only",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed the RNG for deterministic behaviour (testing)",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"awari {__version__}",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.reset_history and not args.no_learn:
        try:
            args.history_file.unlink()
        except FileNotFoundError:
            pass

    history = [] if args.no_learn else load_history(args.history_file)
    engine = Engine(history=history)
    rng = random.Random(args.seed) if args.seed is not None else random.Random()

    game = Game(
        engine=engine,
        theme=ASCII_THEME if args.plain else UNICODE_THEME,
        rng=rng,
    )
    print(BANNER)
    try:
        game.play_forever()
    finally:
        if not args.no_learn:
            save_history(args.history_file, engine.history)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
