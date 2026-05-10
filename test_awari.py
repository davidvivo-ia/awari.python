"""Tests for the AWARI port."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from awari import (
    ASCII_THEME,
    Board,
    Engine,
    Game,
    Side,
    UNICODE_THEME,
    load_history,
    render_board,
    save_history,
)


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------


def test_initial_position():
    b = Board()
    assert b.pits[:6] == [3] * 6
    assert b.pits[7:13] == [3] * 6
    assert b.pits[6] == 0
    assert b.pits[13] == 0
    assert not b.is_game_over()
    assert b.legal_moves(Side.SOUTH) == [0, 1, 2, 3, 4, 5]
    assert b.legal_moves(Side.NORTH) == [7, 8, 9, 10, 11, 12]


def test_simple_sow_no_capture():
    b = Board()
    landing, extra = b.sow(2, Side.SOUTH)  # 3 seeds from pit 2 → 3, 4, 5
    assert landing == 5
    assert extra is False
    assert b.pits[2] == 0
    assert b.pits[3] == 4
    assert b.pits[4] == 4
    assert b.pits[5] == 4


def test_sow_lands_in_own_store_grants_extra_turn():
    b = Board()
    b.pits = [0] * 14
    b.pits[3] = 3  # 3 seeds → 4, 5, 6 (own store)
    landing, extra = b.sow(3, Side.SOUTH)
    assert landing == 6
    assert extra is True
    assert b.human_score == 1


def test_capture_into_mover_store():
    b = Board()
    b.pits = [0] * 14
    b.pits[1] = 2  # 2 seeds → 2, 3 ; pit 3 was 0, opposite (9) has 4 → capture
    b.pits[9] = 4
    landing, extra = b.sow(1, Side.SOUTH)
    assert landing == 3
    assert extra is False
    assert b.pits[3] == 0
    assert b.pits[9] == 0
    assert b.human_score == 5  # 1 (just sown) + 4 (opposite)


def test_no_capture_when_opposite_empty():
    b = Board()
    b.pits = [0] * 14
    b.pits[1] = 2
    landing, _ = b.sow(1, Side.SOUTH)
    assert landing == 3
    assert b.pits[3] == 1
    assert b.human_score == 0


def test_game_over_when_one_side_empty():
    b = Board()
    b.pits = [0] * 14
    b.pits[6] = 24
    b.pits[7] = 1
    b.pits[13] = 23
    assert b.is_game_over()  # SOUTH side has no seeds


def test_illegal_moves_raise():
    b = Board()
    with pytest.raises(ValueError):
        b.sow(6, Side.SOUTH)  # store, not a playable pit
    with pytest.raises(ValueError):
        b.sow(0, Side.NORTH)  # wrong side
    b.pits[0] = 0
    with pytest.raises(ValueError):
        b.sow(0, Side.SOUTH)


def test_side_properties():
    assert Side.SOUTH.opponent is Side.NORTH
    assert Side.NORTH.opponent is Side.SOUTH
    assert Side.SOUTH.home == 6
    assert Side.NORTH.home == 13
    assert list(Side.SOUTH.pits) == [0, 1, 2, 3, 4, 5]
    assert list(Side.NORTH.pits) == [7, 8, 9, 10, 11, 12]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def test_engine_returns_legal_move():
    e = Engine()
    b = Board()
    pit = e.choose_move(b)
    assert pit in b.legal_moves(Side.NORTH)


def test_engine_record_move_caps_at_eight():
    e = Engine()
    for _ in range(20):
        e.record_move(7)
    assert e.move_count == 20
    # current_game encodes only the first 8 half-moves (each digit = pit-7 = 0)
    assert e.current_game == 0


def test_engine_history_penalises_repeated_loss():
    e = Engine(history=[0])  # past lost game whose 8-digit base-6 encoding is 0
    e.move_count = 0
    # candidate pit 7 ⇒ K=0 ⇒ prefix 0 matches the recorded loss → penalty applied
    assert e._losing_prefix_matches(7) == 1
    assert e._losing_prefix_matches(8) == 0


def test_engine_avoids_giving_away_seeds():
    """Engine should prefer a capturing move when one is freely available."""
    e = Engine()
    b = Board()
    b.pits = [0] * 14
    b.pits[10] = 1  # one seed at pit 10 → lands in 11 (was 0), opposite pit 1 = 4 ⇒ capture 5
    b.pits[1] = 4
    b.pits[7] = 5  # alternative move that doesn't capture as much
    pit = e.choose_move(b)
    assert pit == 10


# ---------------------------------------------------------------------------
# Persistent history
# ---------------------------------------------------------------------------


def test_save_and_load_history_roundtrip(tmp_path: Path):
    f = tmp_path / "nested" / "history.json"
    save_history(f, [1, 2, 3])
    assert load_history(f) == [1, 2, 3]


def test_load_history_missing_file_returns_empty(tmp_path: Path):
    assert load_history(tmp_path / "nope.json") == []


def test_load_history_corrupt_file_returns_empty(tmp_path: Path):
    f = tmp_path / "corrupt.json"
    f.write_text("not json", encoding="utf-8")
    assert load_history(f) == []


def test_load_history_filters_non_int(tmp_path: Path):
    f = tmp_path / "mixed.json"
    f.write_text(json.dumps([1, "two", 3, None, 4]), encoding="utf-8")
    assert load_history(f) == [1, 3, 4]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_render_board_contains_all_pit_values():
    b = Board()
    b.pits[6] = 7
    b.pits[13] = 11
    out = render_board(b, ASCII_THEME)
    assert " 7" in out
    assert "11" in out
    # Two scores plus six "3" pits per row in default state
    assert out.count(" 3") >= 12


def test_render_board_unicode_uses_box_chars():
    b = Board()
    out = render_board(b, UNICODE_THEME)
    assert "┌" in out
    assert "┘" in out


# ---------------------------------------------------------------------------
# Game loop (scripted)
# ---------------------------------------------------------------------------


def test_game_quits_cleanly_on_empty_input():
    out = io.StringIO()
    inputs = iter([""])
    game = Game(
        engine=Engine(),
        input_fn=lambda _prompt: next(inputs),
        output_fn=lambda *a, end="\n": out.write(" ".join(str(x) for x in a) + end),
    )
    assert game.play_one() is None


def test_full_game_terminates():
    """Drive a full game with a fixed sequence of human moves; the engine
    plays itself.  We only assert that the game terminates and produces a
    sensible result — strong play isn't being tested."""
    out = io.StringIO()
    # Cycle through pits 1..6; "ILLEGAL MOVE" loops re-prompt until valid
    sequence = iter([str(n) for n in [1, 2, 3, 4, 5, 6] * 50])

    def reader(_prompt: str) -> str:
        return next(sequence)

    game = Game(
        engine=Engine(),
        input_fn=reader,
        output_fn=lambda *a, end="\n": out.write(" ".join(str(x) for x in a) + end),
    )
    result = game.play_one()
    assert result is not None
    # Faithful to the 1973 original: leftover seeds are NOT swept into stores;
    # the final scores plus the seeds still on the board sum to 36.
    leftover = sum(game.board.pits[:6]) + sum(game.board.pits[7:13])
    assert result.human + result.computer + leftover == 36
    assert game.board.is_game_over()
    assert "GAME OVER" in out.getvalue()


def test_loss_is_remembered():
    """If the human wins, the engine should record the lost game."""
    engine = Engine()
    engine.current_game = 12345
    game = Game(
        engine=engine,
        input_fn=lambda _p: "",
        output_fn=lambda *a, **kw: None,
    )
    game.board = Board()
    game.board.pits = [0] * 14
    game.board.pits[6] = 30  # human wins decisively
    game.board.pits[13] = 6
    result = game._announce_result()
    assert result.winner is Side.SOUTH
    assert engine.history == [12345]
