# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==12.2.0"]
# ///
"""Replay sanitized reference moves offline. No model or network required."""

import base64
import hashlib
import io
import itertools
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import summarize
import tilebench as t

ROOT = Path(__file__).resolve().parent


def normalized(body):
    # Compare decoded pixels, allowing different platform PNG compressors.
    message = body["messages"][0]["content"][1]["image_url"]
    png = base64.b64decode(message["url"].split(",")[1])
    with Image.open(io.BytesIO(png)) as image:
        if image.mode != "RGB" or image.size != (1024, 560):
            raise ValueError("Unexpected image format")
        message["url"] = hashlib.sha256(image.tobytes()).hexdigest()
    data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def call(a, b):
    return {
        "tool_calls": [
            {"function": {"name": "swap", "arguments": json.dumps({"a": a, "b": b})}}
        ]
    }


class Tests(unittest.TestCase):
    def test_parser(self):
        for msg in (
            {},
            call(0, 2),
            call(True, 2),
            call(2, 2),
            call(2, 26),
            call("2", 3),
            {"tool_calls": call(2, 19)["tool_calls"] * 2},
        ):
            self.assertIsNone(t.parse_call(msg, "numbered"))
        self.assertIsNone(t.parse_call(call(1, 17), "guided"))
        self.assertIsNone(t.parse_call(call("A1", "F2"), "chess"))
        for i in range(1, 26):
            j = i % 25 + 1
            self.assertEqual(
                t.parse_call(call(t.square(i), t.square(j)), "chess"), [i, j]
            )

    def test_run(self):
        case = t.boards("numbered")[31]
        args = SimpleNamespace(
            mode="numbered", model=t.DEFAULT_MODEL, trace=None, base_url=None
        )
        for moves, solved, loop in [
            ([call(2, 19)], True, False),
            ([call(2, 7), call(7, 2)] * 2, False, True),
            ([{}] * 4, False, False),
        ]:
            replies = [{"choices": [{"message": m}]} for m in moves]
            with patch.object(t, "post", side_effect=replies), patch("builtins.print"):
                row = t.run_one(case, args)
            self.assertEqual(
                (row["solved"], row["loop"], len(row["steps"])),
                (solved, loop, len(moves)),
            )

    def test_results(self):
        rows = summarize.load("puzzles.csv")
        by_board = {(r["model"], r["style"], int(r["board"])): r for r in rows}
        self.assertEqual(len(by_board), len(rows))
        self.assertEqual(len(rows), 360)
        for mode in ("numbered", "plain", "chess"):
            refs = json.loads((ROOT / "reference" / (mode + ".json")).read_text())
            cases = t.boards(mode)
            for model, records in refs.items():
                for rec in records:
                    row = by_board[model, mode, rec["board"]]
                    steps = rec["steps"]
                    moves = [sorted(step[0]) for step in steps if step[0]]
                    self.assertEqual(
                        int(row["minimum"]), cases[rec["board"] - 1]["minimum"]
                    )
                    self.assertEqual(int(row["responses"]), len(steps))
                    self.assertEqual(int(row["swaps"]), len(moves))
                    self.assertEqual(int(row["tiles"]), steps[-1][1])
                    self.assertEqual(row["solved"], str(rec["solved"]))
                    self.assertEqual(
                        row["same_pair_all_four"],
                        str(len(moves) == 4 and moves.count(moves[0]) == 4),
                    )
                    self.assertEqual(
                        int(row["reversals"]),
                        sum(a == b for a, b in itertools.pairwise(moves)),
                    )
        self.assertEqual(
            summarize.load("summary.csv"),
            [{k: str(v) for k, v in r.items()} for r in summarize.summarize(rows)],
        )
        demos = json.loads((ROOT / "reference" / "guided.json").read_text())
        guided = summarize.load("guided.csv")
        self.assertEqual(len(guided), 3)
        keys = {
            "GLM-5.3-Flash": "glm",
            "Qwen4-35B-FP8": "qwen",
            "DeepSeek-V4.1-Flash-1214": "deepseek",
        }
        self.assertEqual({row["model"] for row in guided}, set(keys))
        for row in guided:
            demo = demos[keys[row["model"]]][0]
            self.assertEqual(row["solved"], str(demo["solved"]))
            self.assertEqual(int(row["responses"]), len(demo["steps"]))
            self.assertEqual(
                int(row["swaps"]), sum(bool(step[0]) for step in demo["steps"])
            )

    def test_original_requests(self):
        turns = 0
        for mode in t.MODES:
            cases = t.boards(mode)
            self.assertEqual(len(cases), 1 if mode == "guided" else 40)
            refs = json.loads((ROOT / "reference" / (mode + ".json")).read_text())
            self.assertEqual(set(refs), {"deepseek", "qwen", "glm"})
            for model, records in refs.items():
                for case, r in zip(cases, records, strict=True):
                    game = t.Puzzle(case, mode)
                    self.assertEqual(
                        sorted(game.board), list(range(1, len(game.board) + 1))
                    )
                    self.assertEqual(game.id, r["board"])
                    for turn, (move, correct, digest) in enumerate(r["steps"], 1):
                        label = (mode, model, game.id, turn)
                        self.assertEqual(normalized(game.request()), digest, label)
                        if label[:3] == ("numbered", "deepseek", 32):
                            raw = json.loads(
                                (ROOT / f"example/turn-{turn}.json").read_text()
                            )
                            self.assertEqual(raw.pop("model"), t.DEFAULT_MODEL)
                            self.assertEqual(normalized(raw), digest)
                        game.apply(move)
                        self.assertEqual(game.correct, correct, label)
                        turns += 1
                    self.assertTrue(game.done)
                    self.assertEqual(game.solved, r["solved"])
                print(
                    mode,
                    model,
                    sum(r["solved"] for r in records),
                    "/",
                    len(records),
                    flush=True,
                )
        self.assertEqual(turns, 1229)


if __name__ == "__main__":
    unittest.main()
