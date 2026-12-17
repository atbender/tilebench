# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==12.2.0"]
# ///
"""TileBench. Compare a target and a shuffled image through native swap calls."""

import argparse
import base64
import concurrent.futures
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODES = ("numbered", "plain", "chess", "guided")
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"


def boards(mode):
    return json.loads(
        (DATA / ("demo.json" if mode == "guided" else "boards.json")).read_text()
    )


def square(i):
    return chr(65 + (i - 1) % 5) + str(5 - (i - 1) // 5)


def parse_call(msg, mode):
    calls = msg.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return None
    try:
        f = calls[0]["function"]
        if f["name"] != "swap":
            return None
        args = f["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        pair = [args["a"], args["b"]]
        if mode == "chess":
            if not all(
                isinstance(x, str) and re.fullmatch("[A-Ea-e][1-5]", x.strip())
                for x in pair
            ):
                return None
            pair = [
                (5 - int(x[1])) * 5 + ord(x[0]) - 64
                for x in (s.strip().upper() for s in pair)
            ]
        size = 16 if mode == "guided" else 25
        if pair[0] != pair[1] and all(type(x) is int and 1 <= x <= size for x in pair):
            return pair
    except (ValueError, KeyError, TypeError, IndexError):
        pass
    return None


class Puzzle:
    def __init__(self, case, mode):
        self.mode = mode
        self.id = case["id"]
        self.board = case["initial"].copy()
        self.history = []
        self.limit = 40 if mode == "guided" else 4
        stem = "demo" if mode == "guided" else f"{self.id:02d}"
        # Use the frozen left grid as a tile atlas. The labels stay at fixed positions.
        with Image.open(DATA / "boards" / (stem + ".png")) as img:
            self.image = img.copy()
        self.overlay = None
        if mode != "plain":
            with Image.open(DATA / (mode + ".png")) as img:
                self.overlay = img.copy()

    @property
    def correct(self):
        return sum(i == x for i, x in enumerate(self.board, 1))

    @property
    def solved(self):
        return self.correct == len(self.board)

    @property
    def done(self):
        return self.solved or len(self.history) >= self.limit

    def apply(self, move):
        if self.done:
            raise ValueError("Puzzle already finished")
        if move:
            a, b = move
            self.board[a - 1], self.board[b - 1] = self.board[b - 1], self.board[a - 1]
        self.history.append([move or "invalid", self.correct])

    def render(self):
        canvas = self.image.copy()
        n = 4 if self.mode == "guided" else 5
        step = 480 // n
        for i, tile in enumerate(self.board):
            x = 20 + (tile - 1) % n * step
            y = 60 + (tile - 1) // n * step
            crop = self.image.crop((x, y, x + step - 3, y + step - 3))
            canvas.paste(crop, (524 + i % n * step, 60 + i // n * step))
        if self.overlay is not None:
            canvas.paste(self.overlay, mask=self.overlay.getchannel("A"))
        return canvas

    def prompt(self):
        left = self.limit - len(self.history)
        if self.mode == "guided":
            unmatched = [i for i, x in enumerate(self.board, 1) if x != i]
            focus = min(
                unmatched, key=lambda i: (i - 1 - len(self.history)) % len(self.board)
            )
            return (
                "Match TARGET on the left using CURRENT on the right. Each number labels a fixed position. "
                f"Find the picture from TARGET square {focus} in CURRENT. Compare stars, colors and edges. "
                f"Possible CURRENT squares: {[i for i in unmatched if i != focus]}. "
                f"Call swap with a={focus} and b=the CURRENT square containing that picture. No text. "
                f"{self.correct}/16 correct. {left} attempts left."
            )
        mapping = "numbered 1 to 25 left to right, then top to bottom"
        unit = "position numbers"
        history = self.history
        if self.mode == "chess":
            mapping = "columns A to E left to right and rows 1 to 5 bottom to top, with A1 at bottom left"
            unit = "coordinates"
            history = [
                [[square(p) for p in pair] if pair != "invalid" else pair, count]
                for pair, count in history
            ]
        return (
            f"Restore CURRENT on the right to match TARGET on the left. Positions in each 5x5 grid are fixed, {mapping}. Compare the visual contents. "
            f"Call swap once with the two CURRENT {unit} to exchange. No text. The image is up to date. You have {left} moves left. "
            f"{self.correct}/25 positions are correct. Previous moves and results: {history}."
        )

    def request(self):
        buf = io.BytesIO()
        self.render().save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        chess = self.mode == "chess"
        tool = {
            "type": "function",
            "function": {
                "name": "swap",
                "description": (
                    "Exchange two different CURRENT coordinates, each a column letter followed by a row number."
                    if chess
                    else "Exchange two different numbered CURRENT positions."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        x: {"type": "string" if chess else "integer"}
                        for x in ("a", "b")
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt()},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            "tools": [tool],
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def post(url, body):
    headers = {"Content-Type": "application/json"}
    if token := os.getenv("TILEBENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(
        url + "/chat/completions", json.dumps(body).encode(), headers
    )
    with urllib.request.build_opener(NoRedirect).open(req, timeout=120) as response:
        return json.load(response)


def run_one(case, args):
    game = Puzzle(case, args.mode)
    steps = []
    start = time.perf_counter()
    while not game.done:
        body = dict(model=args.model, **game.request())
        reply = post(args.base_url, body)
        if args.trace:
            prefix = args.trace / f"{game.id:02d}-{len(steps) + 1:02d}"
            for what, data in (("request", body), ("response", reply)):
                (prefix.with_suffix("." + what + ".json")).write_text(
                    json.dumps(data, indent=2) + "\n"
                )
        if reply.get("error") or not reply.get("choices"):
            raise ValueError("Endpoint returned no usable choices")
        choice = reply["choices"][0]
        msg = choice["message"]
        usage = reply.get("usage") or {}
        if (
            msg.get("reasoning")
            or msg.get("reasoning_content")
            or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        ):
            raise ValueError(
                "Endpoint returned reasoning. Check the server configuration."
            )
        move = parse_call(msg, args.mode)
        game.apply(move)
        steps.append(
            {
                "move": move,
                "correct": game.correct,
                "finish": choice.get("finish_reason"),
                "usage": {
                    k: usage.get(k)
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                },
            }
        )
        print(
            f"Board {game.id:02d}  turn {len(steps)}  {move or 'invalid'}  {game.correct}/{len(game.board)}",
            flush=True,
        )
    pairs = [sorted(x["move"]) for x in steps if x["move"]]
    return {
        "board": game.id,
        "solved": game.solved,
        "seconds": round(time.perf_counter() - start, 3),
        "swaps": len(pairs),
        "loop": len(pairs) == len(steps) == 4 and pairs.count(pairs[0]) == 4,
        "steps": steps,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-url", required=True, help="OpenAI-compatible base URL including /v1"
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--mode", choices=MODES, default="numbered")
    p.add_argument(
        "--board", type=int, help="Run one board by 1-based ID (default: full set)"
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--out", type=Path, help="Save scores to a new JSON file")
    p.add_argument(
        "--trace",
        type=Path,
        help="Save full model requests and responses locally to a new directory",
    )
    args = p.parse_args()
    args.base_url = args.base_url.rstrip("/")
    parsed = urlsplit(args.base_url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        p.error("Use an HTTP(S) base URL without credentials, query or fragment")
    cases = boards(args.mode)
    if args.board is not None:
        if not 1 <= args.board <= len(cases):
            p.error(f"Board must be in 1..{len(cases)}")
        cases = [cases[args.board - 1]]
    if args.out:
        if args.out.exists():
            p.error("Output already exists")
        args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.trace:
        args.trace.mkdir(parents=True, exist_ok=False)
    workers = min(len(cases), args.workers)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for offset in range(0, len(cases), workers):
            rows.extend(
                pool.map(
                    lambda case: run_one(case, args), cases[offset : offset + workers]
                )
            )
    result = {
        "model": args.model,
        "mode": args.mode,
        "workers": workers,
        "solved": sum(r["solved"] for r in rows),
        "loops": sum(r["loop"] for r in rows),
        "boards": len(rows),
        "rows": rows,
    }
    if args.out:
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)
    print(f"{result['solved']}/{len(rows)} solved · {result['loops']} four-turn loops")


if __name__ == "__main__":
    main()
