# TileBench

Can a vision model spot two misplaced tiles and call the right tool to swap them?

[Experiment results](results/) · [Per-puzzle CSV](results/puzzles.csv) · [10-second guided race](results/guided-4x4.mp4) · [Run the benchmark](#run-the-puzzle-or-the-benchmark)

**Start with Board 32.** The right grid has 23 of 25 tiles correct. The solution is `swap(2, 19)`. On one DGX Spark, DeepSeek V4.1 Flash called `swap(2, 7)` four times. The score went **23 → 22 → 23 → 22 → 23**. We picked this case to debug the loop. The 40-board test below measures how often it happens.

![Board 32 as sent to the model. Target on the left and current grid on the right.](example/board-32.png)

## Try the first decision with curl

```sh
git clone https://github.com/atbender/tilebench.git
cd tilebench
```

Point `BASE_URL` at your own OpenAI-compatible vision and tool-calling server. These examples assume a local server with no authentication. The fixture uses the model ID `DeepSeek-V4.1-Flash-1214`.

```sh
export BASE_URL=http://127.0.0.1:8888/v1
curl -fsS "$BASE_URL/chat/completions" -H 'Content-Type: application/json' \
  --data-binary @example/turn-1.json
```

Inspect `choices[0].message.tool_calls`. The four files in [example](example) reconstruct the requests along the original trajectory. If your first move differs, use the runner to generate the next image from your own move.

## Run the puzzle or the benchmark

With [uv](https://docs.astral.sh/uv/), run these commands from the repository root. Each script declares its dependency on Pillow. Set `TILEBENCH_API_KEY` only if the server needs a bearer token. Use `--model` to override the default DeepSeek model ID.

```sh
# Reproduce the loop with one client. Save raw requests and responses for local debugging.
uv run tilebench.py --base-url "$BASE_URL" --board 32 --trace runs/debug-32

# Scored run, 40 numbered boards in batches of four.
uv run tilebench.py --base-url "$BASE_URL" --out runs/numbered.json

# Optional variants on the same boards.
uv run tilebench.py --base-url "$BASE_URL" --mode plain --out runs/plain.json
uv run tilebench.py --base-url "$BASE_URL" --mode chess --out runs/chess.json

# Separate 4×4 guided puzzle from the race video.
uv run tilebench.py --base-url "$BASE_URL" --mode guided
```

Alternatively, use Python 3.10+ in a virtual environment, install with `python -m pip install -r requirements.txt`, and replace `uv run` with `python`. Output files and trace directories must be new. Raw traces may include server-specific information. Inspect them before sharing. The runner only swaps tiles in memory.

## What counts as a solve?

- The scored set has 40 fixed 5×5 boards. Sixteen require one swap, sixteen require two and eight require three. A solve means all 25 tiles match the target exactly within four responses.
- Every turn starts a fresh chat with the image, number correct, previous moves and their scores. There is no conversation memory beyond this prompt. Positions stay fixed as the pictures move. The numbered and plain versions use 1–25 in row order.
- One native `swap` call with two distinct, in-range positions executes a move. Invalid, absent or multiple calls consume an attempt. A four-turn loop means four executed swaps of the same unordered pair. The runner stops on transport errors.
- Temperature is zero, tool choice is automatic and the output limit is 512 tokens per turn. The request sets `chat_template_kwargs.enable_thinking=false`. Verify thinking is off in the server logs. The runner stops if the response reports reasoning tokens or reasoning text.
- Plain removes the overlays and keeps numeric commands. Chess moves labels outside the grid and changes the prompt and tool arguments to coordinates such as `B5` and `D2`. A1 is bottom left. Saved moves use numeric positions in all modes.
- The **guided 4×4 demo** provides a target square and candidate positions on every turn, with up to 40 attempts. Its outcome is separate from every 5×5 score.

## Single-Spark observations

One pass per configuration on the same 40 puzzles. Each model ran separately. Recipe links pin the revisions used in the original experiments. The final column counts loops on numbered boards.

| Model and recipe | Numbered | Plain | Chess | Loops |
| --- | ---: | ---: | ---: | ---: |
| [GLM-5.3 Flash · 2.5 bpw](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark/tree/ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00) | 30/40 | 9/40 | 28/40 | 3/40 |
| [Qwen4 35B · FP8](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/tree/9d5ad0d9143afea23876a37e557eddc2b4670fc4) | 15/40 | 6/40 | 17/40 | 1/40 |
| [DeepSeek V4.1 Flash · 1.55 bpw](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/tree/b08c3201e943558f85cfce5b90d933b53051b542) | 10/40 | 2/40 | 8/40 | 11/40 |

[Detailed results](results/) include latency, tokens, valid swaps and repeat loops for all three layouts. [Rebuild the summary](summarize.py) with `python3 summarize.py`.

The DeepSeek run used native vision, DSpark and the 1M context configuration. A separate one-client rerun reproduced all four moves on Board 32. Results depend on the model, quantization, serving stack, visual processing, prompt and tool parser. These runs alone cannot identify the cause of a loop. Different deployments can produce different moves even at temperature zero.

For a comparison, record the recipe commit, model ID, precision, hardware, vision settings, server version, thinking setting and worker count. Start with the same Board 32 request on each deployment. If the first tool calls differ, compare the image preprocessing and the raw response before the harness parses it. Use the full set to check whether a change generalizes. For latency comparisons keep the worker count, warm-up and cache conditions consistent. The output includes wall time per puzzle, executed swaps and per-turn token usage when supplied by the server.

## Verify without a model

```sh
uv run verify.py
```

The verifier replays 1,146 scored turns and 83 guided turns. It checks each request against a digest reconstructed with the original harness, then verifies the score after every recorded move. The frozen assets avoid a dependency on system fonts. Each reference step holds `[move or null, correct tile count, request digest]`. The digest covers sorted compact JSON without the model ID, replacing the image URL with the SHA-256 of the decoded 1024×560 RGB pixels. This allows PNG compression to vary across systems. The references contain parsed moves and scores, without raw model responses or server logs.
