# Single-Spark results

[Summary CSV](summary.csv) · [360 puzzle runs](puzzles.csv) · [Move histories](../reference) · [Run the test](../README.md#run-the-puzzle-or-the-benchmark)

Each deployment played the same 40 puzzles once per layout, with reasoning off, four concurrent puzzles and up to four responses per puzzle. The numbered scores use the first pass. The same 40 boards appear in all nine rows.

| Model | Layout | Solved | Loops | Valid swaps / responses | Median time | Median peak tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GLM-5.3 Flash | Numbered | 30/40 | 3 | 85/91 | 8.6 s | 1,047.5 |
| | Plain | 9/40 | 2 | 134/135 | 14.7 s | 1,039.5 |
| | Chess | 28/40 | 5 | 94/96 | 9.8 s | 1,056.5 |
| Qwen4 35B | Numbered | 15/40 | 1 | 94/126 | 10.1 s | 906.5 |
| | Plain | 6/40 | 0 | 78/146 | 10.6 s | 902.5 |
| | Chess | 17/40 | 0 | 91/127 | 10.7 s | 930 |
| DeepSeek V4.1 Flash | Numbered | 10/40 | 11 | 132/132 | 27.8 s | 815 |
| | Plain | 2/40 | 12 | 156/156 | 34.9 s | 815 |
| | Chess | 8/40 | 20 | 137/137 | 31.2 s | 843 |

Removing the numbers while keeping numeric commands reduced solves for every model. In the chess variant, DeepSeek solved two of the 11 boards where it originally looped. It repeated the same swap four times on 20 boards overall. Chess also changes the tool arguments and prompt, so the effect of moving the labels alone remains open.

**How to read the measurements**

- A loop means swapping the same pair in either order on all four attempts. A reversal means undoing the previous executed swap. Missing or invalid calls use an attempt.
- Time runs from the start of each puzzle to its solve or cutoff, including client and inference time. The table includes failures. The summary also gives medians for solved boards alone, which differ between models.
- Input and output token counts sum the turns. Peak context is the largest single prompt plus completion for that puzzle. Tokenizers differ. A median can fall between two observations.
- The minimum swap counts are 1, 2 and 3 for groups of 16, 16 and 8 puzzles respectively. The summary breaks solves out by group.

Run `python3 summarize.py` from the repository root to rebuild the summary. Run `uv run verify.py` to compare the scores and moves with the recorded trajectories. Timings and token counts are historical measurements.

## Guided 4×4 demo

[Watch the 10-second replay](guided-4x4.mp4) · [Demo measurements](guided.csv)

Each deployment played one fully scrambled board. The harness highlighted a target position in the prompt and listed candidate positions. It allowed 40 responses. The replay aligns the start of three separate runs. These results are excluded from the 5×5 scores.

| Model | Solved | Time | Swaps | Responses |
| --- | --- | ---: | ---: | ---: |
| GLM-5.3 Flash | 16/16 | 32.1 s | 22 | 22 |
| Qwen4 35B | 16/16 | 41.2 s | 26 | 27 |
| DeepSeek V4.1 Flash | 16/16 | 118.0 s | 34 | 34 |

Model loading is excluded. Connection paths and background setup activity varied, so the demo timings are illustrative.
