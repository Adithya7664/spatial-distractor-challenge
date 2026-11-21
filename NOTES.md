# Notes

Agent: `my_agent/agent.py` (`LangGraphAgent`). Harness, grader and baselines are provided; `my_agent/` is my work.

## Strategy

Hybrid: cheap perception ranks the pieces, then probing with `try_fit` verifies them, sized for the 60-call budget (the agent stops probing 4 calls before the limit).

1. Hole centre from Hough circles on the board image (darkest-region fallback).
2. For each piece, normalised cross-correlation (NCC) between its outer-edge colour strip and the ring around the hole, rotated through 360 degrees. This gives a score (low = suspected distractor) and an estimated home angle.
3. Probe pieces lowest-NCC first. First try the home-angle estimate (0, +/-15, +/-30 degrees), then 11 points on a ring at 0.6x the hole radius. A piece that snaps is real; a piece that fails all 16 tries is declared a distractor. Stop once the required number of distractors is declared.

Rejected:
- Answering from perception alone. The NCC ranking is only a rough prior, so it is used to order the probes, not to decide the answer.
- Probing every piece exhaustively, as the provided baseline does (it is run with `--budget 400`).
- Guessing from piece ids. The grader relabels ids per seed, and an id-based shortcut I had earlier was removed.

## Agent Harness

LangGraph `StateGraph` with typed state and four nodes in a line: `gather` (task info, piece list) -> `load_images` (board and piece images) -> `perimeter_analyse` (Hough + NCC, no tool calls) -> `probe` (`try_fit` loop, then `submit_distractors`). `tools` is the harness `ToolsProxy`, so every call is metered by the harness.

There is no language model in the loop. Decisions are numeric scores plus fixed control flow; the only data-dependent branching is inside `probe`. LangGraph supplies the state and node structure; earlier versions had conditional edges (an id fast path and a clustering path), which I removed.

## Context And Budget Policy

No model context. State passed between nodes: images, NCC scores, home-angle positions, hole centre and radius. Fixed overhead is about 8 calls (list pieces, board image, six piece images), leaving about 48 for probing. `probe` checks the remaining budget before every `try_fit` (reserve of 4) and stops early once the required number of distractors has been declared.

## Memory And State

`STATEFUL = False`. Nothing is carried between episodes (each seed is a different puzzle). Within an episode the agent keeps scores and which pieces snapped. Not used yet, but worth using: the positions of pieces that already snapped show which part of the ring is filled, which would narrow the search for the remaining pieces.

## Results

Command (real headless Chromium, no `--mock`):

    python -m harness.evaluate --agent my_agent.agent:LangGraphAgent --seeds 101 202 303 404 505 606 707 808 909 1010 1111 1212 1313 1414 1515

Output files: `results/langgraph.json`, `results/langgraph.trace.jsonl` (842 tool calls).

| Metric | Value |
|---|---|
| Exact distractor set | 12 / 15 (0.80) |
| Mean precision / recall | 0.90 / 0.90 |
| Mean calls (budget 60) | 54.1 |
| Over-budget / error episodes | 0 / 0 |
| Wall time per episode | 4.1 s mean, 7.4 s p95 |

By seed group: 101-505 (used while developing) 4/5; 606-1010 (seen in an earlier run, then used for debugging) 3/5; 1111-1515 (not seen before this run) 5/5. Small sample, and the groups are not independent, so read the 80% as an estimate.

## Failure Mode

The three misses (seeds 505, 606, 909) have the same cause: real pieces are expensive to confirm. In the trace, real pieces often snap only late in the sweep (piece 3 in seed 505 took all 16 tries, piece 1 in 606 took 16, piece 0 in 909 took 15), so the home-angle estimate is often off and the ring fallback does the work. Two failed distractor sweeps add 32 calls, and the budget runs out before the last one or two pieces are probed. Unprobed pieces are then ranked by NCC, which is unreliable: a real piece (4, 0 and 5 respectively) gets declared a distractor, while a true distractor with a high NCC score (piece 2, 3 and 2) is never probed.

A second fragility: Hough returned an implausible radius (about 275 instead of 120-140) on seeds 808 and 1414. Both were still correct because later steps re-estimate the radius, but the centre was off by about 14 px; a sanity check on the radius would make this robust.

With more time:
- Use the positions of pieces that have already snapped to rule out the filled part of the ring, and probe only the free arc for the rest.
- Improve the home-angle estimate so real pieces snap in a few calls.
- Add a plausibility check on the Hough radius.

## AI Tool Usage

Used claude code for generating the syntax for the agents, Actual contribution being choosing Lnaggraph as the agent due to its decision flow, idea of using Hybrid CV and logic with the budget constriants, along with all the decisions
