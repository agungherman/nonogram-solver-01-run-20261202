# Nonogram Solver

A fast, deterministic nonogram (paint-by-numbers) solver written for
[make.fun's "Build the best nonogram solver" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202)
($150 in USDC, entries close 4 December 2026).

One program answers a whole set of 10 puzzles in a single run, well inside
the 60-second wall budget: on the kit's practice set it solves 6 of 10
puzzles in about 2.5 seconds (the house baseline, line-guess 1.0.0, solves 2).

## How it works

- **Exact line solving** by dynamic programming: for every row and column,
  forward and backward tables work out which cells are the same in every
  placement of its blocks that fits what is already known.
- **Propagation** to a fixed point, revisiting only dirty lines.
- **Probing**: when propagation stalls, every placement of each tight line
  is tried and propagated (placements that contradict are dropped), and
  every unknown cell is tried both ways, adopting whatever the surviving
  trial proves.
- **Search**: depth-first search that branches on the placements of the
  tightest line, probing again at every node.

Everything is fully deterministic: fixed iteration order, no clock, no
randomness, no network. Search is bounded by work (counted in line solves),
never by the clock, so two runs on the same set produce identical bytes.

## Running it

```sh
node main.ts
```

The program reads every `puzzle.txt` under `/input/<id>/` (or
`$MAKEFUN_INPUT_DIR/<id>/`) and writes `solution.txt` under
`/output/<id>/` (or `$MAKEFUN_OUTPUT_DIR/<id>/`): one line per row, `#`
for a filled cell and `.` for an empty one. It needs only Node 22+ and no
dependencies.

## Local practice run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
