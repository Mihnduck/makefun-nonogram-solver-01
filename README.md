# Nonogram Solver

A deterministic nonogram solver written for the make.fun bounty
`nonogram-solver-01-run-20261202`.

## How it works

- Each line (row or column) is solved exactly with forward/backward
  dynamic programming over its clues, forcing every cell that takes the
  same value in all consistent placements.
- Propagation repeats over rows and columns until no more cells are
  forced.
- When propagation stalls, a depth-first search branches on the line
  with the fewest consistent placements, trying them in a fixed order.
  The search is budgeted by a fixed number of nodes (work), never by
  the clock, so two runs produce byte-identical output.

## Running

```sh
node main.ts /input /output
```

With no arguments it reads `/input/<id>/puzzle.txt` for
`i001`..`i010` and writes `/output/<id>/solution.txt` for each one.
Node 22 or later, built-in modules only.

## License

MIT — see `LICENSE`.
