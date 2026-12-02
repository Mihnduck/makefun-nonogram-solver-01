// Nonogram solver (Wave 2, Agent N2 — search optimization).
// Reads /input/<id>/puzzle.txt for i001..i010 and writes
// /output/<id>/solution.txt for each one.
// Input format: first line "W H", then H lines of row clues
// (space separated block lengths), then W lines of column clues.
// A clue line that is empty or "0" means no blocks.
// Output: H lines, each exactly W characters ('#' filled, '.' empty).
//
// Method: exact line solving by forward/backward dynamic programming,
// constraint propagation over rows and columns, singleton probing
// (try both values of an unknown cell; if one contradicts, force the
// other), then deterministic depth-first search. Two searches are used:
//   - `search`: branches on the line with the fewest consistent
//     placements (enumerating them when there are at most 64), falling
//     back to a single cell of that line.
//   - `search2`: marginal-guided DFS. Per-cell fill probabilities are
//     computed from every row's and column's placement counts (float64
//     counting DP, cached per line and invalidated by a version counter
//     whenever that line changes), combined by naive-Bayes odds, and the
//     search branches on the unknown cell whose combined marginal is
//     most extreme, trying its likelier value first.
//
// Work budgeting (the whole set shares one 60-second wall, and a timeout
// zeroes the whole set, so the solver must exit cleanly well inside it):
//   - DFS first, probe second: the DFS is tried before the (expensive)
//     probe, so puzzles the DFS can solve alone never pay for probing.
//     The probe runs only for small/medium puzzles the DFS could not
//     finish, and never for the loose 60-70 puzzles (it forces ~1 cell
//     there and only burns the wall).
//   - All budgets are counts of work (DFS nodes, probe attempts), never
//     the clock, so two runs are byte-identical. There is a global node
//     budget shared by every search in the set and a global probe budget
//     shared by every probe, so no single puzzle — and no single fresh
//     set — can eat the wall. Every puzzle's output file is written even
//     when it is unsolved, so the solved puzzles are always banked.
// Node builtins only; no network; no clock reads.
// Input/output roots come from argv, or from the grader's mount
// stand-ins MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, defaulting to
// /input and /output; they only say where the data lives, and the
// output depends solely on the puzzle contents.

import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';

const IDS = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];

const inputRoot =
  process.argv[2] ?? process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputRoot =
  process.argv[3] ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Line solver by dynamic programming.
// known: Int8Array length n, -1 unknown, 0 empty, 1 filled.
// clues: number[] of block lengths.
// forced: Int8Array length n, filled with -1 unknown, 0 empty, 1 filled.
// Returns true when at least one placement is consistent with known.
// ---------------------------------------------------------------------------

const MAXN = 80;
const MAXK = 80;
const STRIDE = MAXK + 1;
const F = new Uint8Array((MAXN + 1) * STRIDE);
const B = new Uint8Array((MAXN + 1) * STRIDE);
const CNT = new Float64Array((MAXN + 1) * STRIDE);
const pf = new Int32Array(MAXN + 1); // prefix count of cells known empty (cannot fill)
const pe = new Int32Array(MAXN + 1); // prefix count of cells known filled (cannot empty)
const canFillCell = new Uint8Array(MAXN);
const canEmptyCell = new Uint8Array(MAXN);
const fillDiff = new Int32Array(MAXN + 1); // difference array for canFillCell

function rangeFillable(a: number, b: number): boolean {
  return pf[b] - pf[a] === 0;
}
function rangeEmptyable(a: number, b: number): boolean {
  return pe[b] - pe[a] === 0;
}

// Fill F, B and the prefix tables for one line. Returns false if the line
// has no consistent placement at all.
function lineTables(known: Int8Array, n: number, clues: number[]): boolean {
  const k = clues.length;
  pf[0] = 0;
  pe[0] = 0;
  for (let i = 0; i < n; i++) {
    pf[i + 1] = pf[i] + (known[i] === 0 ? 1 : 0);
    pe[i + 1] = pe[i] + (known[i] === 1 ? 1 : 0);
  }
  // Forward: F[i][j] = first j blocks fit inside cells [0, i).
  for (let j = 0; j <= k; j++) F[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    F[i * STRIDE + 0] = known[i - 1] !== 1 && F[(i - 1) * STRIDE + 0] ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== 1 && F[(i - 1) * STRIDE + j]) v = 1;
      if (v === 0 && i >= c && rangeFillable(i - c, i)) {
        const s = i - c;
        if (s === 0) {
          if (j === 1) v = 1;
        } else if (known[s - 1] !== 1 && F[(s - 1) * STRIDE + (j - 1)]) {
          v = 1;
        }
      }
      F[i * STRIDE + j] = v;
    }
  }
  if (!F[n * STRIDE + k]) return false;
  // Backward: B[i][j] = blocks j..k-1 fit inside cells [i, n).
  for (let j = 0; j <= k; j++) B[n * STRIDE + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    B[i * STRIDE + k] = known[i] !== 1 && B[(i + 1) * STRIDE + k] ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const c = clues[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (known[i] !== 1 && B[(i + 1) * STRIDE + j]) v = 1;
      if (v === 0) {
        const e = i + c;
        if (e <= n && rangeFillable(i, e)) {
          if (e === n) {
            if (j === k - 1) v = 1;
          } else if (known[e] !== 1 && B[(e + 1) * STRIDE + (j + 1)]) {
            v = 1;
          }
        }
      }
      B[i * STRIDE + j] = v;
    }
  }
  return true;
}

// Solve one line: write forced cells into `forced`, return false on
// contradiction (no consistent placement, or a cell that can be neither).
function solveLine(known: Int8Array, n: number, clues: number[], forced: Int8Array): boolean {
  const k = clues.length;
  if (!lineTables(known, n, clues)) return false;
  for (let p = 0; p < n; p++) {
    canFillCell[p] = 0;
    canEmptyCell[p] = 0;
  }
  // A cell can be empty if some split puts it between block j-1 and block j.
  for (let p = 0; p < n; p++) {
    for (let j = 0; j <= k; j++) {
      if (F[p * STRIDE + j] && B[(p + 1) * STRIDE + j]) {
        canEmptyCell[p] = 1;
        break;
      }
    }
  }
  // A cell can be filled if some block covers it in a consistent placement.
  // A difference array marks each covering block's range in O(1), so the
  // whole pass is O(k*n) instead of O(k*n*c); one O(n) sweep then
  // materialises canFillCell. This is the hot loop of the solver — every
  // propagate and every probe attempt runs it — so the saving compounds.
  for (let p = 0; p <= n; p++) fillDiff[p] = 0;
  for (let b = 0; b < k; b++) {
    const c = clues[b];
    for (let s = 0; s + c <= n; s++) {
      if (!rangeFillable(s, s + c)) continue;
      if (s === 0) {
        if (b !== 0) continue;
      } else if (known[s - 1] === 1 || !F[(s - 1) * STRIDE + b]) {
        continue;
      }
      const e = s + c;
      if (e === n) {
        if (b !== k - 1) continue;
      } else if (known[e] === 1 || !B[(e + 1) * STRIDE + (b + 1)]) {
        continue;
      }
      fillDiff[s] += 1;
      fillDiff[e] -= 1;
    }
  }
  {
    let acc = 0;
    for (let p = 0; p < n; p++) {
      acc += fillDiff[p];
      canFillCell[p] = acc > 0 ? 1 : 0;
    }
  }
  for (let p = 0; p < n; p++) {
    // A cell known filled cannot be empty, and a cell known empty cannot
    // be filled, whatever the splits above say about its neighbours.
    const f = canFillCell[p] === 1 && known[p] !== 0;
    const e = canEmptyCell[p] === 1 && known[p] !== 1;
    if (f && e) forced[p] = -1;
    else if (f) forced[p] = 1;
    else if (e) forced[p] = 0;
    else return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-cell marginals by counting placements (float64, no cap).
// FC[i][j] = number of ways to place the first j blocks within [0, i),
// BC[i][j] = number of ways to place blocks j..k-1 within [i, n).
// Both respect `known`. A cell's marginal = (placements filling it) / total.
// ---------------------------------------------------------------------------

const FC = new Float64Array((MAXN + 1) * STRIDE);
const BC = new Float64Array((MAXN + 1) * STRIDE);
const diffArr = new Float64Array(MAXN + 1);

// Fill marg[0..n) with the probability (over consistent placements) that
// each cell is filled. Returns the total number of consistent placements
// (0 when the line contradicts `known`).
function lineMarginals(known: Int8Array, n: number, clues: number[], marg: Float64Array): number {
  const k = clues.length;
  pf[0] = 0;
  pe[0] = 0;
  for (let i = 0; i < n; i++) {
    pf[i + 1] = pf[i] + (known[i] === 0 ? 1 : 0);
    pe[i + 1] = pe[i] + (known[i] === 1 ? 1 : 0);
  }
  for (let j = 0; j <= k; j++) FC[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    FC[i * STRIDE + 0] = known[i - 1] !== 1 ? FC[(i - 1) * STRIDE + 0] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = known[i - 1] !== 1 ? FC[(i - 1) * STRIDE + j] : 0;
      if (i >= c && rangeFillable(i - c, i)) {
        const s = i - c;
        if (s === 0) {
          if (j === 1) v += 1;
        } else if (known[s - 1] !== 1) {
          v += FC[(s - 1) * STRIDE + (j - 1)];
        }
      }
      FC[i * STRIDE + j] = v;
    }
  }
  const total = FC[n * STRIDE + k];
  if (total <= 0) return 0;
  for (let j = 0; j <= k; j++) BC[n * STRIDE + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    BC[i * STRIDE + k] = known[i] !== 1 ? BC[(i + 1) * STRIDE + k] : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const c = clues[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = known[i] !== 1 ? BC[(i + 1) * STRIDE + j] : 0;
      const e = i + c;
      if (e <= n && rangeFillable(i, e)) {
        if (e === n) {
          if (j === k - 1) v += 1;
        } else if (known[e] !== 1) {
          v += BC[(e + 1) * STRIDE + (j + 1)];
        }
      }
      BC[i * STRIDE + j] = v;
    }
  }
  for (let p = 0; p <= n; p++) diffArr[p] = 0;
  for (let b = 0; b < k; b++) {
    const c = clues[b];
    for (let s = 0; s + c <= n; s++) {
      if (!rangeFillable(s, s + c)) continue;
      let before: number;
      if (s === 0) {
        if (b !== 0) continue;
        before = 1;
      } else {
        if (known[s - 1] === 1) continue;
        before = FC[(s - 1) * STRIDE + b];
      }
      if (before === 0) continue;
      const e = s + c;
      let after: number;
      if (e === n) {
        if (b !== k - 1) continue;
        after = 1;
      } else {
        if (known[e] === 1) continue;
        after = BC[(e + 1) * STRIDE + (b + 1)];
      }
      if (after === 0) continue;
      const val = before * after;
      diffArr[s] += val;
      diffArr[e] -= val;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diffArr[p];
    marg[p] = acc / total;
  }
  return total;
}

// Count consistent placements of a line, capped at cap + 1.
function countPlacements(known: Int8Array, n: number, clues: number[], cap: number): number {
  const k = clues.length;
  pf[0] = 0;
  pe[0] = 0;
  for (let i = 0; i < n; i++) {
    pf[i + 1] = pf[i] + (known[i] === 0 ? 1 : 0);
    pe[i + 1] = pe[i] + (known[i] === 1 ? 1 : 0);
  }
  const add = (a: number, b: number): number => {
    const s = a + b;
    return s > cap ? cap + 1 : s;
  };
  for (let j = 0; j <= k; j++) CNT[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    CNT[i * STRIDE + 0] = known[i - 1] !== 1 ? CNT[(i - 1) * STRIDE + 0] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = known[i - 1] !== 1 ? CNT[(i - 1) * STRIDE + j] : 0;
      if (i >= c && rangeFillable(i - c, i)) {
        const s = i - c;
        if (s === 0) {
          if (j === 1) v = add(v, 1);
        } else if (known[s - 1] !== 1) {
          v = add(v, CNT[(s - 1) * STRIDE + (j - 1)]);
        }
      }
      CNT[i * STRIDE + j] = v;
    }
  }
  return CNT[n * STRIDE + k];
}

// Enumerate every consistent placement of a line, in fixed order
// (block starts ascending), calling emit(cells) for each one.
// cells is an Int8Array of length n holding 0/1 for the placement.
function enumeratePlacements(
  known: Int8Array,
  n: number,
  clues: number[],
  emit: (cells: Int8Array) => void,
  stop: () => boolean,
): void {
  const k = clues.length;
  // Local prefix tables: the emit callback runs a recursive search
  // that recomputes the module-level pf/pe, so this enumeration must
  // not read them.
  const lpf = new Int32Array(n + 1);
  const lpe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    lpf[i + 1] = lpf[i] + (known[i] === 0 ? 1 : 0);
    lpe[i + 1] = lpe[i] + (known[i] === 1 ? 1 : 0);
  }
  const fillable = (a: number, b: number): boolean => lpf[b] - lpf[a] === 0;
  const emptyable = (a: number, b: number): boolean => lpe[b] - lpe[a] === 0;
  const cells = new Int8Array(n);
  const minTail = new Int32Array(k + 1);
  minTail[k] = 0;
  for (let b = k - 1; b >= 0; b--) {
    minTail[b] = minTail[b + 1] + clues[b] + (b + 1 < k ? 1 : 0);
  }
  const rec = (b: number, from: number): void => {
    if (stop()) return;
    if (b === k) {
      // from can be n + 1 when the last block ends exactly at the
      // line's end; then there are no trailing cells left to check.
      if (from > n || emptyable(from, n)) emit(cells);
      return;
    }
    const c = clues[b];
    const lastStart = n - minTail[b];
    for (let s = from; s <= lastStart; s++) {
      if (stop()) return;
      if (!emptyable(from, s)) continue;
      if (!fillable(s, s + c)) continue;
      if (s > 0 && known[s - 1] === 1) continue;
      if (s + c < n && known[s + c] === 1) continue;
      for (let p = s; p < s + c; p++) cells[p] = 1;
      rec(b + 1, s + c + 1);
      for (let p = s; p < s + c; p++) cells[p] = 0;
    }
  };
  rec(0, 0);
}

// ---------------------------------------------------------------------------
// Grid propagation and search.
// ---------------------------------------------------------------------------

type Clues = number[][];

// Work budgets. All counts, never the clock, so two runs are byte-identical.
// `workBudget` is the total number of DFS nodes the whole set may spend
// (shared by both searches, across all ten puzzles); `probeBudget` is the
// total number of probe cell-value attempts the whole set may spend. These
// caps exist so a fresh set with an expensive puzzle cannot eat the wall:
// the solver always exits cleanly, with every puzzle's output written.
const workBudget = 4000;
let workUsed = 0;
const probeBudget = 60000;
let probeUsed = 0;

// Per-search-call budget state. `nodesUsed` counts nodes in the current
// search call; `nodeBudget` is that call's cap (already limited by the
// remaining global budget by beginSearch).
let nodesUsed = 0;
let nodeBudget = 0;
let overBudget = false;

function beginSearch(perCallBudget: number): boolean {
  const remaining = workBudget - workUsed;
  if (remaining <= 0) return false;
  nodeBudget = perCallBudget < remaining ? perCallBudget : remaining;
  nodesUsed = 0;
  overBudget = false;
  return true;
}

const lineKnown = new Int8Array(MAXN);
const lineForced = new Int8Array(MAXN);

// Version counters for the marginal cache: propagate bumps a line's
// version whenever it sets one of that line's cells, so the cache knows
// the line's marginals are stale. Reset per puzzle in solvePuzzle.
const rowVer = new Int32Array(MAXN);
const colVer = new Int32Array(MAXN);

// Propagate constraints until fixpoint. `dirtyRows`/`dirtyCols` are
// worklists (arrays used as stacks) seeded by the caller; they are emptied.
// Returns false on contradiction.
function propagate(
  grid: Int8Array,
  W: number,
  H: number,
  rowClues: Clues,
  colClues: Clues,
  dirtyRows: number[],
  dirtyCols: number[],
): boolean {
  const rowIn = new Uint8Array(H);
  const colIn = new Uint8Array(W);
  const pushRow = (r: number): void => {
    if (!rowIn[r]) {
      rowIn[r] = 1;
      dirtyRows.push(r);
    }
  };
  const pushCol = (c: number): void => {
    if (!colIn[c]) {
      colIn[c] = 1;
      dirtyCols.push(c);
    }
  };
  while (dirtyRows.length > 0 || dirtyCols.length > 0) {
    while (dirtyRows.length > 0) {
      const r = dirtyRows.pop() as number;
      rowIn[r] = 0;
      for (let c = 0; c < W; c++) lineKnown[c] = grid[r * W + c];
      if (!solveLine(lineKnown, W, rowClues[r], lineForced)) return false;
      for (let c = 0; c < W; c++) {
        const f = lineForced[c];
        if (f !== -1 && grid[r * W + c] !== f) {
          grid[r * W + c] = f;
          rowVer[r]++;
          colVer[c]++;
          pushCol(c);
        }
      }
    }
    while (dirtyCols.length > 0) {
      const c = dirtyCols.pop() as number;
      colIn[c] = 0;
      for (let r = 0; r < H; r++) lineKnown[r] = grid[r * W + c];
      if (!solveLine(lineKnown, H, colClues[c], lineForced)) return false;
      for (let r = 0; r < H; r++) {
        const f = lineForced[r];
        if (f !== -1 && grid[r * W + c] !== f) {
          grid[r * W + c] = f;
          rowVer[r]++;
          colVer[c]++;
          pushRow(r);
        }
      }
    }
  }
  return true;
}

function gridComplete(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Marginal-guided DFS (search2).
// ---------------------------------------------------------------------------

const margRow = new Float64Array(MAXN);
const margCol = new Float64Array(MAXN);
const margCell = new Float64Array(MAXN * MAXN);

// Versioned per-line marginal cache: a line's marginals are recomputed
// only when that line's cells changed (its version bumped by propagate).
// Versions are snapshotted alongside the grid, so backtracking restores
// the cache validity of the parent state. A stale cache entry is never
// used: a version mismatch forces a recompute.
const rowMargVer = new Int32Array(MAXN).fill(-1);
const colMargVer = new Int32Array(MAXN).fill(-1);
const rowMargCache = new Float64Array(MAXN * MAXN);
const colMargCache = new Float64Array(MAXN * MAXN);

function getRowMarg(r: number, grid: Int8Array, W: number, clues: number[]): Float64Array | null {
  if (rowMargVer[r] !== rowVer[r]) {
    for (let c = 0; c < W; c++) lineKnown[c] = grid[r * W + c];
    if (lineMarginals(lineKnown, W, clues, margRow) === 0) return null;
    rowMargCache.set(margRow.subarray(0, W), r * MAXN);
    rowMargVer[r] = rowVer[r];
  }
  return rowMargCache.subarray(r * MAXN, r * MAXN + W);
}
function getColMarg(c: number, grid: Int8Array, H: number, W: number, clues: number[]): Float64Array | null {
  if (colMargVer[c] !== colVer[c]) {
    for (let r = 0; r < H; r++) lineKnown[r] = grid[r * W + c];
    if (lineMarginals(lineKnown, H, clues, margCol) === 0) return null;
    colMargCache.set(margCol.subarray(0, H), c * MAXN);
    colMargVer[c] = colVer[c];
  }
  return colMargCache.subarray(c * MAXN, c * MAXN + H);
}

// Marginal-guided DFS: after propagation, compute per-cell fill
// probabilities from every row's and column's placement counts, combine
// them (naive-Bayes odds), and branch on the unknown cell whose combined
// marginal is most extreme (most determined), trying its likelier value
// first. Returns true when the grid is solved.
function search2(
  grid: Int8Array,
  W: number,
  H: number,
  rowClues: Clues,
  colClues: Clues,
  seedRows: number[],
  seedCols: number[],
): boolean {
  if (overBudget) return false;
  nodesUsed++;
  workUsed++;
  if (nodesUsed > nodeBudget || workUsed > workBudget) {
    overBudget = true;
    return false;
  }
  if (!propagate(grid, W, H, rowClues, colClues, seedRows, seedCols)) return false;
  if (gridComplete(grid)) return true;

  // Row marginals (cached per line, recomputed only when the line changed).
  for (let r = 0; r < H; r++) {
    const rm = getRowMarg(r, grid, W, rowClues[r]);
    if (rm === null) return false;
    for (let c = 0; c < W; c++) margCell[r * W + c] = rm[c];
  }
  // Column marginals, combined with the row's (odds multiplication).
  for (let c = 0; c < W; c++) {
    const cm = getColMarg(c, grid, H, W, colClues[c]);
    if (cm === null) return false;
    for (let r = 0; r < H; r++) {
      const idx = r * W + c;
      if (grid[idx] !== -1) continue;
      const mr = margCell[idx];
      const mc = cm[r];
      const pr = mr < 1e-9 ? 1e-9 : mr > 1 - 1e-9 ? 1 - 1e-9 : mr;
      const pc = mc < 1e-9 ? 1e-9 : mc > 1 - 1e-9 ? 1 - 1e-9 : mc;
      const odds = (pr / (1 - pr)) * (pc / (1 - pc));
      margCell[idx] = odds / (1 + odds);
    }
  }
  // Branch on the most extreme unknown cell, likelier value first.
  let bestIdx = -1;
  let bestExtreme = -1;
  let bestVal = 1;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] !== -1) continue;
    const m = margCell[i];
    const ext = m > 0.5 ? m : 1 - m;
    if (ext > bestExtreme) {
      bestExtreme = ext;
      bestIdx = i;
      bestVal = m > 0.5 ? 1 : 0;
    }
  }
  if (bestIdx === -1) return true; // no unknowns left (paranoia)
  const snapshot = grid.slice();
  const verSnapR = rowVer.slice();
  const verSnapC = colVer.slice();
  const r0 = Math.floor(bestIdx / W);
  const c0 = bestIdx - r0 * W;
  for (const v of [bestVal, 1 - bestVal]) {
    if (overBudget) break;
    grid.set(snapshot);
    rowVer.set(verSnapR);
    colVer.set(verSnapC);
    grid[bestIdx] = v;
    rowVer[r0]++;
    colVer[c0]++;
    if (search2(grid, W, H, rowClues, colClues, [r0], [c0])) return true;
  }
  grid.set(snapshot);
  rowVer.set(verSnapR);
  colVer.set(verSnapC);
  return false;
}

// Order the unknown cells of the grid by how extreme their combined
// fill marginal is (most determined first), ties by cell index, so the
// probe spends its work where a value is most likely to contradict.
// Returns the ordered list of unknown cell indices. The marginals are
// the same row/column placement-count marginals search2 uses
// (naive-Bayes odds), read through the versioned per-line cache.
// Returns null when some line contradicts the current grid.
function marginalOrder(
  grid: Int8Array,
  W: number,
  H: number,
  rowClues: Clues,
  colClues: Clues,
): number[] | null {
  for (let r = 0; r < H; r++) {
    const rm = getRowMarg(r, grid, W, rowClues[r]);
    if (rm === null) return null;
    for (let c = 0; c < W; c++) margCell[r * W + c] = rm[c];
  }
  for (let c = 0; c < W; c++) {
    const cm = getColMarg(c, grid, H, W, colClues[c]);
    if (cm === null) return null;
    for (let r = 0; r < H; r++) {
      const idx = r * W + c;
      if (grid[idx] !== -1) continue;
      const mr = margCell[idx];
      const mc = cm[r];
      const pr = mr < 1e-9 ? 1e-9 : mr > 1 - 1e-9 ? 1 - 1e-9 : mr;
      const pc = mc < 1e-9 ? 1e-9 : mc > 1 - 1e-9 ? 1 - 1e-9 : mc;
      const odds = (pr / (1 - pr)) * (pc / (1 - pc));
      margCell[idx] = odds / (1 + odds);
    }
  }
  const out: number[] = [];
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === -1) out.push(i);
  }
  // Sort by extremity descending, then by cell index ascending, so the
  // order is a deterministic function of the grid alone.
  out.sort((a, b) => {
    const ea = margCell[a] > 0.5 ? margCell[a] : 1 - margCell[a];
    const eb = margCell[b] > 0.5 ? margCell[b] : 1 - margCell[b];
    if (ea !== eb) return eb - ea;
    return a - b;
  });
  return out;
}

// Probing (singleton look-ahead): for every unknown cell, try both
// values on a scratch copy and propagate. If one value contradicts,
// the cell is forced to the other value. Repeat to a fixpoint. This is
// far stronger than single-line solving: it uses the interaction of a
// row and a column, and it is what cracks the medium puzzles that line
// solving alone cannot finish. Fully deterministic: fixed cell order,
// fixed propagation, no clock; work is bounded by rounds x cells and by
// the global probe budget (probeUsed), so a pathological puzzle cannot
// eat the wall. Returns false only on contradiction; returning true with
// the probe budget exhausted just means "no more probing for this set".
function probe(grid: Int8Array, W: number, H: number, rowClues: Clues, colClues: Clues): boolean {
  const scratch = new Int8Array(W * H);
  const seedRows: number[] = [];
  const seedCols: number[] = [];
  for (let r = 0; r < H; r++) seedRows.push(r);
  for (let c = 0; c < W; c++) seedCols.push(c);
  if (!propagate(grid, W, H, rowClues, colClues, seedRows, seedCols)) return false;
  if (gridComplete(grid)) return true;
  // Per-puzzle probe cap: the probe's cost per attempt varies wildly
  // (a propagate that cascades is far dearer than one that does not),
  // so a global attempt budget alone cannot bound the wall. The
  // marginal order below spends the capped attempts on the cells most
  // likely to be forced, so a capped probe still cracks the medium
  // puzzles the DFS cannot finish on its own. The cap is set high
  // enough for the hardest medium puzzles measured (a 44x43 puzzle
  // needed ~16,000 marginal-ordered attempts); it is a backstop against
  // a pathological puzzle, not a tight bound — the tight bound is the
  // DFS-first ordering, which avoids the probe whenever the DFS alone
  // can solve the puzzle.
  const probeCapPerPuzzle = 18000;
  let attemptsThisPuzzle = 0;
  for (let round = 0; round < 12; round++) {
    let changed = false;
    let forcedThisRound = 0;
    // Probe the most determined cells first: a cell whose combined
    // marginal is near 0 or 1 is the one whose unlikely value is most
    // likely to contradict, and therefore the one the probe can force.
    // Recomputed each round, since forcing cells changes the marginals.
    // Only the first probeCellsPerRound cells of the order are tried:
    // a propagate that cascades is dear, so the probe spends its work
    // on the most promising cells instead of sweeping the whole grid.
    const order = marginalOrder(grid, W, H, rowClues, colClues);
    if (order === null) return false;
    const probeCellsPerRound = 600;
    const cellsThisRound = order.length < probeCellsPerRound ? order.length : probeCellsPerRound;
    for (let oi = 0; oi < cellsThisRound; oi++) {
      if (probeUsed >= probeBudget) return true;
      if (attemptsThisPuzzle >= probeCapPerPuzzle) return true;
      const idx = order[oi];
      if (grid[idx] !== -1) continue;
      const r = Math.floor(idx / W);
      const c = idx - r * W;
      // Try empty.
      scratch.set(grid);
      scratch[idx] = 0;
      probeUsed++;
      attemptsThisPuzzle++;
      if (!propagate(scratch, W, H, rowClues, colClues, [r], [c])) {
        grid[idx] = 1;
        changed = true;
        forcedThisRound++;
        continue;
      }
      // Try filled.
      scratch.set(grid);
      scratch[idx] = 1;
      probeUsed++;
      attemptsThisPuzzle++;
      if (!propagate(scratch, W, H, rowClues, colClues, [r], [c])) {
        grid[idx] = 0;
        changed = true;
        forcedThisRound++;
      }
    }
    // A round that forces almost nothing is not going to crack this
    // puzzle; stop probing and let the DFS spend the remaining work.
    // (The medium puzzles force dozens to hundreds per round, so this
    // never triggers for them; the loose 60-70 puzzles force ~1.)
    if (forcedThisRound < 8) break;
    if (!changed) break;
    const sR: number[] = [];
    const sC: number[] = [];
    for (let r = 0; r < H; r++) sR.push(r);
    for (let c = 0; c < W; c++) sC.push(c);
    if (!propagate(grid, W, H, rowClues, colClues, sR, sC)) return false;
    if (gridComplete(grid)) return true;
  }
  return true;
}

// Depth-first search. `seedRows`/`seedCols` are the lines to (re)check
// first; propagation then spreads only to lines that actually change.
// Returns true when the grid is solved.
function search(
  grid: Int8Array,
  W: number,
  H: number,
  rowClues: Clues,
  colClues: Clues,
  seedRows: number[],
  seedCols: number[],
): boolean {
  if (overBudget) return false;
  nodesUsed++;
  workUsed++;
  if (nodesUsed > nodeBudget || workUsed > workBudget) {
    overBudget = true;
    return false;
  }
  if (!propagate(grid, W, H, rowClues, colClues, seedRows, seedCols)) return false;
  if (gridComplete(grid)) return true;

  // Pick the line with the fewest consistent placements. Counting is
  // only attempted for lines with few unknowns (the count grows with
  // them); the cheapest line wins. This makes each branch as
  // informative as possible: a line with 2 placements splits the
  // search cleanly, while a line with 2 unknowns but many placements
  // would barely constrain anything.
  const ENUM_LIMIT = 64;
  let bestKind = -1; // 0 row, 1 col
  let bestIdx = -1;
  let bestCount = Number.POSITIVE_INFINITY;
  let bestUnknown = Number.POSITIVE_INFINITY;
  const considerLine = (kind: number, idx: number, unknown: number): void => {
    if (unknown === 0) return;
    if (unknown < bestUnknown) bestUnknown = unknown;
    // Count placements for every line, however many unknowns it has:
    // a line with 30 unknowns but only 3 placements is the best branch
    // there is. Counting is O(n*k) per line, so this is cheap.
    const n = kind === 0 ? W : H;
    for (let i = 0; i < n; i++) {
      lineKnown[i] = kind === 0 ? grid[idx * W + i] : grid[i * W + idx];
    }
    const clues = kind === 0 ? rowClues[idx] : colClues[idx];
    const cnt = countPlacements(lineKnown, n, clues, ENUM_LIMIT);
    if (cnt < bestCount) {
      bestCount = cnt;
      bestKind = kind;
      bestIdx = idx;
    }
  };
  for (let r = 0; r < H; r++) {
    let unknown = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === -1) unknown++;
    considerLine(0, r, unknown);
  }
  for (let c = 0; c < W; c++) {
    let unknown = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === -1) unknown++;
    considerLine(1, c, unknown);
  }
  if (bestKind === -1) {
    // No line had few unknowns: fall back to the least-unknown line.
    // (considerLine above already lowered bestUnknown to the global
    // minimum, so reset it: the scan below must be able to find a line.)
    bestUnknown = Number.POSITIVE_INFINITY;
    for (let r = 0; r < H; r++) {
      let unknown = 0;
      for (let c = 0; c < W; c++) if (grid[r * W + c] === -1) unknown++;
      if (unknown > 0 && unknown < bestUnknown) {
        bestUnknown = unknown;
        bestKind = 0;
        bestIdx = r;
      }
    }
    for (let c = 0; c < W; c++) {
      let unknown = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === -1) unknown++;
      if (unknown > 0 && unknown < bestUnknown) {
        bestUnknown = unknown;
        bestKind = 1;
        bestIdx = c;
      }
    }
    if (bestKind === -1) return true; // no unknowns left (paranoia)
  }

  const snapshot = grid.slice();
  const n = bestKind === 0 ? W : H;
  const clues = bestKind === 0 ? rowClues[bestIdx] : colClues[bestIdx];
  // Copy the line: the recursive search below reuses the shared
  // lineKnown scratch, so the enumeration must not alias it.
  const branchKnown = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    branchKnown[i] = bestKind === 0 ? grid[bestIdx * W + i] : grid[i * W + bestIdx];
  }
  const placementCount = countPlacements(branchKnown, n, clues, ENUM_LIMIT);
  if (placementCount <= ENUM_LIMIT) {
    // Branch on every placement of the most determined line.
    let solved = false;
    enumeratePlacements(
      branchKnown,
      n,
      clues,
      (cells) => {
        if (solved || overBudget) return;
        grid.set(snapshot);
        const changedCols: number[] = [];
        const changedRows: number[] = [];
        for (let i = 0; i < n; i++) {
          const idx = bestKind === 0 ? bestIdx * W + i : i * W + bestIdx;
          if (grid[idx] !== cells[i]) {
            grid[idx] = cells[i];
            if (bestKind === 0) changedCols.push(i);
            else changedRows.push(i);
          }
        }
        if (search(grid, W, H, rowClues, colClues, changedRows, changedCols)) {
          solved = true;
        }
      },
      () => solved || overBudget,
    );
    if (!solved) grid.set(snapshot);
    return solved;
  }
  // Fallback: branch on a single unknown cell of that line (filled first).
  let cell = -1;
  if (bestKind === 0) {
    for (let c = 0; c < W; c++) {
      if (grid[bestIdx * W + c] === -1) {
        cell = bestIdx * W + c;
        break;
      }
    }
  } else {
    for (let r = 0; r < H; r++) {
      if (grid[r * W + bestIdx] === -1) {
        cell = r * W + bestIdx;
        break;
      }
    }
  }
  const cellRow = Math.floor(cell / W);
  const cellCol = cell - cellRow * W;
  for (const v of [1, 0]) {
    if (overBudget) break;
    grid.set(snapshot);
    grid[cell] = v;
    if (search(grid, W, H, rowClues, colClues, [cellRow], [cellCol])) return true;
  }
  grid.set(snapshot);
  return false;
}

// ---------------------------------------------------------------------------
// Puzzle I/O and driver.
// ---------------------------------------------------------------------------

function parseClues(text: string): number[] {
  const t = text.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map((x) => Number(x));
}

// Write the grid for one puzzle, always. Unknown cells (-1) are written
// as '.', so an unsolved puzzle still produces a well-formed (if
// unscored) solution file. This is called on every exit path: the
// solver must leave all ten outputs behind and exit cleanly, even when
// a puzzle is unsolved or contradictory, so the solved puzzles are
// always banked and a timeout can never zero the set.
function writeSolution(grid: Int8Array, W: number, H: number, id: string): void {
  const outDir = `${outputRoot}/${id}`;
  mkdirSync(outDir, { recursive: true });
  const outLines: string[] = [];
  for (let r = 0; r < H; r++) {
    let row = '';
    for (let c = 0; c < W; c++) {
      row += grid[r * W + c] === 1 ? '#' : '.';
    }
    outLines.push(row);
  }
  writeFileSync(`${outDir}/solution.txt`, outLines.join('\n') + '\n', 'utf8');
}

function solvePuzzle(id: string): { solved: boolean; nodes: number } {
  const text = readFileSync(`${inputRoot}/${id}/puzzle.txt`, 'utf8');
  const lines = text.split('\n');
  const [wStr, hStr] = lines[0].trim().split(/\s+/);
  const W = Number(wStr);
  const H = Number(hStr);
  const rowClues: Clues = [];
  const colClues: Clues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClues(lines[1 + r] ?? ''));
  for (let c = 0; c < W; c++) colClues.push(parseClues(lines[1 + H + c] ?? ''));

  const grid = new Int8Array(W * H).fill(-1);
  const area = W * H;
  // Fresh marginal cache for this puzzle.
  rowVer.fill(0);
  colVer.fill(0);
  rowMargVer.fill(-1);
  colMargVer.fill(-1);

  let solved = false;
  let nodesThisPuzzle = 0;
  const allRows: number[] = [];
  const allCols: number[] = [];
  for (let r = 0; r < H; r++) allRows.push(r);
  for (let c = 0; c < W; c++) allCols.push(c);

  // 1. Initial propagation.
  if (propagate(grid, W, H, rowClues, colClues, allRows.slice(), allCols.slice())) {
    if (gridComplete(grid)) {
      solved = true;
    } else {
      // 2. DFS first (cheap): puzzles the DFS can solve alone never pay
      // for the probe. The per-call budget is small on purpose — a
      // puzzle that needs more than this is either a medium puzzle that
      // needs probing or a loose big puzzle.
      if (beginSearch(200)) {
        if (search(grid, W, H, rowClues, colClues, allRows.slice(), allCols.slice())) {
          solved = true;
        }
        nodesThisPuzzle += nodesUsed;
      }
      if (!solved) {
        if (area > 2500) {
          // 3a. Loose 60-70 puzzle: never probe (it forces ~1 cell and
          // only burns the wall). Try the marginal-guided DFS instead,
          // bounded so the four big puzzles together stay cheap.
          if (beginSearch(150)) {
            if (search2(grid, W, H, rowClues, colClues, allRows.slice(), allCols.slice())) {
              solved = true;
            }
            nodesThisPuzzle += nodesUsed;
          }
        } else {
          // 3b. Small/medium puzzle the DFS could not finish: probe
          // (singleton look-ahead), then the DFS again from the far more
          // constrained grid. The probe is bounded by the global probe
          // budget, so a pathological medium puzzle cannot eat the wall.
          if (probe(grid, W, H, rowClues, colClues)) {
            if (gridComplete(grid)) {
              solved = true;
            } else if (beginSearch(1500)) {
              if (search(grid, W, H, rowClues, colClues, allRows.slice(), allCols.slice())) {
                solved = true;
              }
              nodesThisPuzzle += nodesUsed;
            }
          }
        }
      }
    }
  }

  writeSolution(grid, W, H, id);
  return { solved, nodes: nodesThisPuzzle };
}

let solvedCount = 0;
for (const id of IDS) {
  const result = solvePuzzle(id);
  if (result.solved) solvedCount++;
  process.stderr.write(`${id}: solved=${result.solved} nodes=${result.nodes}\n`);
}
process.stderr.write(`total solved=${solvedCount}/10\n`);
