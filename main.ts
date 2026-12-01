// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// One program answers a whole set of puzzles in a single run: it reads every
// puzzle.txt under the input directory and writes one solution.txt per puzzle
// under the output directory. A solution is one line per row, '#' for a filled
// cell and '.' for an empty cell.
//
// Method, in outline. Exact line solving by dynamic programming (for every
// row and column, work out which cells are the same in every placement of its
// blocks that fits what is already known), propagated to a fixed point.
// Probing: when propagation stalls, every placement of each tight line is
// tried in turn and propagated; placements that contradict are dropped, and
// cells all surviving placements agree on are set. The search then branches
// on the placements of the tightest line, probing again at every node. All
// search limits count line solves, never the clock, so two runs on the same
// set always produce the same bytes: fixed iteration order, no clock, no
// randomness, no network, no environment input beyond the input and output
// directory paths.
//
// Run: node main.ts  (Node 22; the file is plain JavaScript syntax in a .ts
// file, so it runs as-is under Node's type stripping.)
// Local practice run:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// A cell is unknown (0), filled (1) or empty (2). The grid is one Int8Array,
// row-major, width * height cells long.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Search is bounded by work, never by the clock. The work unit is one line
// solve; the budgets below cap it per puzzle and across the whole set.
const WORK_PER_PUZZLE = 200000;
const WORK_TOTAL = 600000;
// Only probe lines with at most this many consistent placements, and only
// branch over a line's placements while it has at most this many.
const PROBE_PLACEMENT_LIMIT = 16;
const PLACEMENT_BRANCH_LIMIT = 256;

// Shared work accounting for the whole run.
const work = { lineSolves: 0, limit: WORK_TOTAL, exhausted: false };

// ---------------------------------------------------------------------------
// Reading a puzzle and writing a solution.
// ---------------------------------------------------------------------------

// Parse puzzle.txt: "<width> <height>", then one clue line per row (top to
// bottom), then one per column (left to right). A clue line is the block
// lengths separated by spaces, or "0" for an empty line.
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const first = lines[0].trim().split(/\s+/);
  const width = Number(first[0]);
  const height = Number(first[1]);
  const clueOf = (line) => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clueOf(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clueOf(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Render a grid as solution.txt text: '#' for filled, '.' for anything else.
function gridText(puzzle, grid) {
  const parts = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    parts.push(row);
  }
  return parts.join('\n') + '\n';
}

// The block lengths of one finished line of cells, for verification.
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

// True when a full grid satisfies every row and column clue.
function verifyGrid(puzzle, grid) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < puzzle.height; y++) {
    const row = grid.subarray(y * puzzle.width, (y + 1) * puzzle.width);
    if (!same(lineClue(row), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < puzzle.width; x++) {
    const col = [];
    for (let y = 0; y < puzzle.height; y++) col.push(grid[y * puzzle.width + x]);
    if (!same(lineClue(col), puzzle.cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solving.
// ---------------------------------------------------------------------------

// Scratch tables for the line solver, grown on demand and reused across
// calls so propagation does not allocate on every line. solveLine is never
// re-entered, so one shared set is enough.
const lineScratch = {
  lineLen: 0,
  tableLen: 0,
  emptyBefore: new Int32Array(0),
  filledBefore: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
};
function ensureLineScratch(L, k) {
  // Each array is grown on its own measure, so a later longer or blockier
  // line can never write past an array sized for an earlier one.
  if (lineScratch.lineLen < L + 2) {
    lineScratch.lineLen = (L + 2) * 2;
    lineScratch.emptyBefore = new Int32Array(lineScratch.lineLen);
    lineScratch.filledBefore = new Int32Array(lineScratch.lineLen);
    lineScratch.canEmpty = new Uint8Array(lineScratch.lineLen);
    lineScratch.fillMark = new Int32Array(lineScratch.lineLen);
  }
  const tableNeed = (k + 1) * (L + 2);
  if (lineScratch.tableLen < tableNeed) {
    lineScratch.tableLen = tableNeed * 2;
    lineScratch.fwd = new Uint8Array(lineScratch.tableLen);
    lineScratch.bwd = new Uint8Array(lineScratch.tableLen);
  }
}

// Solve one line exactly against its clue. `line` holds UNKNOWN / FILLED /
// EMPTY per cell; `out` receives the cells forced by every consistent
// placement: FILLED where all placements fill the cell, EMPTY where all leave
// it empty, UNKNOWN where placements disagree. Returns false when no
// placement of the blocks fits the known cells at all (a contradiction).
//
// Two tables drive it. fwd[j][i] says blocks 0..j-1 fit inside the prefix
// [0, i); bwd[j][i] says blocks j..k-1 fit inside the suffix [i, L). A cell
// may be empty when some split of the blocks puts it between block j-1 and
// block j, and may be filled when some block covers it with fitting blocks
// on both sides.
function solveLine(line, clue, out) {
  work.lineSolves++;
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  ensureLineScratch(L, k);
  const emptyBefore = lineScratch.emptyBefore;
  const filledBefore = lineScratch.filledBefore;
  const fwd = lineScratch.fwd;
  const bwd = lineScratch.bwd;
  const canEmpty = lineScratch.canEmpty;
  const fillMark = lineScratch.fillMark;

  // Prefix counts of known cells, so "no EMPTY in [a, b)" and "no FILLED in
  // [a, b)" are each one subtraction.
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // Forward table: fwd[j * W + i].
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0; // No block fits in an empty prefix.
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      // Cell i-1 left empty: the first j blocks already fit before it.
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      // Or block j-1 ends exactly at i.
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            if (fwd[s]) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // Backward table: bwd[j * (L + 2) + i].
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // Blocks remain but no cells are left.
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // Cell i left empty: blocks j..k-1 fit from i+1 on.
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      // Or block j starts exactly at i.
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (bwd[k * W2 + e]) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Which cells can be empty: a split of the blocks around the cell.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  // Which cells can be filled: a block covering the cell, with fitting
  // blocks on both sides. A difference array marks every covered span.
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left = 0;
      if (j === 0) left = fwd[s] ? 1 : 0;
      else if (s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1]) left = 1;
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwd[k * W2 + e] ? 1 : 0;
      else if (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1]) right = 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }

  // A cell no placement covers and no placement leaves empty cannot happen
  // in a feasible line; a cell covered by every placement is filled, one
  // covered by none is empty, the rest stay unknown.
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point.
// ---------------------------------------------------------------------------

// Scratch buffers for propagation, grown on demand and reused.
const propScratch = {
  len: 0,
  rowDirty: new Uint8Array(0),
  colDirty: new Uint8Array(0),
  rowBuf: new Int8Array(0),
  rowOut: new Int8Array(0),
  colBuf: new Int8Array(0),
  colOut: new Int8Array(0),
};
function ensurePropScratch(n) {
  if (propScratch.len < n) {
    propScratch.len = n * 2;
    propScratch.rowDirty = new Uint8Array(propScratch.len);
    propScratch.colDirty = new Uint8Array(propScratch.len);
    propScratch.rowBuf = new Int8Array(propScratch.len);
    propScratch.rowOut = new Int8Array(propScratch.len);
    propScratch.colBuf = new Int8Array(propScratch.len);
    propScratch.colOut = new Int8Array(propScratch.len);
  }
}

// Line-solve every row and column until nothing changes. Only dirty lines
// are revisited: setting a cell in a row marks its column dirty, and vice
// versa. `onlyRow` / `onlyCol` start the pass from just one dirty line,
// which is what a trial that changed a single line needs. Returns 'solved'
// when no cell is unknown and every clue holds, 'contradiction' when some
// line has no fitting placement, and 'stuck' otherwise. `grid` changes in
// place. When the work budget is spent it stops early and answers 'stuck',
// with `work.exhausted` set.
function propagate(puzzle, grid, onlyRow = -1, onlyCol = -1) {
  const W = puzzle.width;
  const H = puzzle.height;
  ensurePropScratch(W > H ? W : H);
  const rowDirty = propScratch.rowDirty;
  const colDirty = propScratch.colDirty;
  // The scratch buffers are roomy by design, so take exactly W / H cells
  // of each: solveLine reads the line's length from the array it is given.
  const rowBuf = propScratch.rowBuf.subarray(0, W);
  const rowOut = propScratch.rowOut.subarray(0, W);
  const colBuf = propScratch.colBuf.subarray(0, H);
  const colOut = propScratch.colOut.subarray(0, H);
  for (let y = 0; y < H; y++) rowDirty[y] = onlyRow < 0 ? 1 : y === onlyRow ? 1 : 0;
  for (let x = 0; x < W; x++) colDirty[x] = onlyCol < 0 ? 1 : x === onlyCol ? 1 : 0;
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (work.lineSolves > work.limit) {
        work.exhausted = true;
        return 'stuck';
      }
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x] && rowOut[x] !== UNKNOWN) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (work.lineSolves > work.limit) {
        work.exhausted = true;
        return 'stuck';
      }
      if (!solveLine(colBuf, puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y] && colOut[y] !== UNKNOWN) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verifyGrid(puzzle, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Counting and enumerating a line's placements.
// ---------------------------------------------------------------------------

// Scratch for the placement counter, kept apart from the line solver's
// tables because the two are never nested.
const countScratch = {
  len: 0,
  tableLen: 0,
  emptyBefore: new Int32Array(0),
  filledBefore: new Int32Array(0),
  cnt: new Float64Array(0),
};
function ensureCountScratch(L, k) {
  if (countScratch.len < L + 1) {
    countScratch.len = (L + 1) * 2;
    countScratch.emptyBefore = new Int32Array(countScratch.len);
    countScratch.filledBefore = new Int32Array(countScratch.len);
  }
  const need = (k + 1) * (L + 1);
  if (countScratch.tableLen < need) {
    countScratch.tableLen = need * 2;
    countScratch.cnt = new Float64Array(countScratch.tableLen);
  }
}

// How many placements of a line's blocks fit its known cells, counted with
// the same forward table as solveLine but summing ways instead of booleans.
// The count stops growing past `cap`, so a huge count costs no more than a
// small one reports: the caller only needs to know which line is tightest.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  ensureCountScratch(L, k);
  const emptyBefore = countScratch.emptyBefore;
  const filledBefore = countScratch.filledBefore;
  const cnt = countScratch.cnt;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    cnt[base] = 0;
    for (let i = 1; i <= L; i++) {
      let total = 0;
      if (line[i - 1] !== FILLED) total += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) total += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) total += cnt[prev + s - 1];
      }
      cnt[base + i] = total > cap ? cap + 1 : total;
    }
  }
  return cnt[k * W + L];
}

// All placements of a line's blocks that fit its known cells, each as a full
// line of FILLED / EMPTY. Only called when the count is small, so the list
// stays short. Placements come out in start-position order, which keeps the
// search deterministic.
function enumeratePlacements(line, clue) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  // Least room the blocks from j on need, counting one empty separator
  // between neighbours.
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    need[j] = need[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  const place = (j, from) => {
    if (j === k) {
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const last = L - need[j];
    for (let s = from; s <= last; s++) {
      // The gap before this block must hold no filled cell, and the block
      // itself no known-empty cell. A filled cell in the gap also rules out
      // every later start, so the loop ends.
      let ok = true;
      for (let i = from; i < s; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      place(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
    }
  };
  place(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Probing.
// ---------------------------------------------------------------------------

// Copy one line out of a grid, and write a placement back into it.
function readLine(puzzle, grid, kind, index, buf) {
  const W = puzzle.width;
  if (kind === 'row') {
    for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
  } else {
    for (let y = 0; y < puzzle.height; y++) buf[y] = grid[y * W + index];
  }
  return buf;
}
function writeLine(puzzle, grid, kind, index, placement) {
  const W = puzzle.width;
  if (kind === 'row') {
    for (let x = 0; x < W; x++) grid[index * W + x] = placement[x];
  } else {
    for (let y = 0; y < puzzle.height; y++) grid[y * W + index] = placement[y];
  }
}

// Try one placement of one line on a copy of the grid and propagate from
// that line. Returns the propagated copy with its status, or null when the
// trial contradicts.
function trialPlacement(puzzle, grid, kind, index, placement) {
  const next = grid.slice();
  writeLine(puzzle, next, kind, index, placement);
  const status =
    kind === 'row'
      ? propagate(puzzle, next, index, -1)
      : propagate(puzzle, next, -1, index);
  if (status === 'contradiction' || work.exhausted) return null;
  return { grid: next, status };
}

// Probe the grid by placements. After plain propagation, every line with
// few placements is tried placement by placement: a placement that
// contradicts is dropped, and the cells every surviving placement's
// propagation agrees on are set. A line left with a single survivor is
// adopted whole. Passes repeat until a full pass moves nothing. Returns
// 'solved', 'stuck' or 'contradiction'; `grid` changes in place.
function probeGrid(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const lineLen = W > H ? W : H;
  const buf = new Int8Array(lineLen);
  let status = propagate(puzzle, grid);
  if (status !== 'stuck') return status;
  for (let pass = 0; pass < 100; pass++) {
    if (work.exhausted) return 'stuck';
    let moved = false;
    for (let kind of ['row', 'col']) {
      const count = kind === 'row' ? H : W;
      const clues = kind === 'row' ? puzzle.rows : puzzle.cols;
      for (let index = 0; index < count; index++) {
        if (work.exhausted) return 'stuck';
        readLine(puzzle, grid, kind, index, buf);
        const len = kind === 'row' ? W : H;
        const line = buf.subarray(0, len);
        let unknown = 0;
        for (let i = 0; i < len; i++) if (line[i] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        const n = countPlacements(line, clues[index], PROBE_PLACEMENT_LIMIT);
        if (n <= 1 || n > PROBE_PLACEMENT_LIMIT) continue;
        const placements = enumeratePlacements(line, clues[index]);
        const survivors = [];
        for (const p of placements) {
          const t = trialPlacement(puzzle, grid, kind, index, p);
          if (work.exhausted) return 'stuck';
          if (t === null) continue;
          if (t.status === 'solved') {
            grid.set(t.grid);
            return 'solved';
          }
          survivors.push(t.grid);
        }
        if (survivors.length === 0) return 'contradiction';
        if (survivors.length === placements.length) continue;
        if (survivors.length === 1) {
          grid.set(survivors[0]);
          moved = true;
          status = propagate(puzzle, grid);
          if (status !== 'stuck') return status;
          continue;
        }
        // Set every cell the survivors agree on.
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const v = survivors[0][i];
          if (v === UNKNOWN) continue;
          let agree = true;
          for (let s = 1; s < survivors.length; s++) {
            if (survivors[s][i] !== v) {
              agree = false;
              break;
            }
          }
          if (agree) {
            grid[i] = v;
            moved = true;
          }
        }
        if (moved) {
          status = propagate(puzzle, grid);
          if (status !== 'stuck') return status;
        }
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// Probe single cells, all of them: for each unknown cell, try it filled and
// empty, each time propagating from that cell's row and column. A value that
// contradicts is ruled out, and the surviving trial's whole propagated grid
// is adopted, since every cell it sets follows from the value that must
// hold. When both values survive, the cells their propagations agree on are
// set. Passes repeat until a full pass moves nothing. This is the dearest
// step, so it runs at the search root, where it shrinks the puzzle most.
// Returns 'solved', 'stuck' or 'contradiction'; `grid` changes in place.
function probeCells(puzzle, grid) {
  const W = puzzle.width;
  let status = propagate(puzzle, grid);
  if (status !== 'stuck') return status;
  for (let pass = 0; pass < 200; pass++) {
    if (work.exhausted) return 'stuck';
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work.exhausted) return 'stuck';
      if (grid[cell] !== UNKNOWN) continue;
      const y = Math.floor(cell / W);
      const x = cell % W;
      const trials = [];
      let solved = null;
      for (const value of [FILLED, EMPTY]) {
        const next = grid.slice();
        next[cell] = value;
        const s = propagate(puzzle, next, y, x);
        if (work.exhausted) return 'stuck';
        if (s === 'solved') {
          solved = next;
          break;
        }
        if (s !== 'contradiction') trials.push(next);
      }
      if (solved !== null) {
        grid.set(solved);
        return 'solved';
      }
      if (trials.length === 0) return 'contradiction';
      if (trials.length === 1) {
        grid.set(trials[0]);
        moved = true;
        continue;
      }
      let cellMoved = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = trials[0][i];
        if (v !== UNKNOWN && v === trials[1][i]) {
          grid[i] = v;
          moved = true;
          cellMoved = true;
        }
      }
      if (cellMoved) {
        status = propagate(puzzle, grid);
        if (status !== 'stuck') return status;
      }
    }
    if (!moved) return 'stuck';
    status = propagate(puzzle, grid);
    if (status !== 'stuck') return status;
  }
  return 'stuck';
}

// The tightest line to branch on: the row or column with the fewest
// consistent placements (more than one), breaking ties by fewer unknown
// cells, then rows before columns, then the lower index. Returns the line's
// kind ('row' or 'col'), its index, its placement count, and its first
// unknown cell, which the single-cell fallback branches on.
function chooseBranch(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const cap = PLACEMENT_BRANCH_LIMIT + 1;
  const lineLen = W > H ? W : H;
  const buf = new Int8Array(lineLen);
  let best = null;
  const consider = (kind, index) => {
    readLine(puzzle, grid, kind, index, buf);
    const len = kind === 'row' ? W : H;
    const line = buf.subarray(0, len);
    let unknown = 0;
    let first = -1;
    for (let i = 0; i < len; i++) {
      if (line[i] === UNKNOWN) {
        unknown++;
        if (first < 0) first = i;
      }
    }
    if (unknown === 0) return;
    const count = countPlacements(line, kind === 'row' ? puzzle.rows[index] : puzzle.cols[index], cap);
    if (count <= 1) return;
    if (
      best === null ||
      count < best.count ||
      (count === best.count && unknown < best.unknown)
    ) {
      best = { kind, index, count, unknown, first };
    }
  };
  for (let y = 0; y < H; y++) consider('row', y);
  for (let x = 0; x < W; x++) consider('col', x);
  return best;
}

// ---------------------------------------------------------------------------
// Searching.
// ---------------------------------------------------------------------------

// Depth-first search for one solution. `grid` is changed in place on
// success, when it holds the solution. Every node probes by placements, and
// the search branches on the placements of the tightest line (or on one cell
// of it when it has too many placements to list). Returns true on success;
// when the work budget runs out the grid is left partial and the caller
// answers with it anyway (a valid, if unscored, grid).
function search(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const step = (g) => {
    if (work.exhausted) return false;
    const status = probeGrid(puzzle, g);
    if (work.exhausted) return false;
    if (status === 'solved') {
      grid.set(g);
      return true;
    }
    if (status === 'contradiction') return false;
    const branch = chooseBranch(puzzle, g);
    if (branch === null) return false;
    if (branch.count <= PLACEMENT_BRANCH_LIMIT) {
      const lineLen = branch.kind === 'row' ? W : H;
      const cells = new Int8Array(lineLen);
      readLine(puzzle, g, branch.kind, branch.index, cells);
      const clue =
        branch.kind === 'row' ? puzzle.rows[branch.index] : puzzle.cols[branch.index];
      const placements = enumeratePlacements(cells, clue);
      for (const p of placements) {
        const next = g.slice();
        writeLine(puzzle, next, branch.kind, branch.index, p);
        if (step(next)) return true;
        if (work.exhausted) return false;
      }
      return false;
    }
    // Too many placements to list: branch on one cell of the tightest line,
    // filled first, then empty.
    const cell =
      branch.kind === 'row'
        ? branch.index * W + branch.first
        : branch.first * W + branch.index;
    for (const value of [FILLED, EMPTY]) {
      const next = g.slice();
      next[cell] = value;
      if (step(next)) return true;
      if (work.exhausted) return false;
    }
    return false;
  };
  return step(grid.slice());
}

// Solve one puzzle. The returned grid is a solution when one was found, and
// the best partial grid otherwise (unknown cells written empty by gridText,
// so the answer is always in the stated format).
function solvePuzzle(puzzle) {
  // This puzzle's share of the work: its own cap, or what is left of the
  // whole run's cap, whichever is smaller.
  work.limit = Math.min(WORK_TOTAL, work.lineSolves + WORK_PER_PUZZLE);
  work.exhausted = false;
  const grid = new Int8Array(puzzle.width * puzzle.height);
  let status = propagate(puzzle, grid);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return grid;
  status = probeGrid(puzzle, grid);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return grid;
  if (!work.exhausted) {
    status = probeCells(puzzle, grid);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return grid;
  }
  if (!work.exhausted) {
    const found = search(puzzle, grid);
    if (found) return grid;
  }
  // The search works on copies, so `grid` still holds the propagated and
  // probed partial grid: answer with that.
  return grid;
}

// The entry point: every instance under the input directory, smallest first
// so the easy puzzles are banked before the hard ones, each answered in its
// own output directory.
const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(inputDir).sort();
const puzzles = ids.map((id) => {
  const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle, area: puzzle.width * puzzle.height };
});
puzzles.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
for (const { id, puzzle } of puzzles) {
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
}
