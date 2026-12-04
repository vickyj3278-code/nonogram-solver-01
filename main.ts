// Nonogram solver — make.fun "nonogram-solver-01-run-20261202".
//
// Contract: `node /bot/main.ts` (Node 22, no dependencies, repo <= 1 MiB).
// Input : MAKEFUN_INPUT_DIR (default /input)  — <id>/puzzle.txt per instance.
// Output: MAKEFUN_OUTPUT_DIR (default /output) — <id>/solution.txt per instance.
// One run answers the whole set inside a 60 s wall budget, deterministically:
// the search is budgeted purely by counted work, never by the clock, so two
// executions on the same set produce byte-identical output.
//
// puzzle.txt: "<width> <height>", then one line of block lengths per row
// (top to bottom), then one per column (left to right); an empty clue is
// written "0". Answer: one line per row, '#' filled, '.' empty.
//
// Method, in layers of increasing strength:
//   1. Line-consistency propagation: a forward/backward placement-count DP
//      over each row/column yields every cell some placement forces.
//   2. Cell probing: at every search node, each unknown cell is tried both
//      ways with full propagation; a value that contradicts is ruled out,
//      and the cells both trials agree on are set. This is what cracks the
//      puzzles line solving alone cannot finish.
//   3. Depth-first search: branch on the first unknown cell of the line
//      with the fewest unknown cells, trying the more likely value first
//      (by the line's placement counts).
//   4. Fallback: if a puzzle's deterministic work budget runs out, complete
//      the most-determined grid seen so far greedily, row by row, so the
//      answer still satisfies every row clue.

import { readFileSync, writeFileSync, readdirSync, statSync, mkdirSync, existsSync } from 'node:fs';
import { join, relative, dirname, basename } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Counts above this are indistinguishable for deduction (only zero versus
// non-zero matters) and good enough for ordering heuristics.
const COUNT_CAP = 1000000;

// ---------------------------------------------------------------------------
// Line analysis.
//
// analyze(cells, clue, n, k, out) — cells is an Int8Array of length n holding
// UNKNOWN/FILLED/EMPTY; clue is an array of k block lengths. Writes into out:
//   out.total  — number of placements consistent with the cells (capped).
//   out.fill[x]  — 1 when some consistent placement fills cell x.
//   out.empty[x] — 1 when some consistent placement leaves cell x empty.
// Returns false when no placement is consistent (contradiction).
//
// A forward DP counts the ways to place the first b blocks inside the first
// i cells; a backward DP counts the ways to place blocks b..k-1 from cell i
// on. A cell can be filled exactly when some block placement covering it has
// a live prefix before it and a live suffix after it; it can be empty exactly
// when some split of the blocks around it is live on both sides.
// ---------------------------------------------------------------------------
const MAXN = 128;
const MAXK = 128;
const fwd = new Int32Array((MAXN + 1) * (MAXK + 1));
const bwd = new Int32Array((MAXN + 1) * (MAXK + 1));

function analyze(cells, clue, n, k, out) {
  const W = MAXK + 1;
  // Prefix counts of EMPTY cells, for O(1) "block fits here" tests.
  const emp = out.emp;
  emp[0] = 0;
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (cells[i] === EMPTY ? 1 : 0);

  for (let i = 0; i <= n; i++) for (let b = 0; b <= k; b++) fwd[i * W + b] = 0;
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      const v = fwd[i * W + b];
      if (v === 0) continue;
      if (i < n && cells[i] !== FILLED) {
        const t = (i + 1) * W + b;
        const nv = fwd[t] + v;
        fwd[t] = nv > COUNT_CAP ? COUNT_CAP : nv;
      }
      if (b < k) {
        const L = clue[b];
        const e = i + L;
        if (e <= n && emp[e] - emp[i] === 0 && (e === n || cells[e] !== FILLED)) {
          const t = (e === n ? n : e + 1) * W + (b + 1);
          const nv = fwd[t] + v;
          fwd[t] = nv > COUNT_CAP ? COUNT_CAP : nv;
        }
      }
    }
  }
  for (let i = 0; i <= n; i++) for (let b = 0; b <= k; b++) bwd[i * W + b] = 0;
  bwd[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let b = k; b >= 0; b--) {
      let sum = 0;
      if (cells[i] !== FILLED) sum += bwd[(i + 1) * W + b];
      if (b < k) {
        const L = clue[b];
        const e = i + L;
        if (e <= n && emp[e] - emp[i] === 0 && (e === n || cells[e] !== FILLED)) {
          sum += e === n ? (b + 1 === k ? 1 : 0) : bwd[(e + 1) * W + (b + 1)];
        }
      }
      bwd[i * W + b] = sum > COUNT_CAP ? COUNT_CAP : sum;
    }
  }
  const total = fwd[n * W + k];
  out.total = total;
  if (total === 0) return false;

  const fill = out.fill;
  const empty = out.empty;
  for (let x = 0; x < n; x++) { fill[x] = 0; empty[x] = 0; }
  // Every live block placement contributes: its cells can be filled, and the
  // gap cell right after it (when there is one) can be empty. The fill
  // contribution goes through a difference array, so each placement costs
  // O(1) instead of O(block length).
  const diff = out.diff;
  for (let x = 0; x <= n; x++) diff[x] = 0;
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    for (let s = 0; s + L <= n; s++) {
      const before = fwd[s * W + b];
      if (before === 0) continue;
      const e = s + L;
      if (emp[e] - emp[s] !== 0) continue;
      if (e !== n && cells[e] === FILLED) continue;
      const after = e === n ? (b + 1 === k ? 1 : 0) : bwd[(e + 1) * W + (b + 1)];
      if (after === 0) continue;
      diff[s] += 1;
      diff[e] -= 1;
      if (e < n) empty[e] = 1;
    }
  }
  let acc = 0;
  for (let x = 0; x < n; x++) { acc += diff[x]; if (acc > 0) fill[x] = 1; }
  // A cell can be empty whenever some split of the blocks around it is live.
  for (let x = 0; x < n; x++) {
    if (cells[x] === FILLED) continue;
    for (let b = 0; b <= k; b++) {
      if (fwd[x * W + b] > 0 && bwd[(x + 1) * W + b] > 0) { empty[x] = 1; break; }
    }
  }
  return true;
}

// One reusable analysis output (plus the EMPTY prefix and fill diff scratch).
function makeAnalysis() {
  return { total: 0, fill: new Uint8Array(MAXN), empty: new Uint8Array(MAXN), emp: new Int32Array(MAXN + 1), diff: new Int32Array(MAXN + 1) };
}

// Apply every forced value of one line to its cells. Returns the positions
// that changed, or null on contradiction.
function deduceLine(cells, clue, analysis) {
  const n = cells.length;
  const k = clue.length;
  if (!analyze(cells, clue, n, k, analysis)) return null;
  const changed = [];
  for (let x = 0; x < n; x++) {
    if (cells[x] !== UNKNOWN) continue;
    if (analysis.fill[x] && !analysis.empty[x]) { cells[x] = FILLED; changed.push(x); }
    else if (analysis.empty[x] && !analysis.fill[x]) { cells[x] = EMPTY; changed.push(x); }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Enumerate every placement of one line consistent with its cells, up to a
// cap. Each placement is a full line of FILLED/EMPTY.
// ---------------------------------------------------------------------------
function placementsOfLine(cells, clue, cap) {
  const n = cells.length;
  const k = clue.length;
  const out = [];
  const a = new Int8Array(n).fill(EMPTY);
  const filP = new Int32Array(n + 1);
  const empP = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    filP[i + 1] = filP[i] + (cells[i] === FILLED ? 1 : 0);
    empP[i + 1] = empP[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const sufMin = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) sufMin[b] = sufMin[b + 1] + clue[b] + (b + 1 < k ? 1 : 0);
  function rec(b, from) {
    if (out.length >= cap) return;
    if (b === k) {
      const f = from > n ? n : from;
      if (filP[n] - filP[f] === 0) out.push(a.slice());
      return;
    }
    const L = clue[b];
    const tail = b + 1 < k ? 1 + sufMin[b + 1] : 0;
    for (let s = from; s + L + tail <= n; s++) {
      if (filP[s] - filP[from] > 0) break;
      if (empP[s + L] - empP[s] > 0) continue;
      if (s + L < n && cells[s + L] === FILLED) continue;
      for (let x = s; x < s + L; x++) a[x] = FILLED;
      rec(b + 1, s + L + 1);
      for (let x = s; x < s + L; x++) a[x] = EMPTY;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Work accounting. Every line analysis costs (n+1)*(k+1) units; every
// placement enumeration costs its own share. The whole run is budgeted in
// these units, which makes the output independent of machine speed.
// ---------------------------------------------------------------------------
const work = { spent: 0, cap: 0, exceeded: false };
function charge(units) {
  work.spent += units;
  if (work.spent > work.cap) work.exceeded = true;
}

// ---------------------------------------------------------------------------
// Propagation. Lines are rows 0..H-1 and columns H..H+W-1. propagate() runs
// a worklist of affected lines to a fixed point. Returns false on
// contradiction, otherwise the list of line ids in which a cell changed.
// ---------------------------------------------------------------------------
// propagate() scratch, reused across calls (propagate is never re-entered).
const propInQueue = new Uint8Array(512);
const propTouched = new Uint8Array(512);
const propQueue = [];
const propLine = new Int8Array(MAXN);

function propagate(grid, W, H, rowClues, colClues, seedLines, analysis, collect) {
  const total = H + W;
  const inQueue = propInQueue;
  const touched = propTouched;
  const queue = propQueue;
  queue.length = 0;
  for (let i = 0; i < total; i++) { inQueue[i] = 0; touched[i] = 0; }
  let head = 0;
  const push = (id) => { if (!inQueue[id]) { inQueue[id] = 1; queue.push(id); } };
  if (seedLines) { for (const id of seedLines) push(id); }
  else { for (let i = 0; i < total; i++) push(i); }
  const line = propLine;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    const len = isRow ? W : H;
    const clue = isRow ? rowClues[idx] : colClues[idx];
    for (let i = 0; i < len; i++) line[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    charge((len + 1) * (clue.length + 1));
    if (work.exceeded) return 'budget';
    const changed = deduceLine(line.subarray(0, len), clue, analysis);
    if (changed === null) return false;
    for (const pos of changed) {
      if (isRow) {
        grid[idx * W + pos] = line[pos];
        if (collect) collect.push(idx * W + pos);
        push(H + pos);
      } else {
        grid[pos * W + idx] = line[pos];
        if (collect) collect.push(pos * W + idx);
        push(pos);
      }
      touched[id] = 1;
      touched[isRow ? H + pos : pos] = 1;
    }
  }
  const changedLines = [];
  for (let i = 0; i < total; i++) if (touched[i]) changedLines.push(i);
  return changedLines;
}

function countUnknown(grid) {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

// ---------------------------------------------------------------------------
// Cell probing. For every unknown cell (row-major order), try both values
// with propagation on a copy. A value that contradicts is ruled out and the
// whole surviving trial grid is adopted; cells both trials agree on are set.
// Repeats until a full pass moves nothing. Returns 'solved' | 'stuck' |
// false (contradiction) | 'budget'.
// ---------------------------------------------------------------------------
function probeCells(grid, W, H, rowClues, colClues, analysis, trialCap) {
  let trials = 0;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.exceeded) return 'budget';
      if (++trials > trialCap) return 'stuck';
      const r = (cell / W) | 0;
      const c = cell % W;
      const seeds = [r, H + c];
      const gA = grid.slice();
      gA[cell] = FILLED;
      const changedA = [];
      const a = propagate(gA, W, H, rowClues, colClues, seeds, analysis, changedA);
      if (a === 'budget') return 'budget';
      if (a !== false && countUnknown(gA) === 0) { grid.set(gA); return 'solved'; }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const changedB = [];
      const b = propagate(gB, W, H, rowClues, colClues, seeds, analysis, changedB);
      if (b === 'budget') return 'budget';
      if (b !== false && countUnknown(gB) === 0) { grid.set(gB); return 'solved'; }
      if (a === false && b === false) return false;
      if (a === false) {
        grid.set(gB);
        moved = true;
      } else if (b === false) {
        grid.set(gA);
        moved = true;
      } else {
        // Cells both trials agree on. Only cells a trial touched can agree:
        // collect them with a stamp array instead of allocating a Set.
        let stamp = probeCells.stamp + 1;
        probeCells.stamp = stamp;
        const seen = probeCells.seen;
        const touchedList = probeCells.touchedList;
        touchedList.length = 0;
        for (const i of changedA) {
          if (seen[i] !== stamp) { seen[i] = stamp; touchedList.push(i); }
        }
        for (const i of changedB) {
          if (seen[i] !== stamp) { seen[i] = stamp; touchedList.push(i); }
        }
        let changed = false;
        for (const i of touchedList) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) moved = true;
      }
    }
  }
  return 'stuck';
}
probeCells.stamp = 0;
probeCells.seen = new Int32Array(16384);
probeCells.touchedList = [];

// ---------------------------------------------------------------------------
// Exact search: at every node, propagate and then probe every unknown cell
// both ways; branch on the most balanced cell of the line with the fewest
// unknown cells, trying the more likely value first (by the line's placement
// counts). `best` tracks the most-determined grid seen, for the fallback.
// ---------------------------------------------------------------------------
const TRIAL_CAP_PER_NODE = 200000;

function searchSolve(W, H, rowClues, colClues, grid0, nodeCap, analysis) {
  const budget = { nodes: 0, cap: nodeCap };
  const best = { unknown: Infinity, grid: null };
  const lineBuf = new Int8Array(Math.max(W, H));

  function dfs(grid) {
    if (work.exceeded || ++budget.nodes > budget.cap) return null;
    const g = grid.slice();
    const status = probeCells(g, W, H, rowClues, colClues, analysis, TRIAL_CAP_PER_NODE);
    if (status === false || status === 'budget') return null;
    if (status === 'solved') return g;
    const unknown = countUnknown(g);
    if (unknown < best.unknown) { best.unknown = unknown; best.grid = g.slice(); }
    if (unknown === 0) return g;

    // Branch cell: the first unknown cell of the line (row or column) with
    // the fewest unknown cells.
    let branch = -1;
    let branchCount = Infinity;
    let branchIsRow = true;
    let branchIdx = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < branchCount) { branchCount = n; branch = first; branchIsRow = true; branchIdx = y; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < branchCount) { branchCount = n; branch = first; branchIsRow = false; branchIdx = x; }
    }
    if (branch < 0) return null;

    // Order the two values by the branch line's placement counts: the value
    // more placements agree on goes first.
    let firstValue = FILLED;
    const len = branchIsRow ? W : H;
    const clue = branchIsRow ? rowClues[branchIdx] : colClues[branchIdx];
    for (let i = 0; i < len; i++) lineBuf[i] = branchIsRow ? g[branchIdx * W + i] : g[i * W + branchIdx];
    charge((len + 1) * (clue.length + 1));
    if (!work.exceeded && analyze(lineBuf.subarray(0, len), clue, len, clue.length, analysis)) {
      const pos = branchIsRow ? branch % W : (branch / W) | 0;
      const cover = analysis.fill[pos];
      const total = analysis.total;
      firstValue = cover * 2 >= total ? FILLED : EMPTY;
    }
    for (const value of [firstValue, firstValue === FILLED ? EMPTY : FILLED]) {
      const g2 = g.slice();
      g2[branch] = value;
      const solved = dfs(g2);
      if (solved !== null) return solved;
      if (work.exceeded || budget.nodes > budget.cap) return null;
    }
    return null;
  }

  const solved = dfs(grid0);
  searchSolve.best = best;
  searchSolve.nodes = budget.nodes;
  return solved;
}

// Greedy completion, used only as a fallback answer: for each row in order,
// take its first placement consistent with the row's current cells. The
// result always satisfies every row clue (columns may be off).
function greedyComplete(W, H, rowClues, grid0) {
  const out = new Int8Array(grid0);
  const line = new Int8Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) line[c] = out[r * W + c];
    const placements = placementsOfLine(line, rowClues[r], 1);
    if (placements.length > 0) {
      for (let c = 0; c < W; c++) out[r * W + c] = placements[0][c];
    }
  }
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return out;
}

function solvePuzzle(puzzle, nodeCap, probeBudget, analysis) {
  const { W, H, rowClues, colClues } = puzzle;
  const dbg = process.env.MAKEFUN_DEBUG ? (m) => console.error(`  [${W}x${H}] ${m} (work=${work.spent})`) : () => {};
  const grid = new Int8Array(W * H);
  const prop = propagate(grid, W, H, rowClues, colClues, undefined, analysis);
  if (prop === false) return { grid, complete: false };
  if (prop === 'budget') return { grid: greedyComplete(W, H, rowClues, grid), complete: false };
  dbg(`after propagate: unknown=${countUnknown(grid)}`);
  if (countUnknown(grid) === 0) return { grid, complete: true };
  const solved = searchSolve(W, H, rowClues, colClues, grid, nodeCap, analysis);
  dbg(`after search: ${solved !== null ? 'SOLVED' : 'unsolved'} bestUnknown=${searchSolve.best !== null ? searchSolve.best.unknown : '?'} nodes=${searchSolve.nodes}`);
  if (solved !== null) return { grid: solved, complete: true };
  const base = searchSolve.best !== null && searchSolve.best.grid !== null ? searchSolve.best.grid : grid;
  return { grid: greedyComplete(W, H, rowClues, base), complete: false };
}

// ---------------------------------------------------------------------------
// puzzle.txt parsing (tolerant about separators and empty clues).
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const rawLines = text.split(/\r?\n/);
  const tokenLines = rawLines.map((ln) =>
    ln.split(/[\s,;]+/).filter((t) => t.length > 0).map((t) => parseInt(t, 10))
  );
  let lo = 0;
  let hi = tokenLines.length;
  while (lo < hi && tokenLines[lo].length === 0) lo++;
  while (hi > lo && tokenLines[hi - 1].length === 0) hi--;
  const lines = tokenLines.slice(lo, hi);
  if (lines.length === 0) return null;

  let W;
  let H;
  let clueLines;
  if (lines[0].length >= 2) {
    W = lines[0][0]; H = lines[0][1];
    clueLines = lines.slice(1);
  } else if (lines.length >= 2 && lines[0].length === 1 && lines[1].length === 1) {
    W = lines[0][0]; H = lines[1][0];
    clueLines = lines.slice(2);
  } else {
    return null;
  }
  if (!(W > 0 && H > 0)) return null;

  let clues = null;
  if (clueLines.length === H + W) {
    clues = clueLines.map((toks) => (toks.length === 1 && toks[0] === 0 ? [] : toks.slice()));
  } else {
    const flat = [];
    for (const toks of clueLines) for (const t of toks) flat.push(t);
    const parsed = [];
    let p = 0;
    let ok = true;
    for (let i = 0; i < H + W; i++) {
      if (p >= flat.length) { ok = false; break; }
      const cnt = flat[p++];
      if (cnt < 0 || p + cnt > flat.length) { ok = false; break; }
      parsed.push(flat.slice(p, p + cnt));
      p += cnt;
    }
    if (ok && p === flat.length) clues = parsed;
  }
  if (clues === null) return null;
  const norm = (clue) => clue.filter((v) => Number.isFinite(v) && v > 0);
  return { W, H, rowClues: clues.slice(0, H).map(norm), colClues: clues.slice(H, H + W).map(norm) };
}

function gridToText(grid, W, H) {
  const rows = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Driver. Puzzles are solved smallest-first so cheap points are banked
// before the big ones draw on the shared work pool; each puzzle's cap is
// its area share of the work still left.
// ---------------------------------------------------------------------------
function collectPuzzleFiles(inputDir) {
  const found = [];
  const walk = (dir) => {
    const entries = readdirSync(dir).sort();
    for (const name of entries) {
      if (name.startsWith('.')) continue;
      const full = join(dir, name);
      const st = statSync(full);
      if (st.isDirectory()) walk(full);
      else if (st.isFile()) found.push(full);
    }
  };
  const st = statSync(inputDir);
  if (st.isFile()) found.push(inputDir);
  else walk(inputDir);
  return found;
}

// Total deterministic work for one whole-set run. Calibrated so the practice
// set runs in roughly a third of the 60 s wall on this machine, leaving room
// for a harder scored set and a slower grader.
const TOTAL_WORK = 600000000;
const NODE_CAP = 40000;
const PROBE_BUDGET = 4000;

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || process.argv[2] || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || process.argv[3] || '/output';
  if (!existsSync(inputDir)) return;
  let files;
  try { files = collectPuzzleFiles(inputDir); } catch { return; }
  if (files.length === 0) return;
  mkdirSync(outputDir, { recursive: true });
  const inputRoot = statSync(inputDir).isFile() ? dirname(inputDir) : inputDir;
  const analysis = makeAnalysis();

  const jobs = [];
  for (const file of files) {
    let puzzle = null;
    try { puzzle = parsePuzzle(readFileSync(file, 'utf8')); } catch { puzzle = null; }
    if (puzzle === null) continue;
    const rel = relative(inputRoot, file);
    const relDir = dirname(rel);
    const base = basename(rel);
    const outDir = relDir === '.' ? outputDir : join(outputDir, relDir);
    mkdirSync(outDir, { recursive: true });
    const outFile = base === 'puzzle.txt'
      ? join(outDir, 'solution.txt')
      : join(outDir, base.replace(/\.[^.]*$/, '') + '.solution.txt');
    jobs.push({ puzzle, outFile, area: puzzle.W * puzzle.H });
  }
  jobs.sort((a, b) => a.area - b.area || (a.outFile < b.outFile ? -1 : 1));

  work.cap = TOTAL_WORK;
  let remainingArea = 0;
  for (const j of jobs) remainingArea += j.area;
  for (const job of jobs) {
    const share = Math.floor((work.cap - work.spent) * job.area / remainingArea);
    remainingArea -= job.area;
    const savedCap = work.cap;
    work.cap = work.spent + Math.max(share, 1000000);
    work.exceeded = false;
    // Solve transposed when that gives fewer rows to branch on.
    let result;
    if (job.puzzle.H > job.puzzle.W) {
      const t = solvePuzzle(
        { W: job.puzzle.H, H: job.puzzle.W, rowClues: job.puzzle.colClues, colClues: job.puzzle.rowClues },
        NODE_CAP, PROBE_BUDGET, analysis,
      );
      const grid = new Int8Array(job.puzzle.W * job.puzzle.H);
      for (let r = 0; r < job.puzzle.H; r++) {
        for (let c = 0; c < job.puzzle.W; c++) grid[r * job.puzzle.W + c] = t.grid[c * job.puzzle.H + r];
      }
      result = { grid, complete: t.complete };
    } else {
      result = solvePuzzle(job.puzzle, NODE_CAP, PROBE_BUDGET, analysis);
    }
    work.cap = savedCap;
    if (work.spent >= savedCap) work.exceeded = true;
    writeFileSync(job.outFile, gridToText(result.grid, job.puzzle.W, job.puzzle.H));
  }
}

main();
