// Nonogram solver entry: exact line solving by automaton DP, incremental
// propagation over dirty lines only, depth-first search with trail undo,
// and contradiction probing at the root. Work is budgeted in line solves
// (a deterministic function of puzzle size), never by the clock, so two
// runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- puzzle parsing ----------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (s) => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// ---------- line automaton ----------
// A state is (j, r): j blocks fully placed, r cells of block j placed so far
// (r = 0 means "between blocks", the next block to place is block j).
// State id = offset[j] + r, offset[j] = sum_{t<j} (clue[t] + 1).
// One extra terminal state id = offset[k] stands for (k, 0): all blocks done.

function buildLine(clue) {
  const k = clue.length;
  const offset = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) offset[j + 1] = offset[j] + clue[j] + 1;
  const nStates = offset[k] + 1; // includes terminal state
  const onEmpty = new Int32Array(nStates).fill(-1);
  const onFilled = new Int32Array(nStates).fill(-1);
  for (let j = 0; j < k; j++) {
    for (let r = 0; r <= clue[j]; r++) {
      const s = offset[j] + r;
      if (r === 0) onEmpty[s] = s; // stay in the gap before block j
      else if (r === clue[j]) onEmpty[s] = offset[j + 1]; // run closed, gap before next block
      if (r < clue[j]) onFilled[s] = s + 1;
    }
  }
  onEmpty[offset[k]] = offset[k]; // terminal state: trailing empties
  // Accepting after the last cell: terminal state, or last block's run just
  // completed exactly at the end of the line.
  const accept = new Uint8Array(nStates);
  accept[offset[k]] = 1;
  if (k > 0) accept[offset[k - 1] + clue[k - 1]] = 1;
  return { clue, nStates, onEmpty, onFilled, accept };
}

// ---------- solver ----------

class Solver {
  constructor(puzzle) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.grid = new Int8Array(this.W * this.H);
    this.rowLines = puzzle.rows.map(buildLine);
    this.colLines = puzzle.cols.map(buildLine);
    this.rowUnk = new Int32Array(this.H).fill(this.W);
    this.colUnk = new Int32Array(this.W).fill(this.H);
    this.totalUnk = this.W * this.H;
    this.trail = []; // cell indices set since start (old value always UNKNOWN)
    this.work = 0; // line solves spent
    this.budget = Infinity;
    this.outOfBudget = false;
    // Reusable scratch buffers for line DP, sized for the largest line.
    let maxL = Math.max(this.W, this.H);
    let maxS = 1;
    for (const l of this.rowLines) maxS = Math.max(maxS, l.nStates);
    for (const l of this.colLines) maxS = Math.max(maxS, l.nStates);
    this.maxL = maxL;
    this.maxS = maxS;
    // Reachable-state lists per position (stride maxS) plus counts, and a
    // scratch membership mark array. Only states actually reachable are
    // ever touched, which keeps each line solve near O(L * active states).
    this.fwdStore = new Int32Array((maxL + 1) * maxS);
    this.bwdStore = new Int32Array((maxL + 1) * maxS);
    this.fwdCnt = new Int32Array(maxL + 1);
    this.bwdCnt = new Int32Array(maxL + 1);
    this.mark = new Uint8Array(maxS);
    this.lineCells = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    // Scratch for probing: value deduced for a cell in the first trial,
    // tagged with a per-probe stamp so no clearing pass is needed.
    this.probeVal = new Int8Array(this.W * this.H);
    this.probeStamp = new Int32Array(this.W * this.H);
    this.probeTick = 0;
    // Worklist of dirty lines: encode row y as y, column x as H + x.
    // A line can be re-queued after being processed, so the queue is a
    // growable array consumed through a head index.
    this.queue = [];
    this.inQueue = new Uint8Array(this.W + this.H);
  }

  setCell(idx, value) {
    this.grid[idx] = value;
    this.trail.push(idx);
    const y = (idx / this.W) | 0;
    const x = idx - y * this.W;
    this.rowUnk[y]--;
    this.colUnk[x]--;
    this.totalUnk--;
  }

  undoTo(checkpoint) {
    const trail = this.trail;
    while (trail.length > checkpoint) {
      const idx = trail.pop();
      this.grid[idx] = UNKNOWN;
      const y = (idx / this.W) | 0;
      const x = idx - y * this.W;
      this.rowUnk[y]++;
      this.colUnk[x]++;
      this.totalUnk++;
    }
  }

  // Exact line solve: fills this.lineOut[0..L) with the value every valid
  // placement agrees on (UNKNOWN where placements disagree). Returns false
  // when no placement fits the known cells. Works with explicit lists of
  // reachable automaton states per position, forward and backward.
  solveLine(line, cells, L) {
    if (++this.work > this.budget) {
      this.outOfBudget = true;
      return false;
    }
    const { onEmpty, onFilled, accept } = line;
    const S = this.maxS;
    const fwdStore = this.fwdStore;
    const bwdStore = this.bwdStore;
    const fwdCnt = this.fwdCnt;
    const bwdCnt = this.bwdCnt;
    const mark = this.mark;
    // Forward pass: reachable states after each prefix.
    fwdStore[0] = 0; // state (0,0)
    fwdCnt[0] = 1;
    for (let i = 0; i < L; i++) {
      const c = cells[i];
      const srcBase = i * S;
      const dstBase = (i + 1) * S;
      const srcN = fwdCnt[i];
      let dstN = 0;
      for (let n = 0; n < srcN; n++) {
        const s = fwdStore[srcBase + n];
        if (c !== FILLED) {
          const t = onEmpty[s];
          if (t >= 0 && !mark[t]) {
            mark[t] = 1;
            fwdStore[dstBase + dstN++] = t;
          }
        }
        if (c !== EMPTY) {
          const t = onFilled[s];
          if (t >= 0 && !mark[t]) {
            mark[t] = 1;
            fwdStore[dstBase + dstN++] = t;
          }
        }
      }
      for (let n = 0; n < dstN; n++) mark[fwdStore[dstBase + n]] = 0;
      fwdCnt[i + 1] = dstN;
      if (dstN === 0) return false;
    }
    // Seed the backward pass with accepting states reachable at the end.
    const endBase = L * S;
    let endN = 0;
    for (let n = 0; n < fwdCnt[L]; n++) {
      const s = fwdStore[endBase + n];
      if (accept[s]) bwdStore[endBase + endN++] = s;
    }
    if (endN === 0) return false;
    bwdCnt[L] = endN;
    // Backward pass: states at position i that can still complete.
    for (let i = L - 1; i >= 0; i--) {
      const c = cells[i];
      const srcBase = i * S;
      const dstBase = (i + 1) * S;
      const dstN = bwdCnt[i + 1];
      for (let n = 0; n < dstN; n++) mark[bwdStore[dstBase + n]] = 1;
      let nOut = 0;
      const srcN = fwdCnt[i];
      for (let n = 0; n < srcN; n++) {
        const s = fwdStore[srcBase + n];
        let ok = false;
        if (c !== FILLED) {
          const t = onEmpty[s];
          if (t >= 0 && mark[t]) ok = true;
        }
        if (!ok && c !== EMPTY) {
          const t = onFilled[s];
          if (t >= 0 && mark[t]) ok = true;
        }
        if (ok) bwdStore[srcBase + nOut++] = s;
      }
      for (let n = 0; n < dstN; n++) mark[bwdStore[dstBase + n]] = 0;
      bwdCnt[i] = nOut;
      if (nOut === 0) return false;
    }
    // Per-cell possibilities from forward states x backward states.
    const out = this.lineOut;
    for (let i = 0; i < L; i++) {
      const c = cells[i];
      if (c !== UNKNOWN) {
        out[i] = c;
        continue;
      }
      const srcBase = i * S;
      const dstBase = (i + 1) * S;
      const dstN = bwdCnt[i + 1];
      for (let n = 0; n < dstN; n++) mark[bwdStore[dstBase + n]] = 1;
      let canF = false;
      let canE = false;
      const srcN = fwdCnt[i];
      for (let n = 0; n < srcN && !(canF && canE); n++) {
        const s = fwdStore[srcBase + n];
        if (!canE) {
          const t = onEmpty[s];
          if (t >= 0 && mark[t]) canE = true;
        }
        if (!canF) {
          const t = onFilled[s];
          if (t >= 0 && mark[t]) canF = true;
        }
      }
      for (let n = 0; n < dstN; n++) mark[bwdStore[dstBase + n]] = 0;
      if (!canF && !canE) return false;
      out[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
    }
    return true;
  }

  // Propagate from the seeded dirty lines to a fixed point. Returns false on
  // contradiction (or budget exhaustion, flagged in this.outOfBudget).
  // seedRows/seedCols are arrays of line indices (or null); allLines seeds
  // every line.
  propagate(seedRows, seedCols, allLines) {
    const { W, H, grid, queue, inQueue } = this;
    queue.length = 0;
    let qh = 0;
    const push = (code) => {
      if (!inQueue[code]) {
        inQueue[code] = 1;
        queue.push(code);
      }
    };
    if (allLines) {
      for (let y = 0; y < H; y++) push(y);
      for (let x = 0; x < W; x++) push(H + x);
    } else {
      if (seedRows) for (const y of seedRows) push(y);
      if (seedCols) for (const x of seedCols) push(H + x);
    }
    const cells = this.lineCells;
    const out = this.lineOut;
    while (qh < queue.length) {
      const code = queue[qh++];
      inQueue[code] = 0;
      if (code < H) {
        const y = code;
        if (this.rowUnk[y] === 0) {
          // Fully known row: verify it directly (cheap, and catches a row
          // completed by column solves since it was last queued).
          if (!this.checkFullRow(y)) return this.fail(qh);
          continue;
        }
        const base = y * W;
        for (let x = 0; x < W; x++) cells[x] = grid[base + x];
        if (!this.solveLine(this.rowLines[y], cells, W)) return this.fail(qh);
        for (let x = 0; x < W; x++) {
          if (out[x] !== cells[x]) {
            this.setCell(base + x, out[x]);
            push(H + x);
          }
        }
      } else {
        const x = code - H;
        if (this.colUnk[x] === 0) {
          if (!this.checkFullCol(x)) return this.fail(qh);
          continue;
        }
        for (let y = 0; y < H; y++) cells[y] = grid[y * W + x];
        if (!this.solveLine(this.colLines[x], cells, H)) return this.fail(qh);
        for (let y = 0; y < H; y++) {
          if (out[y] !== cells[y]) {
            this.setCell(y * W + x, out[y]);
            push(y);
          }
        }
      }
    }
    return true;
  }

  fail(qh) {
    // Clear in-queue flags for lines still queued so the next propagate
    // call starts clean.
    for (let i = qh; i < this.queue.length; i++) this.inQueue[this.queue[i]] = 0;
    return false;
  }

  checkFullRow(y) {
    const { W, grid } = this;
    const clue = this.rowLines[y].clue;
    let j = 0;
    let run = 0;
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === FILLED) run++;
      else if (run > 0) {
        if (clue[j++] !== run) return false;
        run = 0;
      }
    }
    if (run > 0 && clue[j++] !== run) return false;
    return j === clue.length;
  }

  checkFullCol(x) {
    const { W, H, grid } = this;
    const clue = this.colLines[x].clue;
    let j = 0;
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        if (clue[j++] !== run) return false;
        run = 0;
      }
    }
    if (run > 0 && clue[j++] !== run) return false;
    return j === clue.length;
  }

  verify() {
    for (let y = 0; y < this.H; y++) if (!this.checkFullRow(y)) return false;
    for (let x = 0; x < this.W; x++) if (!this.checkFullCol(x)) return false;
    return true;
  }

  // Pick the branch cell: in the line with the fewest unknowns, the cell
  // whose perpendicular line has the fewest unknowns. Deterministic ties
  // break toward rows before columns, then lowest index.
  pickBranchCell() {
    const { W, H, grid, rowUnk, colUnk } = this;
    let bestLine = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < H; y++) {
      const n = rowUnk[y];
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      const n = colUnk[x];
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return -1;
    let bestCell = -1;
    let bestPerp = Infinity;
    if (bestIsRow) {
      const y = bestLine;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[base + x] === UNKNOWN && colUnk[x] < bestPerp) {
          bestPerp = colUnk[x];
          bestCell = base + x;
        }
      }
    } else {
      const x = bestLine;
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (grid[idx] === UNKNOWN && rowUnk[y] < bestPerp) {
          bestPerp = rowUnk[y];
          bestCell = idx;
        }
      }
    }
    return bestCell;
  }

  // Probing: try both values (propagation only) on unknown cells in lines
  // with at most maxLineUnk unknowns; a value that contradicts forces the
  // other, and cells both trials deduce alike are set. Repeats until a full
  // pass forces nothing or the work cap is spent.
  // Returns 'solved' | 'contradiction' | 'stuck'.
  probePass(maxLineUnk, workCap) {
    const { W, H, grid, rowUnk, colUnk } = this;
    const workStart = this.work;
    let forced = true;
    while (forced) {
      forced = false;
      // Candidate cells, most constrained first: by (row unknowns + column
      // unknowns, index), snapshotted at the start of the pass.
      const cand = [];
      for (let y = 0; y < H; y++) {
        if (rowUnk[y] === 0 || rowUnk[y] > maxLineUnk) continue;
        const base = y * W;
        for (let x = 0; x < W; x++) {
          if (grid[base + x] === UNKNOWN) cand.push(base + x);
        }
      }
      cand.sort((a, b) => {
        const ay = (a / W) | 0;
        const by = (b / W) | 0;
        const ka = rowUnk[ay] + colUnk[a - ay * W];
        const kb = rowUnk[by] + colUnk[b - by * W];
        return ka - kb || a - b;
      });
      for (const cell of cand) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - workStart > workCap || this.outOfBudget) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell - y * W;
        // Try FILLED, remembering every cell the trial deduces.
        let cp = this.trail.length;
        this.setCell(cell, FILLED);
        let okF = this.propagate([y], [x], false);
        const solvedF = okF && this.totalUnk === 0;
        if (solvedF) return 'solved';
        const tick = ++this.probeTick;
        if (okF) {
          for (let i = cp; i < this.trail.length; i++) {
            const idx = this.trail[i];
            this.probeStamp[idx] = tick;
            this.probeVal[idx] = grid[idx];
          }
        }
        this.undoTo(cp);
        if (this.outOfBudget) return 'stuck';
        if (!okF) {
          // FILLED impossible: force EMPTY.
          this.setCell(cell, EMPTY);
          if (!this.propagate([y], [x], false)) return this.outOfBudget ? 'stuck' : 'contradiction';
          if (this.totalUnk === 0) return 'solved';
          forced = true;
          continue;
        }
        // Try EMPTY; cells both trials deduce the same way are forced.
        cp = this.trail.length;
        this.setCell(cell, EMPTY);
        let okE = this.propagate([y], [x], false);
        const solvedE = okE && this.totalUnk === 0;
        if (solvedE) return 'solved';
        let common = null;
        if (okE) {
          common = [];
          for (let i = cp; i < this.trail.length; i++) {
            const idx = this.trail[i];
            if (idx !== cell && this.probeStamp[idx] === tick && this.probeVal[idx] === grid[idx]) {
              common.push(idx, grid[idx]);
            }
          }
        }
        this.undoTo(cp);
        if (this.outOfBudget) return 'stuck';
        if (!okE) {
          this.setCell(cell, FILLED);
          if (!this.propagate([y], [x], false)) return this.outOfBudget ? 'stuck' : 'contradiction';
          if (this.totalUnk === 0) return 'solved';
          forced = true;
        } else if (common !== null && common.length > 0) {
          const seedRows = [];
          const seedCols = [];
          for (let i = 0; i < common.length; i += 2) {
            const idx = common[i];
            if (grid[idx] === UNKNOWN) {
              this.setCell(idx, common[i + 1]);
              const cy = (idx / W) | 0;
              seedRows.push(cy);
              seedCols.push(idx - cy * W);
            }
          }
          if (!this.propagate(seedRows, seedCols, false)) return this.outOfBudget ? 'stuck' : 'contradiction';
          if (this.totalUnk === 0) return 'solved';
          forced = true;
        }
      }
    }
    return 'stuck';
  }

  dfs(probeUnkMax, probeWorkCap) {
    if (this.outOfBudget) return false;
    if (this.totalUnk === 0) return this.verify();
    // Probing pays off once the grid is fairly settled; on a loose grid it
    // burns work without forcing anything, so skip it there.
    if (this.totalUnk <= probeUnkMax) {
      const r = this.probePass(1000000, probeWorkCap);
      if (r === 'solved') return this.verify();
      if (r === 'contradiction' || this.outOfBudget) return false;
      if (this.totalUnk === 0) return this.verify();
    }
    const cell = this.pickBranchCell();
    if (cell < 0) return this.verify();
    const y = (cell / this.W) | 0;
    const x = cell - y * this.W;
    // Value order: try the value the row's clue density favours first.
    let sum = 0;
    for (const v of this.rowLines[y].clue) sum += v;
    const first = sum * 2 >= this.W ? FILLED : EMPTY;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const cp = this.trail.length;
      this.setCell(cell, v);
      if (this.propagate([y], [x], false) && this.dfs(probeUnkMax, probeWorkCap)) {
        return true;
      }
      this.undoTo(cp);
      if (this.outOfBudget) return false;
    }
    return false;
  }

  // Solve within the given line-solve budget: root propagation, a root
  // probing phase (the main engine on loose puzzles), then DFS. Returns a
  // full solution when solved, else the root partial grid.
  solve(budget, rootProbeCap, probeUnkMax, probeWorkCap) {
    this.budget = budget;
    if (!this.propagate(null, null, true)) {
      return { grid: this.grid, solved: false };
    }
    if (this.totalUnk === 0) {
      return { grid: this.grid, solved: this.verify() };
    }
    const pr = this.probePass(1000000, rootProbeCap);
    if (pr === 'solved') return { grid: this.grid, solved: this.verify() };
    if (pr === 'contradiction') return { grid: this.grid, solved: false };
    if (this.totalUnk === 0) {
      return { grid: this.grid, solved: this.verify() };
    }
    const rootCheckpoint = this.trail.length;
    const rootGrid = this.grid.slice();
    const solved = this.dfs(probeUnkMax, probeWorkCap);
    if (solved) return { grid: this.grid, solved: true };
    // Fall back to the root partial grid (valid format, unknowns as '.').
    this.undoTo(rootCheckpoint);
    this.grid.set(rootGrid);
    return { grid: this.grid, solved: false };
  }
}

// Deterministic per-puzzle work budget (line solves), a function of size.
// Measured throughput is roughly 20k-55k line solves/sec (longer lines are
// slower), so the budgets below sum to at most ~340k line solves over a
// 10-puzzle set, keeping even an all-unsolved set near 15 s locally.
function budgetFor(width, height) {
  const cells = width * height;
  if (cells <= 900) return 10000;
  if (cells <= 2500) return 100000;
  return 25000;
}

function probeParamsFor(width, height) {
  const cells = width * height;
  if (cells <= 900) return { rootCap: 8000, unkMax: 800, workCap: 3000 };
  if (cells <= 2500) return { rootCap: 85000, unkMax: 800, workCap: 4000 };
  return { rootCap: 20000, unkMax: 800, workCap: 4000 };
}

function solvePuzzle(puzzle) {
  const solver = new Solver(puzzle);
  const pp = probeParamsFor(puzzle.width, puzzle.height);
  const { grid } = solver.solve(budgetFor(puzzle.width, puzzle.height), pp.rootCap, pp.unkMax, pp.workCap);
  return grid;
}

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    const base = y * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) row += grid[base + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// ---------- entry point ----------

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(inputDir).sort()) {
  const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  let out;
  try {
    const grid = solvePuzzle(puzzle);
    out = gridText(puzzle, grid);
  } catch {
    out = Array.from({ length: puzzle.height }, () => '.'.repeat(puzzle.width)).join('\n') + '\n';
  }
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), out);
}
