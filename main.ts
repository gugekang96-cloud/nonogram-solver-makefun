import * as fs from 'node:fs';
import * as path from 'node:path';

// --- Deterministic PRNG & Hash (seeded strictly from puzzle content) ---
function fnv1a(W, H, rowClues, colClues) {
  let h = 2166136261 >>> 0;
  const mix = (v) => {
    h ^= v >>> 0;
    h = Math.imul(h, 16777619) >>> 0;
  };
  mix(W);
  mix(H);
  for (let r = 0; r < H; r++) {
    const c = rowClues[r];
    mix(c.length + 1000);
    for (let i = 0; i < c.length; i++) mix(c[i]);
  }
  for (let col = 0; col < W; col++) {
    const c = colClues[col];
    mix(c.length + 2000);
    for (let i = 0; i < c.length; i++) mix(c[i]);
  }
  return h >>> 0;
}

function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function luby(i) {
  let size = 1;
  let seq = 0;
  while (size < i + 1) {
    seq++;
    size = 2 * size + 1;
  }
  while (size - 1 !== i) {
    size = (size - 1) >>> 1;
    seq--;
    i = i % size;
  }
  return 1 << seq;
}

// --- 1-Step Unambiguous Nonogram Line DFA ---
function buildLine(id, isRow, len, start, step, clues) {
  const K = clues.length;
  let sumB = 0;
  for (let i = 0; i < K; i++) sumB += clues[i];
  const S = K === 0 ? 1 : sumB + K;
  const slack = len - (S - 1);

  const stayW = new Uint8Array(S);
  const stepW = new Uint8Array(S);
  const stepB = new Uint8Array(S);

  if (K === 0) {
    stayW[0] = 1;
  } else {
    let s = 0;
    for (let k = 0; k < K; k++) {
      stayW[s] = 1;
      stepB[s] = 1;
      const b = clues[k];
      for (let j = 1; j < b; j++) {
        stepB[s + j] = 1;
      }
      const endState = s + b;
      if (k < K - 1) {
        stepW[endState] = 1;
        s = endState + 1;
      } else {
        stayW[endState] = 1;
      }
    }
  }

  const nw = (S + 31) >>> 5;
  const mStayW = new Int32Array(Math.max(3, nw));
  const mStepW = new Int32Array(Math.max(3, nw));
  const mStepB = new Int32Array(Math.max(3, nw));
  const mAcc = new Int32Array(Math.max(3, nw));

  for (let s = 0; s < S; s++) {
    const w = s >>> 5;
    const bit = 1 << (s & 31);
    if (stayW[s]) mStayW[w] |= bit;
    if (stepW[s]) mStepW[w] |= bit;
    if (stepB[s]) mStepB[w] |= bit;
  }
  const acc = S - 1;
  mAcc[acc >>> 5] |= 1 << (acc & 31);

  return {
    id,
    isRow,
    len,
    start,
    step,
    clues,
    sumB,
    S,
    slack,
    stayW,
    stepW,
    stepB,
    nw,
    stayW0: mStayW[0], stayW1: mStayW[1], stayW2: mStayW[2],
    stepW0: mStepW[0], stepW1: mStepW[1], stepW2: mStepW[2],
    stepB0: mStepB[0], stepB1: mStepB[1], stepB2: mStepB[2],
    acc0: mAcc[0], acc1: mAcc[1], acc2: mAcc[2],
    mStayW,
    mStepW,
    mStepB,
    mAcc,
  };
}

function checkLine(line, grid) {
  const { len, start, step, clues } = line;
  let k = 0;
  let run = 0;
  let idx = start;
  for (let i = 0; i < len; i++, idx += step) {
    if (grid[idx] === 1) {
      run++;
    } else if (run > 0) {
      if (k >= clues.length || clues[k] !== run) return false;
      k++;
      run = 0;
    }
  }
  if (run > 0) {
    if (k >= clues.length || clues[k] !== run) return false;
    k++;
  }
  return k === clues.length;
}

// --- Core Solver Engine ---
function createSolver(W, H, rowClues, colClues) {
  const N = W * H;
  const numLines = H + W;
  const lines = new Array(numLines);
  const maxDim = Math.max(W, H);
  let maxS = 1;
  let maxNw = 3;

  for (let r = 0; r < H; r++) {
    const ln = buildLine(r, true, W, r * W, 1, rowClues[r]);
    lines[r] = ln;
    if (ln.S > maxS) maxS = ln.S;
    if (ln.nw > maxNw) maxNw = ln.nw;
  }
  for (let c = 0; c < W; c++) {
    const ln = buildLine(H + c, false, H, c, W, colClues[c]);
    lines[H + c] = ln;
    if (ln.S > maxS) maxS = ln.S;
    if (ln.nw > maxNw) maxNw = ln.nw;
  }

  const grid = new Int8Array(N).fill(-1);
  const trail = new Int32Array(N);
  let trailLen = 0;

  const lineUnk = new Int32Array(numLines);
  const lineBlack = new Int32Array(numLines);
  const lineWeight = new Float64Array(numLines).fill(1.0);
  for (let r = 0; r < H; r++) lineUnk[r] = W;
  for (let c = 0; c < W; c++) lineUnk[H + c] = H;

  // Deterministic min-heap dirty queue
  const inQueue = new Uint8Array(numLines);
  const heapLine = new Int32Array(numLines + 1);
  const heapKey = new Float64Array(numLines + 1);
  let heapSize = 0;

  const linePriority = (id) => {
    const u = lineUnk[id];
    if (u === 0) return id * 1e-4;
    return (u + lines[id].slack) * 1024 + id;
  };

  function enqueue(id) {
    if (inQueue[id]) return;
    inQueue[id] = 1;
    let i = ++heapSize;
    const key = linePriority(id);
    while (i > 1) {
      const p = i >>> 1;
      if (heapKey[p] <= key) break;
      heapLine[i] = heapLine[p];
      heapKey[i] = heapKey[p];
      i = p;
    }
    heapLine[i] = id;
    heapKey[i] = key;
  }

  function dequeue() {
    const top = heapLine[1];
    inQueue[top] = 0;
    const lastId = heapLine[heapSize];
    const lastKey = heapKey[heapSize];
    heapSize--;
    if (heapSize > 0) {
      let i = 1;
      while (true) {
        const l = i << 1;
        if (l > heapSize) break;
        const r = l + 1;
        const c = r <= heapSize && heapKey[r] < heapKey[l] ? r : l;
        if (lastKey <= heapKey[c]) break;
        heapLine[i] = heapLine[c];
        heapKey[i] = heapKey[c];
        i = c;
      }
      heapLine[i] = lastId;
      heapKey[i] = lastKey;
    }
    return top;
  }

  function clearQueue() {
    for (let i = 1; i <= heapSize; i++) inQueue[heapLine[i]] = 0;
    heapSize = 0;
  }

  function assign(idx, val, skipLine = -1) {
    const cur = grid[idx];
    if (cur !== -1) return cur === val;
    grid[idx] = val;
    trail[trailLen++] = idx;
    const r = (idx / W) | 0;
    const c = idx - r * W;
    const colId = H + c;
    lineUnk[r]--;
    lineUnk[colId]--;
    if (val === 1) {
      lineBlack[r]++;
      lineBlack[colId]++;
    }
    if (r !== skipLine) enqueue(r);
    if (colId !== skipLine) enqueue(colId);
    return true;
  }

  function undoTo(savedLen) {
    while (trailLen > savedLen) {
      const idx = trail[--trailLen];
      const val = grid[idx];
      grid[idx] = -1;
      const r = (idx / W) | 0;
      const colId = H + (idx - r * W);
      lineUnk[r]++;
      lineUnk[colId]++;
      if (val === 1) {
        lineBlack[r]--;
        lineBlack[colId]--;
      }
    }
  }

  // Scratch buffers for exact 96-bit & general DFA
  const f0Arr = new Int32Array(maxDim + 1);
  const f1Arr = new Int32Array(maxDim + 1);
  const f2Arr = new Int32Array(maxDim + 1);

  const fGen = maxNw > 3 ? new Int32Array((maxDim + 1) * maxNw) : null;
  const bGen = maxNw > 3 ? new Int32Array(maxNw) : null;
  const cwGen = maxNw > 3 ? new Int32Array(maxNw) : null;
  const cbGen = maxNw > 3 ? new Int32Array(maxNw) : null;

  let totalWork = 0;

  function solveLine96(ln) {
    const {
      id, len, start, step,
      stayW0, stayW1, stayW2,
      stepW0, stepW1, stepW2,
      stepB0, stepB1, stepB2,
      acc0, acc1, acc2,
    } = ln;

    let c0 = 1, c1 = 0, c2 = 0;
    f0Arr[0] = 1; f1Arr[0] = 0; f2Arr[0] = 0;

    let idx = start;
    for (let i = 0; i < len; i++, idx += step) {
      const cell = grid[idx];
      let n0 = 0, n1 = 0, n2 = 0;
      if (cell !== 1) {
        const sw0 = c0 & stepW0, sw1 = c1 & stepW1, sw2 = c2 & stepW2;
        n0 = (c0 & stayW0) | (sw0 << 1);
        n1 = (c1 & stayW1) | (sw1 << 1) | (sw0 >>> 31);
        n2 = (c2 & stayW2) | (sw2 << 1) | (sw1 >>> 31);
      }
      if (cell !== 0) {
        const sb0 = c0 & stepB0, sb1 = c1 & stepB1, sb2 = c2 & stepB2;
        n0 |= sb0 << 1;
        n1 |= (sb1 << 1) | (sb0 >>> 31);
        n2 |= (sb2 << 1) | (sb1 >>> 31);
      }
      if ((n0 | n1 | n2) === 0) return false;
      c0 = n0; c1 = n1; c2 = n2;
      f0Arr[i + 1] = n0;
      f1Arr[i + 1] = n1;
      f2Arr[i + 1] = n2;
    }

    let b0 = c0 & acc0, b1 = c1 & acc1, b2 = c2 & acc2;
    if ((b0 | b1 | b2) === 0) return false;

    idx = start + (len - 1) * step;
    for (let i = len - 1; i >= 0; i--, idx -= step) {
      const br0 = (b0 >>> 1) | (b1 << 31);
      const br1 = (b1 >>> 1) | (b2 << 31);
      const br2 = b2 >>> 1;

      const cw0 = (b0 & stayW0) | (br0 & stepW0);
      const cw1 = (b1 & stayW1) | (br1 & stepW1);
      const cw2 = (b2 & stayW2) | (br2 & stepW2);

      const cb0 = br0 & stepB0;
      const cb1 = br1 & stepB1;
      const cb2 = br2 & stepB2;

      const p0 = f0Arr[i], p1 = f1Arr[i], p2 = f2Arr[i];
      const cell = grid[idx];

      if (cell === 0) {
        b0 = p0 & cw0; b1 = p1 & cw1; b2 = p2 & cw2;
        if ((b0 | b1 | b2) === 0) return false;
      } else if (cell === 1) {
        b0 = p0 & cb0; b1 = p1 & cb1; b2 = p2 & cb2;
        if ((b0 | b1 | b2) === 0) return false;
      } else {
        const w0 = p0 & cw0, w1 = p1 & cw1, w2 = p2 & cw2;
        const k0 = p0 & cb0, k1 = p1 & cb1, k2 = p2 & cb2;
        const hasW = (w0 | w1 | w2) !== 0;
        const hasB = (k0 | k1 | k2) !== 0;
        if (!hasW && !hasB) return false;
        if (hasW && !hasB) {
          assign(idx, 0, id);
          b0 = w0; b1 = w1; b2 = w2;
        } else if (!hasW && hasB) {
          assign(idx, 1, id);
          b0 = k0; b1 = k1; b2 = k2;
        } else {
          b0 = w0 | k0; b1 = w1 | k1; b2 = w2 | k2;
        }
      }
    }
    return true;
  }

  function solveLineGen(ln) {
    const { id, len, start, step, nw, mStayW, mStepW, mStepB, mAcc } = ln;
    for (let w = 0; w < nw; w++) fGen[w] = 0;
    fGen[0] = 1;

    let idx = start;
    for (let i = 0; i < len; i++, idx += step) {
      const cell = grid[idx];
      const curBase = i * nw;
      const nxtBase = curBase + nw;
      let any = 0;
      let carryW = 0;
      let carryB = 0;
      for (let w = 0; w < nw; w++) {
        const cv = fGen[curBase + w];
        let nv = 0;
        if (cell !== 1) {
          const sw = cv & mStepW[w];
          nv |= (cv & mStayW[w]) | (sw << 1) | carryW;
          carryW = sw >>> 31;
        }
        if (cell !== 0) {
          const sb = cv & mStepB[w];
          nv |= (sb << 1) | carryB;
          carryB = sb >>> 31;
        }
        fGen[nxtBase + w] = nv;
        any |= nv;
      }
      if (any === 0) return false;
    }

    let any = 0;
    const lastBase = len * nw;
    for (let w = 0; w < nw; w++) {
      const v = fGen[lastBase + w] & mAcc[w];
      bGen[w] = v;
      any |= v;
    }
    if (any === 0) return false;

    idx = start + (len - 1) * step;
    for (let i = len - 1; i >= 0; i--, idx -= step) {
      let carry = 0;
      for (let w = nw - 1; w >= 0; w--) {
        const bv = bGen[w];
        const br = (bv >>> 1) | carry;
        carry = bv << 31;
        cwGen[w] = (bv & mStayW[w]) | (br & mStepW[w]);
        cbGen[w] = br & mStepB[w];
      }
      const pBase = i * nw;
      const cell = grid[idx];
      let hasW = 0, hasB = 0;
      if (cell !== 1) {
        for (let w = 0; w < nw; w++) hasW |= fGen[pBase + w] & cwGen[w];
      }
      if (cell !== 0) {
        for (let w = 0; w < nw; w++) hasB |= fGen[pBase + w] & cbGen[w];
      }
      if (hasW === 0 && hasB === 0) return false;
      if (cell === -1) {
        if (hasW !== 0 && hasB === 0) {
          assign(idx, 0, id);
          for (let w = 0; w < nw; w++) bGen[w] = fGen[pBase + w] & cwGen[w];
        } else if (hasW === 0 && hasB !== 0) {
          assign(idx, 1, id);
          for (let w = 0; w < nw; w++) bGen[w] = fGen[pBase + w] & cbGen[w];
        } else {
          for (let w = 0; w < nw; w++) bGen[w] = fGen[pBase + w] & (cwGen[w] | cbGen[w]);
        }
      } else if (cell === 0) {
        for (let w = 0; w < nw; w++) bGen[w] = fGen[pBase + w] & cwGen[w];
      } else {
        for (let w = 0; w < nw; w++) bGen[w] = fGen[pBase + w] & cbGen[w];
      }
    }
    return true;
  }

  function propagate(recordWeight = false) {
    while (heapSize > 0) {
      const id = dequeue();
      const ln = lines[id];
      if (ln.slack < 0) {
        clearQueue();
        return false;
      }
      if (lineBlack[id] > ln.sumB || lineBlack[id] + lineUnk[id] < ln.sumB) {
        if (recordWeight) lineWeight[id] += 1.0;
        clearQueue();
        return false;
      }
      totalWork++;
      const ok = ln.S <= 96 ? solveLine96(ln) : solveLineGen(ln);
      if (!ok) {
        if (recordWeight) lineWeight[id] += 1.0;
        clearQueue();
        return false;
      }
    }
    return true;
  }

  function verifyCurrentGrid() {
    for (let i = 0; i < N; i++) {
      if (grid[i] !== 0 && grid[i] !== 1) return false;
    }
    for (let id = 0; id < numLines; id++) {
      if (!checkLine(lines[id], grid)) return false;
    }
    return true;
  }

  // --- Banded Exact Sum-Product Belief Propagation ---
  const bpF = new Float64Array((maxDim + 1) * maxS);
  const bpB1 = new Float64Array(maxS);
  const bpB2 = new Float64Array(maxS);
  const bpWW = new Float64Array(maxDim);
  const bpWB = new Float64Array(maxDim);
  const L_MAX = 12.0;

  function bpLine(ln, otherMsg, fieldArr, selfMsg, damping) {
    const { len, start, step, S, slack, stayW, stepW, stepB } = ln;
    if (slack < 0) return false;

    bpF[0] = 1.0;
    let idx = start;
    for (let i = 0; i < len; i++, idx += step) {
      const cell = grid[idx];
      let wW, wB;
      if (cell === 0) {
        wW = 1.0; wB = 0.0;
      } else if (cell === 1) {
        wW = 0.0; wB = 1.0;
      } else {
        let u = otherMsg[idx] + (fieldArr ? fieldArr[idx] : 0.0);
        if (u > L_MAX) u = L_MAX;
        else if (u < -L_MAX) u = -L_MAX;
        wB = 1.0 / (1.0 + Math.exp(-u));
        wW = 1.0 - wB;
      }
      bpWW[i] = wW;
      bpWB[i] = wB;

      const loC = i > slack ? i - slack : 0;
      const hiC = i < S - 1 ? i : S - 1;
      const loN = i + 1 > slack ? i + 1 - slack : 0;
      const hiN = i + 1 < S - 1 ? i + 1 : S - 1;
      const baseC = i * S;
      const baseN = baseC + S;

      for (let s = loN; s <= hiN; s++) bpF[baseN + s] = 0.0;

      for (let s = loC; s <= hiC; s++) {
        const v = bpF[baseC + s];
        if (v === 0.0) continue;
        if (wW > 0.0) {
          if (stayW[s]) {
            if (s >= loN) bpF[baseN + s] += v * wW;
          } else if (stepW[s]) {
            if (s + 1 <= hiN) bpF[baseN + s + 1] += v * wW;
          }
        }
        if (wB > 0.0 && stepB[s]) {
          if (s + 1 <= hiN) bpF[baseN + s + 1] += v * wB;
        }
      }

      let sum = 0.0;
      for (let s = loN; s <= hiN; s++) sum += bpF[baseN + s];
      if (!(sum > 0.0)) return false;
      const inv = 1.0 / sum;
      for (let s = loN; s <= hiN; s++) bpF[baseN + s] *= inv;
    }

    let bNext = bpB1;
    let bCurr = bpB2;
    bNext[S - 1] = 1.0;

    idx = start + (len - 1) * step;
    for (let i = len - 1; i >= 0; i--, idx -= step) {
      const loC = i > slack ? i - slack : 0;
      const hiC = i < S - 1 ? i : S - 1;
      const loN = i + 1 > slack ? i + 1 - slack : 0;
      const hiN = i + 1 < S - 1 ? i + 1 : S - 1;
      const baseC = i * S;
      const wW = bpWW[i];
      const wB = bpWB[i];

      let extW = 0.0;
      let extB = 0.0;
      let bSum = 0.0;

      for (let s = loC; s <= hiC; s++) {
        let bw = 0.0;
        if (stayW[s]) {
          if (s >= loN) bw = bNext[s];
        } else if (stepW[s]) {
          if (s + 1 <= hiN) bw = bNext[s + 1];
        }
        const bb = stepB[s] && s + 1 <= hiN ? bNext[s + 1] : 0.0;
        const fv = bpF[baseC + s];
        if (fv > 0.0) {
          extW += fv * bw;
          extB += fv * bb;
        }
        const bc = bw * wW + bb * wB;
        bCurr[s] = bc;
        bSum += bc;
      }

      if (grid[idx] === -1) {
        if (extW + extB > 0.0) {
          let newU;
          if (extB <= 0.0) newU = -L_MAX;
          else if (extW <= 0.0) newU = L_MAX;
          else {
            newU = Math.log(extB / extW);
            if (newU > L_MAX) newU = L_MAX;
            else if (newU < -L_MAX) newU = -L_MAX;
          }
          selfMsg[idx] = (1.0 - damping) * selfMsg[idx] + damping * newU;
        }
      }

      if (bSum > 0.0) {
        const inv = 1.0 / bSum;
        for (let s = loC; s <= hiC; s++) bCurr[s] *= inv;
      }
      const tmp = bNext;
      bNext = bCurr;
      bCurr = tmp;
    }
    return true;
  }

  function bpSweep(uR, uC, fieldArr, damping) {
    for (let r = 0; r < H; r++) {
      if (lineUnk[r] > 0) {
        if (!bpLine(lines[r], uC, fieldArr, uR, damping)) return false;
      }
    }
    for (let c = 0; c < W; c++) {
      if (lineUnk[H + c] > 0) {
        if (!bpLine(lines[H + c], uR, fieldArr, uC, damping)) return false;
      }
    }
    return true;
  }

  // --- FP2 Intersection Probing (Root Preprocessing for Small/Medium) ---
  function rootProbe(workLimit) {
    const startWork = totalWork;
    const probeStamp = new Int32Array(N);
    const probeVal = new Int8Array(N);
    let curStamp = 0;
    const commonCell = new Int32Array(N);
    const commonVal = new Int8Array(N);

    const order = [];
    for (let idx = 0; idx < N; idx++) {
      if (grid[idx] === -1) order.push(idx);
    }

    let improved = true;
    while (improved && trailLen < N && totalWork - startWork < workLimit) {
      improved = false;
      order.sort((a, b) => {
        const ra = (a / W) | 0, ca = a - ra * W;
        const rb = (b / W) | 0, cb = b - rb * W;
        const sa = Math.min(lineUnk[ra] + lines[ra].slack, lineUnk[H + ca] + lines[H + ca].slack);
        const sb = Math.min(lineUnk[rb] + lines[rb].slack, lineUnk[H + cb] + lines[H + cb].slack);
        return sa !== sb ? sa - sb : a - b;
      });

      for (let oi = 0; oi < order.length; oi++) {
        if (trailLen === N || totalWork - startWork >= workLimit) break;
        const idx = order[oi];
        if (grid[idx] !== -1) continue;

        const baseLen = trailLen;
        const ok1 = assign(idx, 1) && propagate(false);
        if (!ok1) {
          undoTo(baseLen);
          if (!assign(idx, 0) || !propagate(false)) return false;
          improved = true;
          continue;
        }
        if (trailLen === N) return true;

        curStamp++;
        for (let t = baseLen; t < trailLen; t++) {
          const c = trail[t];
          probeStamp[c] = curStamp;
          probeVal[c] = grid[c];
        }
        undoTo(baseLen);

        const ok0 = assign(idx, 0) && propagate(false);
        if (!ok0) {
          undoTo(baseLen);
          if (!assign(idx, 1) || !propagate(false)) return false;
          improved = true;
          continue;
        }
        if (trailLen === N) return true;

        let nCommon = 0;
        for (let t = baseLen; t < trailLen; t++) {
          const c = trail[t];
          if (probeStamp[c] === curStamp && probeVal[c] === grid[c]) {
            commonCell[nCommon] = c;
            commonVal[nCommon] = grid[c];
            nCommon++;
          }
        }
        undoTo(baseLen);

        if (nCommon > 0) {
          for (let k = 0; k < nCommon; k++) {
            if (!assign(commonCell[k], commonVal[k])) return false;
          }
          if (!propagate(false)) return false;
          improved = true;
        }
      }
    }
    return true;
  }

  // --- Iterative Dom/Wdeg + BP-Guided Trail DFS with Luby Restarts ---
  const stCell = new Int32Array(N + 1);
  const stVal = new Int8Array(N + 1);
  const stPhase = new Int8Array(N + 1);
  const stTrail = new Int32Array(N + 1);

  function dfsSolve(workBudget, bpBias, restartBase = 48) {
    const rootLen = trailLen;
    const workLimit = totalWork + workBudget;
    let sp = 0;
    let conflicts = 0;
    let restartIdx = 0;
    let nextRestart = restartBase * luby(0);

    while (totalWork < workLimit) {
      if (trailLen === N) return verifyCurrentGrid();

      let bestCell = -1;
      let bestScore = -1.0;
      for (let r = 0; r < H; r++) {
        const ur = lineUnk[r];
        if (ur === 0) continue;
        const wr = lineWeight[r];
        const tr = 1.0 / (ur + lines[r].slack * 0.5 + 1.0);
        const rowOff = r * W;
        for (let c = 0; c < W; c++) {
          const idx = rowOff + c;
          if (grid[idx] !== -1) continue;
          const colId = H + c;
          const tc = 1.0 / (lineUnk[colId] + lines[colId].slack * 0.5 + 1.0);
          let sc = (wr + lineWeight[colId]) * (tr + tc);
          if (bpBias) {
            const b = bpBias[idx];
            sc *= 1.0 + 0.15 * (b < 0 ? -b : b);
          }
          if (sc > bestScore) {
            bestScore = sc;
            bestCell = idx;
          }
        }
      }

      if (bestCell === -1) return verifyCurrentGrid();

      let prefVal;
      if (bpBias && bpBias[bestCell] !== 0) {
        prefVal = bpBias[bestCell] > 0 ? 1 : 0;
      } else {
        const r = (bestCell / W) | 0;
        const colId = H + (bestCell - r * W);
        const remB = (lines[r].sumB - lineBlack[r]) + (lines[colId].sumB - lineBlack[colId]);
        const remU = lineUnk[r] + lineUnk[colId];
        prefVal = remB * 2 >= remU ? 1 : 0;
      }

      stCell[sp] = bestCell;
      stVal[sp] = prefVal;
      stPhase[sp] = 0;
      stTrail[sp] = trailLen;
      sp++;

      if (assign(bestCell, prefVal) && propagate(true)) {
        continue;
      }

      conflicts++;
      if (conflicts >= nextRestart && sp > 1) {
        undoTo(rootLen);
        sp = 0;
        restartIdx++;
        nextRestart = conflicts + restartBase * luby(restartIdx);
        if ((restartIdx & 7) === 0) {
          for (let id = 0; id < numLines; id++) lineWeight[id] = 1.0 + (lineWeight[id] - 1.0) * 0.85;
        }
        continue;
      }

      let recovered = false;
      while (sp > 0) {
        const d = sp - 1;
        undoTo(stTrail[d]);
        if (stPhase[d] === 0) {
          stPhase[d] = 1;
          if (totalWork >= workLimit) {
            undoTo(rootLen);
            return false;
          }
          if (assign(stCell[d], 1 - stVal[d]) && propagate(true)) {
            recovered = true;
            break;
          }
          conflicts++;
          sp--;
        } else {
          sp--;
        }
      }
      if (!recovered) {
        undoTo(rootLen);
        return false;
      }
    }

    undoTo(rootLen);
    return false;
  }

  // --- Exact Subgrid Repair from Nearly-Valid RBP Candidate ---
  function trySubgridRepair(cand, confArr, bpBias) {
    const rootLen = trailLen;
    const badRow = new Uint8Array(H);
    const badCol = new Uint8Array(W);
    for (let r = 0; r < H; r++) if (!checkLine(lines[r], cand)) badRow[r] = 1;
    for (let c = 0; c < W; c++) if (!checkLine(lines[H + c], cand)) badCol[c] = 1;

    const goodUnknowns = [];
    for (let idx = 0; idx < N; idx++) {
      if (grid[idx] !== -1) continue;
      const r = (idx / W) | 0;
      const c = idx - r * W;
      if (!badRow[r] && !badCol[c]) goodUnknowns.push(idx);
    }
    goodUnknowns.sort((a, b) => (confArr[b] !== confArr[a] ? confArr[b] - confArr[a] : a - b));

    const keepFractions = [1.0, 0.90, 0.72, 0.55];
    for (let fi = 0; fi < keepFractions.length; fi++) {
      const keepCount = Math.floor(goodUnknowns.length * keepFractions[fi]);
      let ok = true;
      for (let i = 0; i < keepCount; i++) {
        const idx = goodUnknowns[i];
        if (!assign(idx, cand[idx])) {
          ok = false;
          break;
        }
      }
      if (ok && propagate(false)) {
        if (trailLen === N && verifyCurrentGrid()) return true;
        if (dfsSolve(28000, bpBias, 32)) return true;
      }
      undoTo(rootLen);
    }
    return false;
  }

  // --- Multi-Schedule Reinforced Belief Propagation (RBP) ---
  function runRBP(seed) {
    const uR = new Float64Array(N);
    const uC = new Float64Array(N);
    const f = new Float64Array(N);
    const cand = new Int8Array(N);
    const bestCand = new Int8Array(N);
    const bestConf = new Float64Array(N);
    const bpBias = new Float64Array(N);
    const rootLen = trailLen;

    const schedules = [
      { sweeps: 95, damp: 0.48, noise: 0.02, a0: 0.00, a1: 0.98, rho: 0.08, fMax: 4.5 },
      { sweeps: 95, damp: 0.45, noise: 0.08, a0: 0.08, a1: 1.03, rho: 0.10, fMax: 5.0 },
      { sweeps: 95, damp: 0.36, noise: 0.05, a0: 0.00, a1: 0.96, rho: 0.06, fMax: 4.2 },
      { sweeps: 90, damp: 0.50, noise: 0.15, a0: 0.12, a1: 1.05, rho: 0.12, fMax: 5.5 },
      { sweeps: 90, damp: 0.44, noise: 0.06, a0: 0.04, a1: 1.00, rho: 0.09, fMax: 4.6 },
      { sweeps: 90, damp: 0.52, noise: 0.12, a0: 0.10, a1: 1.04, rho: 0.11, fMax: 5.0 },
    ];

    const rng = makeRng(seed ^ 0x9e3779b9);

    for (let si = 0; si < schedules.length; si++) {
      const sc = schedules[si];
      uR.fill(0.0);
      uC.fill(0.0);
      for (let idx = 0; idx < N; idx++) {
        f[idx] = grid[idx] === -1 ? (rng() * 2.0 - 1.0) * sc.noise : 0.0;
      }

      let bestViol = numLines + 1;
      let stall = 0;

      for (let t = 0; t < sc.sweeps; t++) {
        if (!bpSweep(uR, uC, f, sc.damp)) break;

        const frac = t / Math.max(1, sc.sweeps - 1);
        const alpha = sc.a0 + (sc.a1 - sc.a0) * frac;
        const fMax = sc.fMax;

        for (let idx = 0; idx < N; idx++) {
          if (grid[idx] !== -1) continue;
          const h = uR[idx] + uC[idx] + f[idx];
          let nf = (1.0 - sc.rho) * f[idx] + sc.rho * alpha * h;
          if (nf > fMax) nf = fMax;
          else if (nf < -fMax) nf = -fMax;
          f[idx] = nf;
        }

        if (t >= 12 && (t % 3 === 0 || t === sc.sweeps - 1)) {
          for (let idx = 0; idx < N; idx++) {
            const g = grid[idx];
            cand[idx] = g !== -1 ? g : (uR[idx] + uC[idx] + f[idx] >= 0.0 ? 1 : 0);
          }
          let viol = 0;
          for (let id = 0; id < numLines; id++) {
            if (!checkLine(lines[id], cand)) viol++;
          }
          if (viol === 0) {
            for (let idx = 0; idx < N; idx++) {
              if (grid[idx] === -1) assign(idx, cand[idx]);
            }
            if (verifyCurrentGrid()) return true;
            undoTo(rootLen);
          }
          if (viol < bestViol) {
            bestViol = viol;
            stall = 0;
            bestCand.set(cand);
            for (let idx = 0; idx < N; idx++) {
              const s = uR[idx] + uC[idx];
              bestConf[idx] = s < 0 ? -s : s;
              bpBias[idx] = s;
            }
          } else {
            stall++;
          }
          if (bestViol <= 24 && stall >= 5) break;
        }
      }

      if (bestViol <= 28) {
        if (trySubgridRepair(bestCand, bestConf, bpBias)) return true;
      }
    }
    return false;
  }

  // --- Independent-Batch Warm-Started BP-Guided Decimation (BPD) ---
  function runBPD(initSweeps, warmSweeps, maxSweeps, workBudget, damp) {
    const rootLen = trailLen;
    const workLimit = totalWork + workBudget;
    const uR = new Float64Array(N);
    const uC = new Float64Array(N);
    const rowUsed = new Uint8Array(H);
    const colUsed = new Uint8Array(W);
    const unkList = [];

    let sweepsUsed = 0;
    for (let t = 0; t < initSweeps; t++) {
      if (!bpSweep(uR, uC, null, damp)) return false;
      sweepsUsed++;
    }

    while (trailLen < N && sweepsUsed < maxSweeps && totalWork < workLimit) {
      unkList.length = 0;
      for (let idx = 0; idx < N; idx++) {
        if (grid[idx] === -1) unkList.push(idx);
      }
      if (unkList.length === 0) break;

      unkList.sort((a, b) => {
        const ca = Math.abs(uR[a] + uC[a]);
        const cb = Math.abs(uR[b] + uC[b]);
        return cb !== ca ? cb - ca : a - b;
      });

      const batchTarget = Math.max(1, Math.min(12, (unkList.length / 130) | 0));
      rowUsed.fill(0);
      colUsed.fill(0);

      let fixedInBatch = 0;
      let hitDeadEnd = false;

      for (let i = 0; i < unkList.length && fixedInBatch < batchTarget; i++) {
        const idx = unkList[i];
        if (grid[idx] !== -1) continue;
        const r = (idx / W) | 0;
        const c = idx - r * W;
        if (fixedInBatch > 0 && (rowUsed[r] || colUsed[c])) continue;

        const pref = uR[idx] + uC[idx] >= 0.0 ? 1 : 0;
        const saved = trailLen;
        if (assign(idx, pref) && propagate(true)) {
          rowUsed[r] = 1;
          colUsed[c] = 1;
          fixedInBatch++;
        } else {
          undoTo(saved);
          if (assign(idx, 1 - pref) && propagate(true)) {
            rowUsed[r] = 1;
            colUsed[c] = 1;
            fixedInBatch++;
            break;
          } else {
            undoTo(saved);
            hitDeadEnd = true;
            break;
          }
        }
        if (trailLen === N) return verifyCurrentGrid();
      }

      if (hitDeadEnd) {
        undoTo(rootLen);
        return false;
      }

      if (N - trailLen <= 450) {
        const bias = new Float64Array(N);
        for (let idx = 0; idx < N; idx++) bias[idx] = uR[idx] + uC[idx];
        if (dfsSolve(50000, bias, 32)) return true;
        undoTo(rootLen);
        return false;
      }

      for (let t = 0; t < warmSweeps && sweepsUsed < maxSweeps; t++) {
        if (!bpSweep(uR, uC, null, damp)) {
          undoTo(rootLen);
          return false;
        }
        sweepsUsed++;
      }
    }

    if (trailLen === N && verifyCurrentGrid()) return true;
    const bias = new Float64Array(N);
    for (let idx = 0; idx < N; idx++) bias[idx] = uR[idx] + uC[idx];
    if (dfsSolve(40000, bias, 32)) return true;
    undoTo(rootLen);
    return false;
  }

  // --- Main Solve Orchestrator ---
  function solve() {
    for (let id = 0; id < numLines; id++) enqueue(id);
    if (!propagate(false)) return { solved: false, grid };
    if (trailLen === N && verifyCurrentGrid()) return { solved: true, grid };

    const seed = fnv1a(W, H, rowClues, colClues);

    if (N <= 2600) {
      const probeBudget = N <= 900 ? 25000 : 65000;
      if (!rootProbe(probeBudget)) return { solved: false, grid };
      if (trailLen === N && verifyCurrentGrid()) return { solved: true, grid };

      const uR = new Float64Array(N);
      const uC = new Float64Array(N);
      for (let t = 0; t < 18; t++) {
        if (!bpSweep(uR, uC, null, 0.5)) break;
      }
      const bpBias = new Float64Array(N);
      for (let idx = 0; idx < N; idx++) bpBias[idx] = uR[idx] + uC[idx];

      const dfsBudget = N <= 900 ? 250000 : 700000;
      if (dfsSolve(dfsBudget, bpBias, 48)) return { solved: true, grid };

      if (runRBP(seed)) return { solved: true, grid };
      return { solved: false, grid };
    }

    // Large tier (60-70 hard phase-transition puzzles)
    if (runRBP(seed)) return { solved: true, grid };

    if (runBPD(24, 3, 210, 80000, 0.50)) return { solved: true, grid };
    if (runBPD(28, 3, 210, 80000, 0.38)) return { solved: true, grid };

    const uR = new Float64Array(N);
    const uC = new Float64Array(N);
    for (let t = 0; t < 20; t++) {
      if (!bpSweep(uR, uC, null, 0.45)) break;
    }
    const bpBias = new Float64Array(N);
    for (let idx = 0; idx < N; idx++) bpBias[idx] = uR[idx] + uC[idx];
    if (dfsSolve(180000, bpBias, 64)) return { solved: true, grid };

    return { solved: false, grid };
  }

  return { solve, grid };
}

// --- I/O Driver ---
function parsePuzzle(text) {
  const raw = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  let p = 0;
  while (p < raw.length && raw[p].trim() === '') p++;
  const dims = raw[p++].trim().split(/\s+/).map(Number);
  const W = dims[0];
  const H = dims[1];
  const parseClue = (line) => {
    const t = (line || '').trim();
    if (!t || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((x) => x > 0);
  };
  const rowClues = new Array(H);
  for (let r = 0; r < H; r++) rowClues[r] = parseClue(raw[p++]);
  const colClues = new Array(W);
  for (let c = 0; c < W; c++) colClues[c] = parseClue(raw[p++]);
  return { W, H, rowClues, colClues };
}

function formatSolution(W, H, grid) {
  const rows = new Array(H);
  for (let r = 0; r < H; r++) {
    let s = '';
    const off = r * W;
    for (let c = 0; c < W; c++) {
      s += grid[off + c] === 1 ? '#' : '.';
    }
    rows[r] = s;
  }
  return rows.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  const entries = fs.readdirSync(inputDir)
    .filter((name) => fs.existsSync(path.join(inputDir, name, 'puzzle.txt')))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  for (let i = 0; i < entries.length; i++) {
    const id = entries[i];
    const inPath = path.join(inputDir, id, 'puzzle.txt');
    const outDir = path.join(outputDir, id);
    const outPath = path.join(outDir, 'solution.txt');

    const { W, H, rowClues, colClues } = parsePuzzle(fs.readFileSync(inPath, 'utf8'));
    const solver = createSolver(W, H, rowClues, colClues);
    const { grid } = solver.solve();

    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(outPath, formatSolution(W, H, grid), 'utf8');
  }
}

main();
