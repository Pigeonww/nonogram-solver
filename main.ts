// Nonogram solver: exact line solving by automaton DP, constraint
// propagation to a fixed point, then depth-first search that branches on
// whole placements of the most constrained line (falling back to a single
// cell when a line has too many placements). Fully deterministic: no clock,
// no randomness; the search is bounded by a fixed node budget counted in
// work, never in time, so two runs of the same input write the same bytes.
// An instance the search cannot finish within budget is still answered
// with a well-formed grid (its propagated cells, the rest empty), so every
// instance is answered in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const COUNT_CAP = 1e9; // completion counts are capped; only their order matters
const PLACEMENT_CAP = 24; // enumerate a line's placements only up to this many

// ---------- line automaton ----------
// State (j, r): j = next block to place, r = cells of block j already placed
// (r = 0 means the previous cell was empty or the line start). One extra
// state: all blocks placed. onF/onE give the next state per cell value, -1
// when impossible from that state.
function buildMachine(blocks) {
  const m = blocks.length;
  const base = new Int32Array(m + 1);
  for (let j = 0; j < m; j++) base[j + 1] = base[j] + blocks[j] + 1;
  const S = base[m] + 1;
  const done = base[m];
  const onF = new Int32Array(S).fill(-1);
  const onE = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j < m; j++) {
    const b = blocks[j];
    for (let r = 0; r <= b; r++) {
      const s = base[j] + r;
      if (r < b) onF[s] = base[j] + r + 1;
      if (r === 0) onE[s] = s;
      else if (r === b) onE[s] = j + 1 < m ? base[j + 1] : done;
    }
    if (j === m - 1) accept[base[j] + b] = 1;
  }
  onE[done] = done;
  accept[done] = 1;
  return { onF, onE, accept, S };
}

function makeLine(len, blocks, pos, cross) {
  const mc = buildMachine(blocks);
  const S = mc.S;
  return {
    len, blocks, mc, pos, cross,
    vals: new Int8Array(len),
    forced: new Int8Array(len),
    F: new Uint8Array((len + 1) * S),
    B: new Uint8Array((len + 1) * S),
    cntF: new Float64Array((len + 1) * S),
    cntB: new Float64Array((len + 1) * S),
    count: -1,
  };
}

// Analyse the line's current values (in line.vals). Fills line.forced with
// FILLED/EMPTY where the cell has one possible value, else UNKNOWN; returns
// null on contradiction, else { count, fillCount, emptyCount } with the
// completion count and per-cell value counts (all capped at COUNT_CAP).
const BUDGET = Symbol('budget');
let workLeft = Infinity; // line analyses left in the current strategy
let globalLeft = 750000; // line analyses left in the whole run

function analyse(line, withCellCounts) {
  if (--workLeft < 0 || --globalLeft < 0) throw BUDGET;
  const { onF, onE, accept, S } = line.mc;
  const cells = line.vals;
  const n = line.len;
  const F = line.F;
  const B = line.B;
  const cntF = line.cntF;
  const cntB = line.cntB;
  F.fill(0);
  B.fill(0);
  cntF.fill(0);
  cntB.fill(0);
  F[0] = 1;
  cntF[0] = 1;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    const ro = i * S;
    const rn = (i + 1) * S;
    if (c !== EMPTY) {
      for (let s = 0; s < S; s++) {
        if (!F[ro + s]) continue;
        const t = onF[s];
        if (t >= 0) {
          F[rn + t] = 1;
          cntF[rn + t] = Math.min(COUNT_CAP, cntF[rn + t] + cntF[ro + s]);
        }
      }
    }
    if (c !== FILLED) {
      for (let s = 0; s < S; s++) {
        if (!F[ro + s]) continue;
        const t = onE[s];
        if (t >= 0) {
          F[rn + t] = 1;
          cntF[rn + t] = Math.min(COUNT_CAP, cntF[rn + t] + cntF[ro + s]);
        }
      }
    }
  }
  let any = false;
  for (let s = 0; s < S; s++) if (accept[s] && F[n * S + s]) { any = true; break; }
  if (!any) return null;
  for (let s = 0; s < S; s++) {
    B[n * S + s] = accept[s];
    cntB[n * S + s] = accept[s] ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i];
    const ro = i * S;
    const rn = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      let sum = 0;
      if (c !== EMPTY) {
        const t = onF[s];
        if (t >= 0 && B[rn + t]) { ok = 1; sum += cntB[rn + t]; }
      }
      if (c !== FILLED) {
        const t = onE[s];
        if (t >= 0 && B[rn + t]) { ok = 1; sum += cntB[rn + t]; }
      }
      B[ro + s] = ok;
      cntB[ro + s] = Math.min(COUNT_CAP, sum);
    }
  }
  const forced = line.forced;
  const fillCount = withCellCounts ? new Float64Array(n) : null;
  const emptyCount = withCellCounts ? new Float64Array(n) : null;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    const ro = i * S;
    const rn = (i + 1) * S;
    let canF = false;
    let canE = false;
    let fSum = 0;
    let eSum = 0;
    if (c !== EMPTY) {
      for (let s = 0; s < S; s++) {
        if (!F[ro + s]) continue;
        const t = onF[s];
        if (t >= 0 && B[rn + t]) {
          canF = true;
          if (withCellCounts) fSum += cntF[ro + s] * cntB[rn + t];
        }
      }
    }
    if (c !== FILLED) {
      for (let s = 0; s < S; s++) {
        if (!F[ro + s]) continue;
        const t = onE[s];
        if (t >= 0 && B[rn + t]) {
          canE = true;
          if (withCellCounts) eSum += cntF[ro + s] * cntB[rn + t];
        }
      }
    }
    if (!canF && !canE) return null;
    if (withCellCounts) {
      fillCount[i] = Math.min(COUNT_CAP, fSum);
      emptyCount[i] = Math.min(COUNT_CAP, eSum);
    }
    forced[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  let count = 0;
  for (let s = 0; s < S; s++) if (accept[s]) count = Math.min(COUNT_CAP, count + cntF[n * S + s]);
  return { count, fillCount, emptyCount };
}

// ---------- puzzle ----------
function buildPuzzle(width, height, rowClues, colClues) {
  const lines = [];
  for (let r = 0; r < height; r++) {
    const pos = new Int32Array(width);
    const cross = new Int32Array(width);
    for (let i = 0; i < width; i++) { pos[i] = r * width + i; cross[i] = height + i; }
    lines.push(makeLine(width, rowClues[r], pos, cross));
  }
  for (let c = 0; c < width; c++) {
    const pos = new Int32Array(height);
    const cross = new Int32Array(height);
    for (let i = 0; i < height; i++) { pos[i] = i * width + c; cross[i] = i; }
    lines.push(makeLine(height, colClues[c], pos, cross));
  }
  return { width, height, lines };
}

function gather(line, grid) {
  const vals = line.vals;
  const pos = line.pos;
  for (let i = 0; i < line.len; i++) vals[i] = grid[pos[i]];
}

// Propagate to a fixed point, starting from the given dirty line indices
// (the grid must otherwise already be at a fixed point). Mutates grid.
// Returns 'solved', 'stuck' or 'contradiction'.
function propagate(P, grid, seeds) {
  const lines = P.lines;
  const dirty = new Uint8Array(lines.length);
  const stack = [];
  for (const s of seeds) if (!dirty[s]) { dirty[s] = 1; stack.push(s); }
  while (stack.length > 0) {
    const li = stack.pop();
    dirty[li] = 0;
    const line = lines[li];
    gather(line, grid);
    const res = analyse(line, false);
    if (res === null) return 'contradiction';
    line.count = res.count;
    const forced = line.forced;
    const pos = line.pos;
    for (let i = 0; i < line.len; i++) {
      const f = forced[i];
      if (f === UNKNOWN) continue;
      const gi = pos[i];
      if (grid[gi] === UNKNOWN) {
        grid[gi] = f;
        const ci = line.cross[i];
        if (!dirty[ci]) { dirty[ci] = 1; stack.push(ci); }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function allLines(P) {
  return P.lines.map((_, i) => i);
}

// Enumerate the line's placements (full value assignments) consistent with
// the grid, most typical first (per-cell completion counts guide the value
// order). Calls cb(place) for each; stops early when cb returns true or
// the cap is hit (then the last return is 'cap').
function enumeratePlacements(line, res, cb) {
  const mc = line.mc;
  const n = line.len;
  const place = new Int8Array(n);
  let made = 0;
  function rec(i, state) {
    if (made >= PLACEMENT_CAP) return 'cap';
    if (i === n) {
      if (!mc.accept[state]) return false;
      made++;
      return cb(place);
    }
    const cur = line.vals[i];
    const order = res.fillCount[i] >= res.emptyCount[i] ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      if (cur !== UNKNOWN && cur !== v) continue;
      const t = v === FILLED ? mc.onF[state] : mc.onE[state];
      if (t < 0) continue;
      place[i] = v;
      const out = rec(i + 1, t);
      if (out !== false) return out;
    }
    return false;
  }
  return rec(0, 0);
}

// One probing pass: try cells in the given order; a value whose propagation
// contradicts fixes the opposite value in the real grid (and repropagates).
// With merge, deductions both probes agree on are applied too.
// Returns 'contradiction', 'solved' or 'stuck'; grid stays at a fixed point.
function probePass(P, grid, cells, budget, merge) {
  const H = P.height;
  const W = P.width;
  for (const gi of cells) {
    if (grid[gi] !== UNKNOWN) continue;
    if (budget.probes <= 0) break;
    const rowLine = (gi / W) | 0;
    const colLine = H + (gi % W);
    budget.probes--;
    const tF = grid.slice();
    tF[gi] = FILLED;
    const stF = propagate(P, tF, [rowLine, colLine]);
    if (stF === 'contradiction') {
      grid[gi] = EMPTY;
      const st = propagate(P, grid, [rowLine, colLine]);
      if (st === 'contradiction') return 'contradiction';
      if (st === 'solved') return 'solved';
      continue;
    }
    if (budget.probes <= 0) break;
    budget.probes--;
    const tE = grid.slice();
    tE[gi] = EMPTY;
    const stE = propagate(P, tE, [rowLine, colLine]);
    if (stE === 'contradiction') {
      grid[gi] = FILLED;
      const st = propagate(P, grid, [rowLine, colLine]);
      if (st === 'contradiction') return 'contradiction';
      if (st === 'solved') return 'solved';
      continue;
    }
    if (merge) {
      // Cells both probes set to the same value are forced in the real grid.
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && tF[i] !== UNKNOWN && tF[i] === tE[i]) {
          grid[i] = tF[i];
          changed = true;
        }
      }
      if (changed) {
        const st = propagate(P, grid, allLines(P));
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// Probe the unknown cells of the most constrained lines first, until the
// per-node probe allowance or the puzzle budget runs out.
function probeNode(P, grid, budget, allowance, merge) {
  // Rank lines by completion count (cheap DP per line with unknowns).
  const scored = [];
  for (const line of P.lines) {
    let hasUnknown = false;
    for (let i = 0; i < line.len; i++) if (grid[line.pos[i]] === UNKNOWN) { hasUnknown = true; break; }
    if (!hasUnknown) continue;
    for (let i = 0; i < line.len; i++) line.vals[i] = grid[line.pos[i]];
    const res = analyse(line, false);
    if (res === null) return 'contradiction';
    scored.push({ line, count: res.count });
  }
  scored.sort((a, b) => a.count - b.count);
  const seen = new Uint8Array(grid.length);
  const cells = [];
  let spent = 0;
  for (const { line } of scored) {
    if (spent >= allowance) break;
    for (let i = 0; i < line.len; i++) {
      const gi = line.pos[i];
      if (grid[gi] === UNKNOWN && !seen[gi]) {
        seen[gi] = 1;
        cells.push(gi);
        spent++;
        if (spent >= allowance) break;
      }
    }
  }
  // Probing can fix cells; repeat while it makes progress.
  for (let round = 0; round < 4; round++) {
    let unknownsBefore = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownsBefore++;
    const st = probePass(P, grid, cells, budget, merge);
    if (st !== 'stuck') return st;
    let unknownsAfter = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownsAfter++;
    if (unknownsAfter === unknownsBefore) break;
    // refresh the candidate list with the cells still unknown
    for (let i = cells.length - 1; i >= 0; i--) if (grid[cells[i]] !== UNKNOWN) cells.splice(i, 1);
    if (cells.length === 0) break;
  }
  return 'stuck';
}


// Depth-first search over line placements.
function search(P, grid, budget) {
  // grid is at a propagation fixed point and 'stuck' on entry.
  if (budget.nodes-- <= 0) return null;
  // Choose the line with the fewest completions, using the counts the last
  // propagation stored (a line's count depends only on its own cells, and
  // propagation re-analyses every line whose cells changed, so the stored
  // counts are exact for this grid). Ties go to fewer unknown cells.
  let best = null;
  let bestUnknowns = 0;
  for (const line of P.lines) {
    let unknowns = 0;
    for (let i = 0; i < line.len; i++) if (grid[line.pos[i]] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    if (best === null || line.count < best.count || (line.count === best.count && unknowns < bestUnknowns)) {
      best = line;
      bestUnknowns = unknowns;
    }
  }
  if (best === null) return null;
  gather(best, grid);
  const bestRes = analyse(best, true);
  if (bestRes === null) return null;
  let capped = false;
  if (bestRes.count <= PLACEMENT_CAP) {
    let answer = null;
    const out = enumeratePlacements(best, bestRes, (place) => {
      if (budget.nodes-- <= 0) return true;
      const next = grid.slice();
      const seeds = [];
      for (let i = 0; i < best.len; i++) {
        const gi = best.pos[i];
        if (next[gi] === UNKNOWN) {
          next[gi] = place[i];
          seeds.push(best.cross[i]);
        }
      }
      const st = propagate(P, next, seeds);
      if (st === 'solved') { answer = next; return true; }
      if (st === 'stuck') {
        const out = search(P, next, budget);
        if (out !== null) { answer = out; return true; }
      }
      return budget.nodes <= 0;
    });
    if (answer !== null) return answer;
    if (out !== 'cap') return null; // every placement tried: dead end
    capped = true;
  }
  // Too many placements (or enumeration hit the cap): branch on the line's
  // most balanced unknown cell.
  let bi = -1;
  let biScore = -1;
  for (let i = 0; i < best.len; i++) {
    if (grid[best.pos[i]] !== UNKNOWN) continue;
    const lo = Math.min(bestRes.fillCount[i], bestRes.emptyCount[i]);
    if (lo > biScore) { biScore = lo; bi = i; }
  }
  if (bi < 0) return null;
  const gi = best.pos[bi];
  const rowLine = (gi / P.width) | 0;
  const colLine = P.height + (gi % P.width);
  const firstVal = bestRes.fillCount[bi] >= bestRes.emptyCount[bi] ? FILLED : EMPTY;
  for (const v of [firstVal, firstVal === FILLED ? EMPTY : FILLED]) {
    if (budget.nodes-- <= 0) return null;
    const next = grid.slice();
    next[gi] = v;
    const st = propagate(P, next, [rowLine, colLine]);
    if (st === 'solved') return next;
    if (st === 'stuck') {
      const out = search(P, next, budget);
      if (out !== null) return out;
    }
  }
  return null;
}

// ---------- row-by-row search over column automata ----------
// Process rows top to bottom. For each column keep the set of automaton
// states it could be in given the cells placed so far (a 128-bit mask),
// intersected with the states that can still complete the column. A row is
// placed cell by cell along its own automaton, pruning any cell whose value
// would empty a column's state set. Random puzzles of this competition have
// many solutions, so this finds one with little backtracking where cell-by-
// cell search over weak line constraints cannot.
const WORDS = 4; // 128 states; a line of <= 70 cells needs <= 106

function bitWords(bit) {
  const w = new Uint32Array(WORDS);
  w[bit >> 5] = 1 << (bit & 31);
  return w;
}

function popcountWords(w) {
  let n = 0;
  for (let i = 0; i < WORDS; i++) {
    let x = w[i];
    x = x - ((x >> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0f0f0f0f;
    n += (x * 0x01010101) >> 24;
  }
  return n;
}

// feas[r] = mask of states from which rows r..H-1 (or cells r..n-1) can
// still be completed to an accepting state.
function feasMasks(mc, n) {
  const feas = [];
  for (let r = 0; r <= n; r++) feas.push(new Uint32Array(WORDS));
  for (let s = 0; s < mc.S; s++) if (mc.accept[s]) feas[n][s >> 5] |= 1 << (s & 31);
  for (let r = n - 1; r >= 0; r--) {
    const next = feas[r + 1];
    const cur = feas[r];
    for (let s = 0; s < mc.S; s++) {
      const tf = mc.onF[s];
      const te = mc.onE[s];
      if ((tf >= 0 && (next[tf >> 5] & (1 << (tf & 31)))) || (te >= 0 && (next[te >> 5] & (1 << (te & 31))))) {
        cur[s >> 5] |= 1 << (s & 31);
      }
    }
  }
  return feas;
}

function solveByRows(P, budget) {
  const W = P.width;
  const H = P.height;
  for (const line of P.lines) if (line.mc.S > WORDS * 32) return null;
  // Per-column successor masks per value and feasibility masks.
  const colSuccF = [];
  const colSuccE = [];
  const colFeas = [];
  for (let c = 0; c < W; c++) {
    const mc = P.lines[H + c].mc;
    const sF = [];
    const sE = [];
    for (let s = 0; s < mc.S; s++) {
      sF.push(mc.onF[s] >= 0 ? bitWords(mc.onF[s]) : new Uint32Array(WORDS));
      sE.push(mc.onE[s] >= 0 ? bitWords(mc.onE[s]) : new Uint32Array(WORDS));
    }
    colSuccF.push(sF);
    colSuccE.push(sE);
    colFeas.push(feasMasks(mc, H));
  }
  const rowFeas = [];
  for (let r = 0; r < H; r++) rowFeas.push(feasMasks(P.lines[r].mc, W));
  const colSets = [];
  for (let c = 0; c < W; c++) colSets.push(bitWords(0));
  const grid = new Int8Array(W * H);
  const undo = []; // flat: col, w0..w3 per assignment
  const tmpMask = new Uint32Array(WORDS);

  function transMask(col, v, out) {
    const succ = v === FILLED ? colSuccF[col] : colSuccE[col];
    const cur = colSets[col];
    out.fill(0);
    for (let w = 0; w < WORDS; w++) {
      let x = cur[w];
      while (x !== 0) {
        const b = x & -x;
        const s = w * 32 + (31 - Math.clz32(b));
        const sw = succ[s];
        if (sw) { out[0] |= sw[0]; out[1] |= sw[1]; out[2] |= sw[2]; out[3] |= sw[3]; }
        x ^= b;
      }
    }
  }

  function rollback(mark) {
    while (undo.length > mark) {
      const w3 = undo.pop();
      const w2 = undo.pop();
      const w1 = undo.pop();
      const w0 = undo.pop();
      const col = undo.pop();
      const cs = colSets[col];
      cs[0] = w0; cs[1] = w1; cs[2] = w2; cs[3] = w3;
    }
  }

  function place(r, i, rowState) {
    if (budget.calls-- <= 0) throw new Error('budget');
    if (i === W) {
      if (!P.lines[r].mc.accept[rowState]) return false;
      return dfsRow(r + 1);
    }
    const mc = P.lines[r].mc;
    const feasNext = rowFeas[r][i + 1];
    const colFeasNext = colFeas[i][r + 1];
    const cand = [];
    for (const v of [FILLED, EMPTY]) {
      const t = v === FILLED ? mc.onF[rowState] : mc.onE[rowState];
      if (t < 0) continue;
      if (!(feasNext[t >> 5] & (1 << (t & 31)))) continue;
      transMask(i, v, tmpMask);
      let nz = 0;
      for (let w = 0; w < WORDS; w++) { tmpMask[w] &= colFeasNext[w]; nz |= tmpMask[w]; }
      if (nz === 0) continue;
      cand.push({ v, t, mask: tmpMask.slice(), pop: popcountWords(tmpMask) });
    }
    cand.sort((a, b) => b.pop - a.pop || (a.v === FILLED ? -1 : 1));
    for (const cd of cand) {
      const mark = undo.length;
      const cs = colSets[i];
      undo.push(i, cs[0], cs[1], cs[2], cs[3]);
      cs[0] = cd.mask[0]; cs[1] = cd.mask[1]; cs[2] = cd.mask[2]; cs[3] = cd.mask[3];
      grid[r * W + i] = cd.v;
      if (place(r, i + 1, cd.t)) return true;
      rollback(mark);
    }
    return false;
  }

  function dfsRow(r) {
    if (r === H) return true;
    const mark = undo.length;
    if (place(r, 0, 0)) return true;
    rollback(mark);
    return false;
  }

  try {
    return dfsRow(0) ? grid : null;
  } catch (e) {
    return null;
  }
}


function nodeBudget(P) {
  const cells = P.width * P.height;
  if (cells <= 900) return 400000;
  if (cells <= 2600) return 800000;
  return 500000;
}

// Line-analysis allowances per strategy attempt, by puzzle size. These are
// the real runtime bound: every strategy throws BUDGET when its allowance
// (or the run-wide allowance) is spent, and the caller falls through to the
// next strategy or to the propagated grid.
function workBudget(P) {
  const cells = P.width * P.height;
  if (cells <= 900) return 40000;
  if (cells <= 2600) return 150000;
  return 35000;
}

function solvePuzzle(P) {
  const grid = new Int8Array(P.width * P.height);
  let st;
  workLeft = 1000;
  try {
    st = propagate(P, grid, allLines(P));
  } catch (e) {
    if (e !== BUDGET) throw e;
    return grid;
  }
  if (st !== 'stuck') return grid;
  const cells = P.width * P.height;
  // Strategy 1.5 (medium puzzles): probing. Tentative assignments whose
  // propagation contradicts fix the opposite value, and deductions both
  // probes of a cell agree on are kept. On the medium tiers this fixes most
  // of the grid where plain propagation fixes almost nothing. (On the
  // largest tier it fixes almost nothing, so it is skipped there.)
  if (cells > 900 && cells <= 2600) {
    try {
      workLeft = workBudget(P);
      const pst = probeNode(P, grid, { probes: 24000 }, 2600, true);
      if (pst === 'solved') return grid;
    } catch (e) {
      if (e !== BUDGET) throw e;
    }
    try {
      workLeft = 1000;
      const rst = propagate(P, grid, allLines(P));
      if (rst === 'solved') return grid;
      if (rst === 'contradiction') return grid;
    } catch (e) {
      if (e !== BUDGET) throw e;
      return grid;
    }
  }
  // Strategy 1: line-placement search.
  try {
    workLeft = workBudget(P);
    const solved = search(P, grid, { nodes: nodeBudget(P) });
    if (solved !== null) return solved;
  } catch (e) {
    if (e !== BUDGET) throw e;
  }
  // Strategy 2: row-by-row search over column automata (a different search
  // path; strong on the smaller instances).
  if (cells <= 2600) {
    const byRows = solveByRows(P, { calls: cells <= 900 ? 6000000 : 4000000 });
    if (byRows !== null) return byRows;
  }
  return grid; // propagated grid: always a well-formed answer
}

// ---------- io ----------
function parsePuzzle(text) {
  const lines = text.split('\n').filter((s) => s.trim().length > 0);
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  const rowClues = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]));
  return buildPuzzle(width, height, rowClues, colClues);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const P = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(P);
  const out = [];
  for (let r = 0; r < P.height; r++) {
    let row = '';
    for (let c = 0; c < P.width; c++) row += grid[r * P.width + c] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
