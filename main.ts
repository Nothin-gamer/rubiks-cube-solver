// rubiks-cube-solver-01 entry: a two-phase (Kociemba) Rubik's Cube solver.
//
// Phase 1 brings the cube into the subgroup <U, D, R2, F2, L2, B2> using the
// twist, flip and slice-edge coordinates; phase 2 solves it there with corner
// and edge permutation coordinates. Both phases are searched by iterative
// deepening with product pruning tables built at start-up, and the driver keeps
// a global length bound so every later phase-1 node is checked against the best
// solution so far. The search counts nodes, never the clock, so two runs on the
// same set write the same bytes.
//
// The cubie face-turn permutations below are the standard ones (the kit's
// baselines/two-phase/cube.mjs documents the same model); the algorithm follows
// Herbert Kociemba's two-phase method. MIT licensed, see LICENSE and NOTICE.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Two-phase Rubik's cube solver (Kociemba decomposition), written for this
// entry. Phase 1 brings the cube into the subgroup <U,D,R2,F2,L2,B2> with
// twist / flip / slice coordinates; phase 2 solves it there with corner- and
// edge-permutation coordinates. Search is deterministic: it counts nodes.
// ---------------------------------------------------------------------------

const FACES = 'URFDLB';

// Face turns as cubie permutations: U R F D L B, one clockwise quarter turn.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

const C = (n, k) => {
  if (n < k || k < 0) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = n, j = 1; j <= k; i--, j++) s = (s * i) / j;
  return s;
};
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

// ---------------------------------------------------------------- cube model
const SCP = new Int8Array(8), SCO = new Int8Array(8), SEP = new Int8Array(12), SEO = new Int8Array(12);
function solved() {
  return {
    cp: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]),
    co: new Int8Array(8),
    ep: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Int8Array(12),
  };
}
function mulCorners(c, m) {
  const cp = c.cp, co = c.co;
  for (let to = 0; to < 8; to++) {
    const from = m.cp[to];
    SCP[to] = cp[from];
    SCO[to] = (co[from] + m.co[to]) % 3;
  }
  c.cp.set(SCP); c.co.set(SCO);
}
function mulEdges(c, m) {
  const ep = c.ep, eo = c.eo;
  for (let to = 0; to < 12; to++) {
    const from = m.ep[to];
    SEP[to] = ep[from];
    SEO[to] = (eo[from] + m.eo[to]) % 2;
  }
  c.ep.set(SEP); c.eo.set(SEO);
}
function turn(c, m) {
  const f = (m / 3) | 0, p = m % 3;
  for (let k = 0; k <= p; k++) { mulCorners(c, BASIC[f]); mulEdges(c, BASIC[f]); }
}
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------- coordinates
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_CP = 40320, N_EPUD = 40320, N_SP = 24;
// Slice coordinate: positions of the four slice edges; all four in the slice
// layer (8..11) is combination index 494, the phase-1 goal.
const SLICE_G1 = 494;

function twistGet(c) { let v = 0; for (let i = 0; i < 7; i++) v = 3 * v + c.co[i]; return v; }
function twistSet(c, v) {
  let p = 0;
  for (let i = 6; i >= 0; i--) { const o = v % 3; v = (v / 3) | 0; c.co[i] = o; p += o; }
  c.co[7] = (3 - (p % 3)) % 3;
}
function flipGet(c) { let v = 0; for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i]; return v; }
function flipSet(c, v) {
  let p = 0;
  for (let i = 10; i >= 0; i--) { const o = v % 2; v = (v / 2) | 0; c.eo[i] = o; p += o; }
  c.eo[11] = (2 - (p % 2)) % 2;
}
function sliceGet(c) {
  let idx = 0, k = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) { idx += C(i, k + 1); k++; }
  return idx;
}
function sliceSet(c, idx) {
  c.ep.fill(-1);
  for (let k = 3; k >= 0; k--) {
    let p = 11;
    while (C(p, k + 1) > idx) p--;
    idx -= C(p, k + 1);
    c.ep[p] = 8 + k;
  }
  let e = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] < 0) c.ep[i] = e++;
}
function permIndex(a, n, off) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (a[off + j] < a[off + i]) cnt++;
    idx += cnt * FACT[n - 1 - i];
  }
  return idx;
}
function permFromIndex(idx, n, out, off, base) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (idx / f) | 0;
    idx -= k * f;
    out[off + i] = avail.splice(k, 1)[0] + base;
  }
}
const cpGet = (c) => permIndex(c.cp, 8, 0);
const epGet = (c) => permIndex(c.ep, 8, 0);
const spGet = (c) => permIndex(c.ep, 4, 8);

// Phase 2 moves: U, U2, U', R2, F2, D, D2, D', L2, B2 (half turns only off U/D).
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const M2IDX = new Int8Array(18).fill(-1);
MOVES2.forEach((m, i) => { M2IDX[m] = i; });
const NEXT1 = Array.from({ length: 7 }, (_, last) => {
  const out = [];
  for (let face = 0; face < 6; face++) if (last === 6 || (face !== last && face !== last - 3)) for (let p = 0; p < 3; p++) out.push(face * 3 + p);
  return Int8Array.from(out);
});
const NEXT2 = Array.from({ length: 7 }, (_, last) => MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3)));

const T = { ready: false };

// ---------------------------------------------------------------- tables

// Permutation tables built directly on permutation arrays (no cubie objects).
function compose(a, b) { const r = new Array(a.length); for (let i = 0; i < a.length; i++) r[i] = a[b[i]]; return r; }
function movePerm(base, n, power, offset) {
  let perm = Array.from({ length: n }, (_, i) => i);
  const b = base.slice(offset, offset + n);
  for (let p = 0; p < power; p++) perm = compose(perm, b);
  return perm;
}
function permMoveTable(n, moves) {
  const size = FACT[n];
  const table = new Int32Array(size * moves.length);
  const perm = new Int8Array(n), out = new Int8Array(n);
  for (let i = 0; i < size; i++) {
    permFromIndex(i, n, perm, 0, 0);
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      for (let to = 0; to < n; to++) out[to] = perm[m[to]];
      table[i * moves.length + k] = permIndex(out, n, 0);
    }
  }
  return table;
}
function phase2CornerPerms() {
  return MOVES2.map((m) => {
    const face = (m / 3) | 0, power = (m % 3) + 1;
    return movePerm(BASIC[face].cp, 8, power, 0);
  });
}
function phase2EdgePerms() {
  // Compose the full 12-edge permutation, then slice it: phase-2 moves keep the
  // eight UD edges in positions 0..7 and the four slice edges in 8..11.
  return MOVES2.map((m) => {
    const face = (m / 3) | 0, power = (m % 3) + 1;
    let perm = Array.from({ length: 12 }, (_, i) => i);
    const b = BASIC[face].ep;
    for (let p = 0; p < power; p++) perm = compose(perm, b);
    return perm;
  });
}
function moveTable(size, set, get, moves) {
  const table = new Int32Array(size * moves.length);
  const c = solved();
  for (let i = 0; i < size; i++) {
    for (let k = 0; k < moves.length; k++) {
      set(c, i);
      turn(c, moves[k]);
      table[i * moves.length + k] = get(c);
    }
  }
  return table;
}

function bfsTwistSlice() {
  const size = N_TWIST * N_SLICE, NS = N_SLICE;
  const dist = new Uint8Array(size).fill(255);
  const a = new Int32Array(size), b = new Int32Array(size);
  let f = a, g = b;
  dist[SLICE_G1] = 0; f[0] = SLICE_G1;
  let count = 1, depth = 0, done = 1;
  const tw = T.twist, sl = T.slice;
  while (count > 0) {
    depth++;
    let nc = 0;
    for (let i = 0; i < count; i++) {
      const s = f[i];
      const p = (s / NS) | 0, r = s - p * NS;
      const pr = p * 18, rr = r * 18;
      for (let m = 0; m < 18; m++) {
        const j = tw[pr + m] * NS + sl[rr + m];
        if (dist[j] === 255) { dist[j] = depth; done++; g[nc++] = j; }
      }
    }
    const t = f; f = g; g = t; count = nc;
  }
  if (done !== size) throw new Error('twistSlice incomplete');
  return dist;
}
function bfsFlipSlice() {
  const size = N_FLIP * N_SLICE, NS = N_SLICE;
  const dist = new Uint8Array(size).fill(255);
  const a = new Int32Array(size), b = new Int32Array(size);
  let f = a, g = b;
  dist[SLICE_G1] = 0; f[0] = SLICE_G1;
  let count = 1, depth = 0, done = 1;
  const fl = T.flip, sl = T.slice;
  while (count > 0) {
    depth++;
    let nc = 0;
    for (let i = 0; i < count; i++) {
      const s = f[i];
      const p = (s / NS) | 0, r = s - p * NS;
      const pr = p * 18, rr = r * 18;
      for (let m = 0; m < 18; m++) {
        const j = fl[pr + m] * NS + sl[rr + m];
        if (dist[j] === 255) { dist[j] = depth; done++; g[nc++] = j; }
      }
    }
    const t = f; f = g; g = t; count = nc;
  }
  if (done !== size) throw new Error('flipSlice incomplete');
  return dist;
}
function bfsCpSp() {
  const size = N_CP * N_SP, NS = N_SP;
  const dist = new Uint8Array(size).fill(255);
  const a = new Int32Array(size), b = new Int32Array(size);
  let f = a, g = b;
  dist[0] = 0; f[0] = 0;
  let count = 1, depth = 0, done = 1;
  const cp = T.cp2, sp = T.sp2;
  while (count > 0) {
    depth++;
    let nc = 0;
    for (let i = 0; i < count; i++) {
      const cpv = (f[i] / NS) | 0, spv = f[i] - cpv * NS;
      const pr = cpv * 10, rr = spv * 10;
      for (let k = 0; k < 10; k++) {
        const j = cp[pr + k] * NS + sp[rr + k];
        if (dist[j] === 255) { dist[j] = depth; done++; g[nc++] = j; }
      }
    }
    const t = f; f = g; g = t; count = nc;
  }
  if (done !== size) throw new Error('cpSp incomplete');
  return dist;
}
function bfsEpSp() {
  const size = N_EPUD * N_SP, NS = N_SP;
  const dist = new Uint8Array(size).fill(255);
  const a = new Int32Array(size), b = new Int32Array(size);
  let f = a, g = b;
  dist[0] = 0; f[0] = 0;
  let count = 1, depth = 0, done = 1;
  const ep = T.ep2, sp = T.sp2;
  while (count > 0) {
    depth++;
    let nc = 0;
    for (let i = 0; i < count; i++) {
      const epv = (f[i] / NS) | 0, spv = f[i] - epv * NS;
      const pr = epv * 10, rr = spv * 10;
      for (let k = 0; k < 10; k++) {
        const j = ep[pr + k] * NS + sp[rr + k];
        if (dist[j] === 255) { dist[j] = depth; done++; g[nc++] = j; }
      }
    }
    const t = f; f = g; g = t; count = nc;
  }
  if (done !== size) throw new Error('epSp incomplete');
  return dist;
}

function init() {
  if (T.ready) return;
  const timings = {};
  const tick = (k, fn) => { const a = performance.now(); const r = fn(); timings[k] = Math.round(performance.now() - a); return r; };
  const moves18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  tick('moveTables', () => {
    T.twist = moveTable(N_TWIST, twistSet, twistGet, moves18);
    T.flip = moveTable(N_FLIP, flipSet, flipGet, moves18);
    T.slice = moveTable(N_SLICE, sliceSet, sliceGet, moves18);
  });
  tick('phase2Moves', () => {
    const eperm = phase2EdgePerms();
    T.cp2 = permMoveTable(8, phase2CornerPerms());
    T.ep2 = permMoveTable(8, eperm.map((p) => p.slice(0, 8)));
    T.sp2 = permMoveTable(4, eperm.map((p) => p.slice(8, 12).map((v) => v - 8)));
  });
  T.twistSlice = tick('twistSlice', bfsTwistSlice);
  T.flipSlice = tick('flipSlice', bfsFlipSlice);
  T.cpSp = tick('cpSp', bfsCpSp);
  T.epSp = tick('epSp', bfsEpSp);
  T.timings = timings;
  T.ready = true;
}

// ---------------------------------------------------------------- search

function solveCube(cube0, { budget = 20000000, maxPhase1 = 12, nodeCap = 20000, maxLen = 22 } = {}) {
  init();
  const { twist, flip, slice, cp2, ep2, sp2, twistSlice, flipSlice, cpSp, epSp } = T;
  const h1 = (tw, fl, sl) => Math.max(twistSlice[tw * N_SLICE + sl], flipSlice[fl * N_SLICE + sl]);
  const h2 = (cp, ep, sp) => Math.max(cpSp[cp * N_SP + sp], epSp[ep * N_SP + sp]);

  const twist0 = twistGet(cube0), flip0 = flipGet(cube0), slice0 = sliceGet(cube0);
  const path = new Int8Array(48);
  const work = solved();
  let spent = 0;
  let aborted = false;
  let nodeLimit = 0, nodeAbort = false;
  const cache = new Map();
  let foundLen = -1;
  let bestLen = maxLen + 1;
  let best = null;

  function applyPathToWork(n) {
    work.cp.set(cube0.cp); work.co.set(cube0.co); work.ep.set(cube0.ep); work.eo.set(cube0.eo);
    for (let i = 0; i < n; i++) turn(work, path[i]);
  }

  function phase2(depth, togo, cp, ep, sp, last) {
    if (++spent > budget) { aborted = true; return false; }
    if (spent > nodeLimit) { nodeAbort = true; return false; }
    if (togo === 0) return cp === 0 && ep === 0 && sp === 0;
    if (h2(cp, ep, sp) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      const mi = M2IDX[m];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, cp2[cp * 10 + mi], ep2[ep * 10 + mi], sp2[sp * 10 + mi], (m / 3) | 0)) return true;
      if (aborted) return false;
    }
    return false;
  }

  function tryPhase2(off, bound) {
    applyPathToWork(off);
    const cp = cpGet(work), ep = epGet(work), sp = spGet(work);
    const last = off === 0 ? 6 : (path[off - 1] / 3) | 0;
    const key = ((cp * N_SP + sp) * N_EPUD + ep) * 7 + last;
    const cached = cache.get(key);
    if (cached !== undefined && cached.length <= bound) {
      if (cached.length === 0 || (cached[0] / 3 | 0) !== last) {
        foundLen = off + cached.length;
        for (let i = 0; i < cached.length; i++) path[off + i] = cached[i];
        return true;
      }
    }
    const lb = h2(cp, ep, sp);
    nodeAbort = false;
    nodeLimit = spent + nodeCap;
    const before = spent;
    for (let b = lb; b <= bound; b++) {
      if (phase2(off, b, cp, ep, sp, last)) {
        foundLen = off + b;
        if (!cache.has(key) || cache.get(key).length > b) cache.set(key, Array.from(path.subarray(off, off + b)));
        nodeAbort = false;
        return true;
      }
      if (aborted) return false;
      if (nodeAbort) return false;
    }
    return false;
  }

  function phase1(depth, togo, tw, fl, sl, last) {
    if (++spent > budget) { aborted = true; return; }
    if (togo === 0) {
      if (tw === 0 && fl === 0 && sl === SLICE_G1) {
        const bound = bestLen - 1 - depth;
        if (bound >= 0 && tryPhase2(depth, bound)) {
          bestLen = foundLen;
          best = Array.from(path.subarray(0, foundLen));
        }
      }
      return;
    }
    if (h1(tw, fl, sl) > togo) return;
    const next = NEXT1[last];
    const n = next.length;
    for (let k = 0; k < n; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, twist[tw * 18 + m], flip[fl * 18 + m], slice[sl * 18 + m], (m / 3) | 0);
      if (aborted) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && d1 <= maxPhase1 && !aborted; d1++) {
    phase1(0, d1, twist0, flip0, slice0, 6);
  }
  return { best: best ? best.slice() : null, nodes: Math.min(spent, budget) };
}

// ---------------------------------------------------------------- entry point

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One deterministic node budget for the whole set, so two executions of the
// same input write identical bytes. It leaves the wall budget untouched on the
// slowest sandbox by an order of magnitude.
const SET_NODES = 30000000;

// Kociemba facelet order: faces U, R, F, D, L, B, nine facelets each.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function parseCube(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solved();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

init();

const ids = readdirSync(I).filter((id) => {
  try { readFileSync(join(I, id, 'cube.txt')); return true; } catch { return false; }
}).sort();

const perCube = Math.max(500000, Math.floor(SET_NODES / Math.max(1, ids.length)));

for (const id of ids) {
  const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = parseCube(text);
  let moves = null;
  if (cube !== null) {
    const res = solveCube(cube, { budget: perCube, maxPhase1: 12, nodeCap: 20000, maxLen: 22 });
    moves = res.best;
    // A set member that found nothing would cost its whole share: search on.
    if (!moves) {
      const retry = solveCube(cube, { budget: perCube * 4, maxPhase1: 12, nodeCap: 60000, maxLen: 24 });
      moves = retry.best;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ? moves.map(moveName).join(' ') : '') + '\n');
}
