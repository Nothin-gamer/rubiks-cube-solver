// rubiks-cube-solver-01 entry: a two-phase (Kociemba) Rubik's Cube solver run as
// a portfolio of cube orientations.
//
// The search is Kociemba's two-phase method: phase 1 brings the cube into the
// subgroup <U, D, R2, F2, L2, B2> with the twist, flip and slice-edge
// coordinates, phase 2 solves it there with corner- and edge-permutation
// coordinates. Both phases are iterative deepening with product pruning tables
// built at start-up, and the driver keeps a global length bound so every later
// phase-1 node is checked against the best solution so far.
//
// A single two-phase family has a natural floor, so the same cube is solved in
// several orientations: rotating the whole cube picks a different pair of faces
// to be U and D, and therefore a different G1 goal, so each orientation is a
// different family of solutions of the same length. The inverse cube is another
// family, since a solution of the inverse solves the cube read backwards. The
// shortest solution of any family wins, mapped back face for face.
//
// Each family is told the length of the best solution so far, so its nodes go
// into looking for something shorter rather than re-finding what the previous
// family already had. The set then has one node pool: a first pass over every
// cube, and whatever the pool has left goes to the cubes whose answers came out
// long, where a shorter one is still plausible, spread over more orientations
// than the first pass could afford. Which cubes those are follows from node
// counts and answer lengths alone, so the split is the same in both executions.
//
// The search counts nodes, never the clock, so two runs on the same set write
// identical bytes. The cubie face-turn permutations are the standard ones (the
// kit's baselines/two-phase/cube.mjs documents the same model); the algorithm
// follows Herbert Kociemba's two-phase method. MIT licensed, see LICENSE and
// NOTICE.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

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

// ------------------------------------------------------------------ cube model
const SCP = new Int8Array(8), SCO = new Int8Array(8), SEP = new Int8Array(12), SEO = new Int8Array(12);
function solved() {
  return {
    cp: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]),
    co: new Int8Array(8),
    ep: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Int8Array(12),
  };
}
function copyCube(c) {
  return { cp: Int8Array.from(c.cp), co: Int8Array.from(c.co), ep: Int8Array.from(c.ep), eo: Int8Array.from(c.eo) };
}
function mulCorners(c, m) {
  const cp = c.cp, co = c.co;
  for (let to = 0; to < 8; to++) { const from = m.cp[to]; SCP[to] = cp[from]; SCO[to] = (co[from] + m.co[to]) % 3; }
  c.cp.set(SCP); c.co.set(SCO);
}
function mulEdges(c, m) {
  const ep = c.ep, eo = c.eo;
  for (let to = 0; to < 12; to++) { const from = m.ep[to]; SEP[to] = ep[from]; SEO[to] = (eo[from] + m.eo[to]) % 2; }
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
const INV_MOVE = new Int8Array(18);
for (let m = 0; m < 18; m++) INV_MOVE[m] = m % 3 === 0 ? m + 2 : m % 3 === 2 ? m - 2 : m;
function invertMoves(seq) {
  const out = new Array(seq.length);
  for (let i = 0; i < seq.length; i++) out[i] = INV_MOVE[seq[seq.length - 1 - i]];
  return out;
}
// the group inverse of a cube state
function invertCube(c) {
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  for (let i = 0; i < 8; i++) cp[c.cp[i]] = i;
  for (let i = 0; i < 8; i++) co[i] = (3 - c.co[cp[i]]) % 3;
  for (let i = 0; i < 12; i++) ep[c.ep[i]] = i;
  for (let i = 0; i < 12; i++) eo[i] = c.eo[ep[i]];
  return { cp, co, ep, eo };
}

// --------------------------------------------------------------- coordinates
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_CP = 40320, N_EPUD = 40320, N_SP = 24;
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
    const cur = a[off + i];
    for (let j = i + 1; j < n; j++) if (a[off + j] < cur) cnt++;
    idx += cnt * FACT[n - 1 - i];
  }
  return idx;
}
function permFromIndex(idx, n, out, off) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (idx / f) | 0;
    idx -= k * f;
    out[off + i] = avail.splice(k, 1)[0];
  }
}
const cpGet = (c) => permIndex(c.cp, 8, 0);
const epGet = (c) => permIndex(c.ep, 8, 0);
const spGet = (c) => permIndex(c.ep, 4, 8);

// Phase-2 moves: U, U2, U', R2, F2, D, D2, D', L2, B2 (half turns only off U/D).
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const M2IDX = new Int8Array(18).fill(-1);
MOVES2.forEach((m, i) => { M2IDX[m] = i; });
const NEXT1 = Array.from({ length: 7 }, (_, last) => {
  const out = [];
  for (let face = 0; face < 6; face++) if (last === 6 || (face !== last && face !== last - 3)) for (let p = 0; p < 3; p++) out.push(face * 3 + p);
  return Int8Array.from(out);
});
const NEXT2 = Array.from({ length: 7 }, (_, last) => Int8Array.from(MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3))));
const FACE_OF = Int8Array.from({ length: 18 }, (_, m) => (m / 3) | 0);
// A phase-1 path whose last move is itself a phase-2 move arrived at the
// subgroup a move early: dropping that move leaves the state in the subgroup
// all the same, and the same solution comes back one depth before with a move
// of slack. So the deepest move of a phase-1 path is never a phase-2 move.
const NEXT1_LAST = Array.from({ length: 7 }, (_, last) => Int8Array.from([...NEXT1[last]].filter((m) => M2IDX[m] < 0)));

// ------------------------------------------------------------------- tables
function compose(a, b) { const r = new Array(a.length); for (let i = 0; i < a.length; i++) r[i] = a[b[i]]; return r; }
function movePerm(base, n, power, offset) {
  let perm = Array.from({ length: n }, (_, i) => i);
  const b = base.slice(offset, offset + n);
  for (let p = 0; p < power; p++) perm = compose(perm, b);
  return perm;
}
function permMoveTable(n, moves) {
  const size = FACT[n];
  const table = new Uint16Array(size * moves.length);
  const perm = new Int8Array(n), out = new Int8Array(n);
  for (let i = 0; i < size; i++) {
    permFromIndex(i, n, perm, 0);
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      for (let to = 0; to < n; to++) out[to] = perm[m[to]];
      table[i * moves.length + k] = permIndex(out, n, 0);
    }
  }
  return table;
}
function moveTable(size, set, get, moves) {
  const table = new Uint16Array(size * moves.length);
  const c = solved();
  for (let i = 0; i < size; i++) {
    for (let k = 0; k < moves.length; k++) { set(c, i); turn(c, moves[k]); table[i * moves.length + k] = get(c); }
  }
  return table;
}
// Breadth-first distance table over a product of two coordinates. The move of
// the first coordinate is stored pre-multiplied by the second's size, so a
// transition is one addition; what is left is the random touch of the distance
// byte, which is the table's real cost.
function bfsProduct(nA, nB, aMove, bMove, nm, stride, rootA, rootB) {
  const size = nA * nB;
  const dist = new Uint8Array(size).fill(255);
  const scaled = new Int32Array(aMove.length);
  for (let i = 0; i < aMove.length; i++) scaled[i] = aMove[i] * nB;
  let src = new Int32Array(size), dst = new Int32Array(size);
  const seen = new Uint8Array((size + 7) >> 3);
  const shift = 31 - Math.clz32(nB);
  const pow2 = (nB & (nB - 1)) === 0;
  const root = rootA * nB + rootB;
  dist[root] = 0; seen[root >> 3] = 1 << (root & 7); src[0] = root;
  let count = 1, depth = 0, done = 1;
  while (count > 0) {
    depth++;
    let nc = 0;
    for (let i = 0; i < count; i++) {
      const s = src[i];
      const pa = pow2 ? s >>> shift : (s / nB) | 0, pb = s - pa * nB;
      const ra = pa * stride, rb = pb * stride;
      for (let k = 0; k < nm; k++) {
        const j = scaled[ra + k] + bMove[rb + k];
        const byte = j >> 3, bit = 1 << (j & 7);
        if ((seen[byte] & bit) === 0) { seen[byte] |= bit; dist[j] = depth; done++; dst[nc++] = j; }
      }
    }
    const t = src; src = dst; dst = t; count = nc;
  }
  if (done !== size) throw new Error('table incomplete');
  return dist;
}

const T = { ready: false };
function init() {
  if (T.ready) return;
  const moves18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  T.twist = moveTable(N_TWIST, twistSet, twistGet, moves18);
  T.flip = moveTable(N_FLIP, flipSet, flipGet, moves18);
  T.slice = moveTable(N_SLICE, sliceSet, sliceGet, moves18);
  const eperm = MOVES2.map((m) => {
    const face = (m / 3) | 0, power = (m % 3) + 1;
    let perm = Array.from({ length: 12 }, (_, i) => i);
    const b = BASIC[face].ep;
    for (let p = 0; p < power; p++) perm = compose(perm, b);
    return perm;
  });
  T.cp2 = permMoveTable(8, MOVES2.map((m) => { const face = (m / 3) | 0, power = (m % 3) + 1; return movePerm(BASIC[face].cp, 8, power, 0); }));
  T.ep2 = permMoveTable(8, eperm.map((p) => p.slice(0, 8)));
  T.sp2 = permMoveTable(4, eperm.map((p) => p.slice(8, 12).map((v) => v - 8)));
  T.twistSlice = bfsProduct(N_TWIST, N_SLICE, T.twist, T.slice, 18, 18, 0, SLICE_G1);
  T.flipSlice = bfsProduct(N_FLIP, N_SLICE, T.flip, T.slice, 18, 18, 0, SLICE_G1);
  T.twistFlip = bfsProduct(N_TWIST, N_FLIP, T.twist, T.flip, 18, 18, 0, 0);
  T.cpSp = bfsProduct(N_CP, N_SP, T.cp2, T.sp2, 10, 10, 0, 0);
  T.epSp = bfsProduct(N_EPUD, N_SP, T.ep2, T.sp2, 10, 10, 0, 0);
  T.ready = true;
}

// -------------------------------------------------------------------- search
const INIT_LIMIT = 22; // longest solution the search will consider

function solveCube(cube0, budget, cap, maxD1, initBest) {
  init();
  const { twist, flip, slice, cp2, ep2, sp2, twistSlice: p1a, flipSlice: p1b, twistFlip: p1c, cpSp: p2a, epSp: p2b } = T;
  const tw0 = twistGet(cube0), fl0 = flipGet(cube0), sl0 = sliceGet(cube0);
  const path = new Int8Array(48);
  const work = solved();
  let spent = 0, stop = false, capHit = false, capLimit = 0;
  let bestLen = initBest > 0 && initBest <= INIT_LIMIT ? initBest : INIT_LIMIT + 1;
  let best = null, done = bestLen;
  const cache = new Map();

  function applyPath(n) {
    work.cp.set(cube0.cp); work.co.set(cube0.co); work.ep.set(cube0.ep); work.eo.set(cube0.eo);
    for (let i = 0; i < n; i++) turn(work, path[i]);
  }

  function phase2(depth, togo, cp, ep, sp, last) {
    if (++spent > budget) { stop = true; return false; }
    if (spent > capLimit) { capHit = true; return false; }
    if (togo === 0) return cp === 0 && ep === 0 && sp === 0;
    if (p2a[cp * N_SP + sp] > togo || p2b[ep * N_SP + sp] > togo) return false;
    const nx = NEXT2[last], n = nx.length;
    for (let k = 0; k < n; k++) {
      const m = nx[k], mi = M2IDX[m];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, cp2[cp * 10 + mi], ep2[ep * 10 + mi], sp2[sp * 10 + mi], FACE_OF[m])) return true;
      if (stop || capHit) return false;
    }
    return false;
  }

  function tryPhase2(depth, bound) {
    applyPath(depth);
    const cp = permIndex(work.cp, 8, 0), ep = permIndex(work.ep, 8, 0), sp = permIndex(work.ep, 4, 8);
    const last = depth === 0 ? 6 : FACE_OF[path[depth - 1]];
    const key = ((cp * N_SP + sp) * N_EPUD + ep) * 7 + last;
    const hit = cache.get(key);
    if (hit !== undefined && hit.length <= bound) {
      for (let i = 0; i < hit.length; i++) path[depth + i] = hit[i];
      done = depth + hit.length;
      return true;
    }
    const lb = Math.max(p2a[cp * N_SP + sp], p2b[ep * N_SP + sp]);
    if (lb > bound) return false;
    capHit = false;
    capLimit = spent + cap;
    for (let b = lb; b <= bound; b++) {
      if (phase2(depth, b, cp, ep, sp, last)) {
        done = depth + b;
        if (hit === undefined || hit.length > b) cache.set(key, Array.from(path.subarray(depth, depth + b)));
        return true;
      }
      if (stop || capHit) return false;
    }
    return false;
  }

  function phase1(depth, togo, tw, fl, sl, last, limit) {
    if (++spent > budget) { stop = true; return; }
    if (togo === 0) {
      if (tw === 0 && fl === 0 && sl === SLICE_G1) {
        const bound = limit - depth;
        if (bound >= 0 && tryPhase2(depth, bound)) {
          bestLen = done;
          best = Array.from(path.subarray(0, done));
        }
      }
      return;
    }
    const room = limit - depth;
    const hc = p1c[tw * N_FLIP + fl];
    if (hc > togo || hc > room) return;
    const ha = p1a[tw * N_SLICE + sl];
    if (ha > togo || ha > room) return;
    const hb = p1b[fl * N_SLICE + sl];
    if (hb > togo || hb > room) return;
    const nx = togo === 1 ? NEXT1_LAST[last] : NEXT1[last], n = nx.length;
    for (let k = 0; k < n; k++) {
      const m = nx[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, twist[tw * 18 + m], flip[fl * 18 + m], slice[sl * 18 + m], FACE_OF[m], limit);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 <= maxD1 && !stop; d1++) {
    const limit = Math.min(bestLen - 1, INIT_LIMIT);
    if (d1 <= limit) phase1(0, d1, tw0, fl0, sl0, 6, limit);
  }
  return { moves: best, nodes: Math.min(spent, budget) };
}

// ---------------------------------------------------------------- orientations
// A rotation of the whole cube is a bijection of its 54 sticker positions; with
// colours renamed by where each face lands, the rotated string is the same cube
// seen from another side, and a solution of it maps back face for face.
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const TVEC = [[1, 0, 0], [0, 0, -1], [1, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0]];
const BVEC = [[0, 0, -1], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const matVec = (m, v) => [
  m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
  m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
  m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
];
const pkey = (v) => (v[0] + 3) * 49 + (v[1] + 3) * 7 + (v[2] + 3);
function posOf(f, r, c) {
  return add(add(mul(NORMALS[f], 3), mul(TVEC[f], 2 * (c - 1))), mul(BVEC[f], 2 * (1 - r)));
}
const POS = new Map();
for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) POS.set(pkey(posOf(f, r, c)), { f, r, c });
function rotations() {
  const out = [];
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  for (const p of perms) for (let s = 0; s < 8; s++) {
    const signs = [(s & 1) ? -1 : 1, (s & 2) ? -1 : 1, (s & 4) ? -1 : 1];
    const m = new Array(9).fill(0);
    for (let i = 0; i < 3; i++) m[i * 3 + p[i]] = signs[i];
    const det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (det === 1) out.push(m);
  }
  return out;
}
const ROTS = rotations();
const faceOfNormal = (v) => {
  const hit = POS.get(pkey(mul(v, 3)));
  if (!hit) throw new Error('no face');
  return hit.f;
};
function rotateFacelets(s, m) {
  const out = new Array(54).fill('?');
  const colorMap = NORMALS.map((n) => faceOfNormal(matVec(m, n)));
  for (let p = 0; p < 54; p++) {
    const f = (p / 9) | 0, i = p % 9, r = (i / 3) | 0, c = i % 3;
    const hit = POS.get(pkey(matVec(m, posOf(f, r, c))));
    out[hit.f * 9 + hit.r * 3 + hit.c] = FACES[colorMap[FACES.indexOf(s[p])]];
  }
  return out.join('');
}
// a solution of the rotated cube, rewritten in the original frame
function backMap(m) {
  const phi = new Array(18);
  for (let f = 0; f < 6; f++) {
    const g = faceOfNormal(matVec(m, NORMALS[f]));
    for (let p = 0; p < 3; p++) phi[f * 3 + p] = g * 3 + p;
  }
  const out = new Array(18);
  for (let i = 0; i < 18; i++) out[phi[i]] = i;
  return out;
}

// --------------------------------------------------------------- entry point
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
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]], col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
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

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// A first pass buys each cube a handful of orientations; a cube whose answer is
// still long earns retries under more of them. Every number here is a node
// count, so two runs on the same set write the same bytes.
const FIRST_FAMILIES = 7;
const FIRST_INVERSES = 1;
const FIRST_BUDGET = 500000;
const PHASE2_CAP = 2500;
const RETRY_FAMILIES = 12;
const RETRY_CAP = 800;
const RETRY_AT = 18;
const RETRY_ROUNDS = 2;
const RETRY_MAX_PER_CUBE = 30000000;
const SET_NODES = 150000000;
const MAX_PHASE1 = 12;
const FALLBACK = 4000000;

// The orientations of one cube, each a search of its own: whole-cube rotations
// and, for as many of them as asked, the inverse cube as well.
function familyList(text, cube, rotations, inverses) {
  const out = [{ cube, back: null, inv: false }];
  for (let i = 1; i < rotations; i++) {
    let rc = null;
    try { rc = parseCube(rotateFacelets(text, ROTS[i])); } catch { rc = null; }
    if (rc) out.push({ cube: rc, back: backMap(ROTS[i]), inv: false });
  }
  for (let i = 0; i < inverses && i < out.length; i++) {
    const f = out[i];
    out.push({ cube: invertCube(f.cube), back: f.back, inv: true });
  }
  return out;
}

// Run one family list under one budget, each family told the best length so far.
function runFamilies(fams, budget, cap, bestLen) {
  let best = null, len = bestLen, nodes = 0;
  for (const f of fams) {
    const r = solveCube(f.cube, budget, cap, MAX_PHASE1, len);
    nodes += r.nodes;
    if (!r.moves) continue;
    let seq = f.inv ? invertMoves(r.moves) : r.moves;
    if (f.back) seq = seq.map((x) => f.back[x]);
    if (!best || seq.length < best.length) { best = seq; len = seq.length; }
  }
  return { best, nodes };
}

init();

const ids = readdirSync(I).filter((id) => {
  try { readFileSync(join(I, id, 'cube.txt')); return true; } catch { return false; }
}).sort();

const cubes = ids.map((id) => {
  const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  return { id, text, cube: parseCube(text), best: null, nodes: 0 };
});

let spent = 0;
for (const c of cubes) {
  if (c.cube === null) continue;
  const r = runFamilies(familyList(c.text, c.cube, FIRST_FAMILIES, FIRST_INVERSES), FIRST_BUDGET, PHASE2_CAP, 0);
  c.best = r.best;
  c.nodes += r.nodes;
  spent += r.nodes;
}

// Whatever the pool has left goes to the cubes that came out long, spread over
// more orientations than the first pass could afford.
for (let round = 0; round < RETRY_ROUNDS; round++) {
  const hard = cubes.filter((c) => c.best !== null && c.best.length >= RETRY_AT);
  const left = SET_NODES - spent;
  if (!hard.length || left <= 0) break;
  const pool = Math.min(left, hard.length * RETRY_MAX_PER_CUBE);
  const perFamily = Math.floor(pool / hard.length / (RETRY_FAMILIES * 2));
  if (perFamily < 20000) break;
  let used = 0;
  for (const c of hard) {
    const r = runFamilies(familyList(c.text, c.cube, RETRY_FAMILIES, RETRY_FAMILIES), perFamily, RETRY_CAP, c.best.length);
    c.nodes += r.nodes;
    used += r.nodes;
    if (r.best !== null && r.best.length < c.best.length) c.best = r.best;
  }
  spent += used;
}

for (const c of cubes) {
  // A cube with no answer costs its whole share: search once more, wider.
  if (c.cube !== null && c.best === null) {
    const r = solveCube(c.cube, FALLBACK, PHASE2_CAP, MAX_PHASE1, 0);
    if (r.moves) c.best = r.moves;
  }
  mkdirSync(join(O, c.id), { recursive: true });
  writeFileSync(join(O, c.id, 'solution.txt'), (c.best ? c.best.map(moveName).join(' ') : '') + '\n');
}
