// Toy 2D version of the hop planner: two rooms joined by a door, offline trajectories as the dataset,
// an exact short-horizon local planner, and graph waypoints. No DOM code here (tested with Node).
(function (root) {
  "use strict";
  const B = 0.1;            // one block, in world units
  const STEPS = 5;          // environment steps per block
  const STEP = B / STEPS;
  const M = 0.015;          // wall margin
  const WALLS = [{ x: 0.5, y0: 0.0, y1: 0.64 }, { x: 0.5, y0: 0.86, y1: 1.0 }];
  const DOOR = { y0: 0.64, y1: 0.86 };
  const SUCCESS = 0.05;     // half a block
  const N_TRAJ = 90, KNN = 8;

  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const inWallY = (y) => WALLS.some((w) => y >= w.y0 - M && y <= w.y1 + M);
  const side = (p) => (p[0] < 0.5 ? -1 : 1);

  // One environment step with wall sliding.
  function move(p, dx, dy) {
    const x = p[0], y = p[1];
    let nx = clamp(x + dx, M, 1 - M), ny = clamp(y + dy, M, 1 - M);
    if (x <= 0.5 - M && nx > 0.5 - M && inWallY(ny)) nx = 0.5 - M;
    if (x >= 0.5 + M && nx < 0.5 + M && inWallY(ny)) nx = 0.5 + M;
    if (Math.abs(nx - 0.5) < M && inWallY(ny)) ny = y;
    return [nx, ny];
  }
  // Does the straight segment a-b pass through a wall?
  function crossesWall(a, b) {
    if ((a[0] - 0.5) * (b[0] - 0.5) > 0) return false;
    if (a[0] === b[0]) return inWallY(a[1]);
    const t = (0.5 - a[0]) / (b[0] - a[0]);
    return inWallY(a[1] + t * (b[1] - a[1]));
  }
  function freePoint(r) {
    for (;;) {
      const p = [0.05 + 0.9 * r(), 0.05 + 0.9 * r()];
      if (Math.abs(p[0] - 0.5) > 0.06) return p;
    }
  }
  function snapFree(p) {
    let x = clamp(p[0], 0.03, 0.97), y = clamp(p[1], 0.03, 0.97);
    if (Math.abs(x - 0.5) < 0.04) x = x < 0.5 ? 0.46 : 0.54;
    return [x, y];
  }

  // Offline dataset: trajectories between random points, through the door when they change room.
  function makeData(seed) {
    const r = mulberry32(seed), trajs = [];
    for (let i = 0; i < N_TRAJ; i++) {
      let p = freePoint(r);
      const end = freePoint(r), subs = [];
      if (side(p) !== side(end)) {
        const yd = DOOR.y0 + 0.04 + (DOOR.y1 - DOOR.y0 - 0.08) * r();
        subs.push([0.5 + side(p) * 0.07, yd], [0.5 - side(p) * 0.07, yd]);
      }
      subs.push(end);
      const pts = [p.slice()];
      let h = Math.atan2(subs[0][1] - p[1], subs[0][0] - p[0]);
      for (let b = 0; b < 40 && subs.length; b++) {
        const t = subs[0];
        let d = Math.atan2(t[1] - p[1], t[0] - p[0]) - h;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        h += 0.7 * d + (r() - 0.5) * 0.8;
        for (let s = 0; s < STEPS; s++) p = move(p, Math.cos(h) * STEP, Math.sin(h) * STEP);
        pts.push(p.slice());
        if (dist(p, t) < 0.6 * B) subs.shift();
      }
      trajs.push(pts);
    }
    return trajs;
  }

  // Graph: successor edges cost 1 block; neighbour edges cost max(d/d1, phi) ("count") or d/d1 ("sum").
  function buildGraph(trajs, mode, phi) {
    const nodes = [];
    trajs.forEach((t, ti) => t.forEach((p, k) => nodes.push({ p, traj: ti, k })));
    const n = nodes.length, adj = Array.from({ length: n }, () => []);
    const succ = [];
    for (let i = 0; i + 1 < n; i++) {
      if (nodes[i].traj === nodes[i + 1].traj) { adj[i].push([i + 1, 1, 0]); succ.push(dist(nodes[i].p, nodes[i + 1].p)); }
    }
    succ.sort((a, b) => a - b);
    const d1 = succ[Math.floor(succ.length / 2)];
    for (let i = 0; i < n; i++) {
      const cand = [];
      for (let j = 0; j < n; j++) if (j !== i) cand.push([dist(nodes[i].p, nodes[j].p), j]);
      cand.sort((a, b) => a[0] - b[0]);
      for (let c = 0; c < KNN; c++) {
        const [d, j] = cand[c];
        if (d > 2 * d1 || crossesWall(nodes[i].p, nodes[j].p)) continue;
        adj[i].push([j, mode === "count" ? Math.max(d / d1, phi) : d / d1, 1]);
      }
    }
    return { nodes, adj, d1 };
  }

  function nearest(G, p, k) {
    const c = [];
    G.nodes.forEach((nd, i) => { if (!crossesWall(p, nd.p)) c.push([dist(p, nd.p), i]); });
    c.sort((a, b) => a[0] - b[0]);
    return c.slice(0, k);
  }
  // Dijkstra from the current state's k nearest nodes; the goal side is charged its distance in blocks.
  function shortestPath(G, p, goal) {
    const n = G.nodes.length, D = new Float64Array(n).fill(Infinity), P = new Int32Array(n).fill(-1);
    const heap = [];
    const push = (d, i) => { heap.push([d, i]); let c = heap.length - 1; while (c > 0) { const q = (c - 1) >> 1; if (heap[q][0] <= heap[c][0]) break; [heap[q], heap[c]] = [heap[c], heap[q]]; c = q; } };
    const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let c = 0; for (;;) { const l = 2 * c + 1, r = l + 1; let m = c; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === c) break; [heap[m], heap[c]] = [heap[c], heap[m]]; c = m; } } return top; };
    for (const [, i] of nearest(G, p, KNN)) { D[i] = 0; push(0, i); }
    while (heap.length) {
      const [d, i] = pop();
      if (d > D[i]) continue;
      for (const [j, w] of G.adj[i]) if (d + w < D[j]) { D[j] = d + w; P[j] = i; push(D[j], j); }
    }
    let best = Infinity, end = -1;
    for (const [dg, j] of nearest(G, goal, KNN)) { const t = D[j] + dg / G.d1; if (t < best) { best = t; end = j; } }
    if (end < 0 || !isFinite(best)) return null;
    const path = [];
    for (let i = end; i >= 0; i = P[i]) path.push(i);
    path.reverse();
    let switches = 0;
    for (let e = 0; e + 1 < Math.min(path.length, 6); e++) if (G.nodes[path[e]].traj !== G.nodes[path[e + 1]].traj) switches++;
    return { path, d: best, switches };
  }

  // Exact short-horizon local planner: best constant heading over h blocks (stops on the target if it gets there).
  function rollout(p, heading, target, blocks) {
    const out = [];
    let q = p.slice();
    for (let s = 0; s < blocks * STEPS; s++) {
      if (dist(q, target) <= STEP) { const r = move(q, target[0] - q[0], target[1] - q[1]); q = r; }
      else q = move(q, Math.cos(heading) * STEP, Math.sin(heading) * STEP);
      out.push(q);
    }
    return out;
  }
  function localPlan(p, target, blocks) {
    let best = null, bestCost = Infinity;
    const hs = [Math.atan2(target[1] - p[1], target[0] - p[0])];
    for (let a = 0; a < 48; a++) hs.push((a / 48) * 2 * Math.PI);
    for (const h of hs) {
      const tr = rollout(p, h, target, blocks), c = dist(tr[tr.length - 1], target);
      if (c < bestCost - 1e-9) { bestCost = c; best = tr; }
    }
    return { traj: best, cost: bestCost };
  }

  // Shortest free-space length start -> goal (straight, or through the door centre), in blocks.
  function trueBlocks(a, b) {
    if (side(a) === side(b) && !crossesWall(a, b)) return dist(a, b) / B;
    const dc = [0.5, (DOOR.y0 + DOOR.y1) / 2];
    return (dist(a, dc) + dist(dc, b)) / B;
  }

  // One episode. Direct: plan h blocks at the goal, execute, replan. Hops: Algorithm 1 of the paper.
  function runEpisode(G, start, goal, o) {
    const budget = Math.max(10, Math.ceil(2 * trueBlocks(start, goal)));
    let p = start.slice();
    const trail = [p.slice()], hops = [];
    for (let blk = 0; blk < budget; blk += o.h) {
      if (dist(p, goal) <= SUCCESS) break;
      let target = goal, info = null;
      if (o.graph) {
        const sp = shortestPath(G, p, goal);
        info = { at: trail.length - 1, path: sp ? sp.path : null, d: sp ? sp.d : Infinity, switches: sp ? sp.switches : 0, waypoint: null };
        if (sp && sp.d > o.h + o.m) {
          const direct = localPlan(p, goal, o.h);
          if (!(o.veto && direct.cost <= B)) {
            target = G.nodes[sp.path[Math.min(o.h, sp.path.length - 1)]].p;
            info.waypoint = target;
          }
        }
        hops.push(info);
      }
      const plan = localPlan(p, target, Math.min(o.h, budget - blk)).traj;
      for (const q of plan) { p = q; trail.push(p.slice()); if (dist(p, goal) <= SUCCESS) break; }
    }
    const success = dist(p, goal) <= SUCCESS;
    return { trail, hops, success, budget, blocksUsed: Math.ceil((trail.length - 1) / STEPS) };
  }

  const api = { B, STEPS, WALLS, DOOR, SUCCESS, makeData, buildGraph, shortestPath, runEpisode, trueBlocks, snapFree, dist };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HopDemo = api;
})(typeof window !== "undefined" ? window : this);
