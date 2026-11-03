"""Short hops: training-free long-horizon planning for JEPA world models.

`HopPlanner` is a drop-in replacement for stable-worldmodel's `CEMSolver`. Before each solve it
encodes the current observation and the goal with the world model's own encoder, runs Dijkstra
on a graph of encoded dataset frames, and, when the goal is far, hands the planner the dataset
image of a nearby waypoint instead of the goal. The world model, its cost and CEM are unchanged.

Graph: nodes are encoded dataset frames every `block` steps; edges link each frame to its
successor in the same episode (cost 1) and to its `knn` nearest neighbours in latent space
(cost `phi`). The latent decides which states are linked; paths are scored by counting edges,
with a fixed cost per switch between episodes.
"""

import numpy as np
import scipy.sparse as sp
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from scipy.sparse.csgraph import dijkstra
from stable_worldmodel.solver.cem import CEMSolver
from torchvision.transforms import v2 as transforms


def encode(model, pix):
    """(B, T, C, H, W) normalized images -> (B, T, D) latents, for HamJEPA- or LeWM-style models."""
    if hasattr(model, "encode_frames"):
        return model.encode_frames(pix)[1].float()
    return model.encode({"pixels": pix})["emb"].float()


class HopPlanner(CEMSolver):
    """CEM toward graph waypoints.

    Args:
        cache: latent cache from `short_hops/build_cache.py` (encoded dataset frames).
        dataset_name: the evaluation dataset; its test episodes are excluded from the graph.
        eval_seed, num_eval_total, goal_offset: the evaluation's episode draw, used to find
            and exclude the test episodes (same code path as the benchmark's eval script).
        hop: waypoint distance in graph nodes (= the model's planning horizon, 5 blocks).
        margin: plan straight at the goal when it is within hop + margin blocks.
        phi: cost of a neighbour edge (switch penalty); successor edges cost 1.
        knn: nearest neighbours per node; edge_cap: drop neighbour edges longer than edge_cap * d1.
        veto_blocks: keep the direct plan if the model expects to end within this many blocks of
            the goal; None disables the veto (use it when one block spans most of the latent space).
    """

    def __init__(self, *args, cache, dataset_name, eval_seed, num_eval_total, goal_offset,
                 hop=5, margin=2.0, phi=2.0, knn=8, edge_cap=2.0, block=5, n_graph_eps=4000,
                 graph_seed=0, img_size=224, veto_blocks=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.hop, self.margin, self.knn, self.block = int(hop), float(margin), int(knn), int(block)
        self.veto_blocks = None if veto_blocks in (None, "none", "None") else float(veto_blocks)
        self.img_tf = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                                          transforms.Normalize(**spt.data.dataset_stats.ImageNet),
                                          transforms.Resize(size=img_size)])

        # Test episodes of the evaluation (same draw as the benchmark's eval script), excluded below.
        ds = swm.data.HDF5Dataset(dataset_name, keys_to_cache=[])
        self.ds = ds
        col = "episode_idx" if "episode_idx" in ds.column_names else "ep_idx"
        episode_idx, step_idx = ds.get_col_data(col), ds.get_col_data("step_idx")
        episodes = np.unique(episode_idx)
        lengths = np.array([step_idx[episode_idx == ep].max() + 1 for ep in episodes])
        max_start = dict(zip(episodes, lengths - goal_offset - 1))
        valid = np.nonzero(step_idx <= np.array([max_start[ep] for ep in episode_idx]))[0]
        chosen = valid[np.random.default_rng(eval_seed).choice(len(valid) - 1, size=num_eval_total, replace=False)]
        offsets = np.asarray(ds.offsets)
        test_eps = set((np.searchsorted(offsets, chosen, side="right") - 1).tolist())

        # Graph over cached latents.
        cache = torch.load(cache, map_location="cpu")
        ep_all, step_all = cache["ep"].numpy(), cache["step"].numpy()
        eligible = np.setdiff1d(np.unique(ep_all), np.array(sorted(test_eps)))
        graph_eps = np.random.default_rng(graph_seed).choice(eligible, size=min(n_graph_eps, len(eligible)), replace=False)
        sel = np.nonzero(np.isin(ep_all, graph_eps) & (step_all % self.block == 0))[0]
        X = cache["s"][sel].float().to(self.device)
        n_ep, n_st = ep_all[sel], step_all[sel]
        self.node_row = offsets[n_ep] + n_st                      # dataset row of each node's image
        succ = (n_ep[1:] == n_ep[:-1]) & (n_st[1:] == n_st[:-1] + self.block)
        sm = torch.from_numpy(succ).to(self.device)
        self.d1 = (X[1:][sm] - X[:-1][sm]).norm(dim=-1).median().item()   # latent length of one block
        rows, cols = list(np.nonzero(succ)[0]), list(np.nonzero(succ)[0] + 1)
        w = [1.0] * int(succ.sum())
        for chunk in torch.arange(len(X), device=self.device).split(4096):
            d, j = torch.cdist(X[chunk], X).topk(self.knn + 1, largest=False)
            d, j = d[:, 1:].cpu().numpy(), j[:, 1:].cpu().numpy()
            keep = (d <= edge_cap * self.d1).reshape(-1)
            rows += np.repeat(chunk.cpu().numpy(), self.knn)[keep].tolist()
            cols += j.reshape(-1)[keep].tolist()
            w += np.maximum(d.reshape(-1)[keep] / self.d1, float(phi)).tolist()
        self.G = sp.csr_matrix((w, (rows, cols)), shape=(len(X), len(X)))
        self.X = X
        print(f"[HopPlanner] {len(X)} nodes, {self.G.nnz} edges, {len(graph_eps)} episodes "
              f"({len(test_eps)} test episodes excluded), d1={self.d1:.3f}", flush=True)

    def path(self, s_cur, s_goal):
        """Shortest graph path from the current latent to the goal latent, and its cost in blocks."""
        _, js = torch.cdist(s_cur[None], self.X)[0].topk(self.knn, largest=False)
        dg, jg = torch.cdist(s_goal[None], self.X)[0].topk(self.knn, largest=False)
        dist, pred, _ = dijkstra(self.G, directed=True, indices=js.cpu().numpy(), return_predecessors=True, min_only=True)
        tot = dist[jg.cpu().numpy()] + dg.cpu().numpy() / self.d1
        b = int(np.argmin(tot))
        if not np.isfinite(tot[b]):
            return None, np.inf
        node, path = int(jg[b]), []
        while node >= 0:
            path.append(node)
            node = pred[node]
        return path[::-1], float(tot[b])

    def _node_image(self, node, like):
        self.ds._open()
        img = self.ds.h5_file["pixels"][int(self.node_row[node])]
        t = self.img_tf(img).to(like.device, like.dtype)
        return t.expand_as(like) if t.dim() == like.dim() else t.view(*([1] * (like.dim() - t.dim())), *t.shape).expand_as(like)

    @staticmethod
    def _subset(info_dict, idx, n):
        out, sel = {}, [int(i) for i in idx]
        for k, v in info_dict.items():
            if (torch.is_tensor(v) or isinstance(v, np.ndarray)) and v.ndim > 0 and v.shape[0] == n:
                out[k] = v[idx]
            elif isinstance(v, (list, tuple)) and len(v) == n:
                out[k] = type(v)(v[i] for i in sel)
            else:
                out[k] = v
        return out

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        pix, goal = info_dict["pixels"], info_dict["goal"]
        n = len(pix)
        new_goal = goal.clone() if torch.is_tensor(goal) else torch.as_tensor(goal).clone()
        far = []                                                   # envs offered a waypoint
        for i in range(n):
            p_i = torch.as_tensor(pix[i]).to(self.device).float()
            g_i = torch.as_tensor(goal[i]).to(self.device).float()
            p_i = p_i if p_i.dim() == 4 else p_i.unsqueeze(0)
            g_i = g_i if g_i.dim() == 4 else g_i.unsqueeze(0)
            s_cur = encode(self.model, p_i.unsqueeze(0))[0, -1]
            s_goal = encode(self.model, g_i[-1:].unsqueeze(0))[0, -1]
            path, d = self.path(s_cur, s_goal)
            if path is not None and d > self.hop + self.margin:
                node = path[min(self.hop, len(path) - 1)]
                new_goal[i] = self._node_image(node, new_goal[i]).to(new_goal.device, new_goal.dtype)
                far.append(i)

        # Plan straight at the goal first; keep that plan where the model expects to reach the goal
        # (veto), and replan toward the waypoint elsewhere.
        out = super().solve(info_dict, init_action=init_action)
        if far and self.veto_blocks is not None:
            costs = np.asarray(out["costs"], dtype=np.float64)
            far = [i for i in far if costs[i] > (self.veto_blocks * self.d1) ** 2]
        if far:
            idx = torch.tensor(far)
            sub = self._subset({**info_dict, "goal": new_goal}, idx if torch.is_tensor(pix) else idx.numpy(), n)
            out_w = super().solve(sub, init_action=init_action[idx] if torch.is_tensor(init_action) else None)
            acts = out["actions"].clone()
            acts[idx] = out_w["actions"]
            out["actions"] = acts
        return out
