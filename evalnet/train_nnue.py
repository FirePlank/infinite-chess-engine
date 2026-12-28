#!/usr/bin/env python3
"""Trains the board NNUE (src/eval_net/nnue.rs) on `export_eval_features --nnue-out` records
and writes its AINNUE01 blob (AINNUE02 with --buckets 8).

The net predicts the whole side-to-move score (no HCE base); the engine blends it with the
generic evaluator. Each data set is a prefix with .rec/.sp/.meta files; a `prefix@w` weight
repeats it. Validation is split by game, and it reports the blend the engine plays, scored
against the same targets as the Stage-A trainer:

    target = lam * sigmoid(teacher / K) + (1 - lam) * wdl        (side to move)

Integer contract (with the Stage-A head of export_eval_net.py after the accumulators):
    acc_v = ft_b + sum(ft_w[f]) over view v's features;  a_v = clamp(acc_v, 0, 64)
    head inputs = (Stage-A inputs, a_us, a_them), each read as x_int / 64
"""

import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn

from train_eval_net import EvalNet, fake_quant, IN_SCALE, OUT_SCALE

QA = 64.0
# The rows are summed in steps this many times finer than the head reads them in (the engine's
# 1 << ACC_SHIFT); the exported biases hold half a step of the head's, so that its shift rounds.
FINER = 16
QW = QA * FINER
# The head's three layers in steps 1/254, 1/128 and 1/512, finer than EvalNet's own by these. The
# accumulator inputs of layer 1 and all of layer 2 are i8 in the engine, so their size is limited.
K1, K2, K3 = 2, 2, 8
# Output buckets: the last non-pawn count each head 0..6 covers (src/eval_net/nnue.rs BUCKET_EDGES).
BUCKET_EDGES = np.array([6, 8, 11, 14, 17, 21, 26])
NT, AXIS2, PAWN_T = 20, 225, 19
STANDALONE_TAG = 0x0053_4100_0000_0000
FT_WMAX = 0.375
# A drawn game with a record at this ply or later was stopped by the match program's move limit.
CAP_PLY, SCORE_K = 286, 532.0
S1, S2 = 7, 7


def rec_dtype(dense):
    return np.dtype([
        ("x", "<i2", (dense,)), ("engine", "<i2"), ("teacher", "<i2"), ("wdl", "u1"),
        ("vid", "u1"), ("source", "u1"), ("pad", "u1"), ("n0", "<u2"), ("n1", "<u2"),
        ("gid", "<u4"), ("ply", "<u2"), ("nn", "<i2"),
    ])


def uncap_draws(rec):
    """Match games stop at 300 plies and count as draws there, whoever was winning. Such a game
    (a draw with a record in its last few plies) gets the result its last four search scores
    expect instead. `rec` needs a float `wdl`, 0 to 2 for the side to move; returns the number
    of records changed."""
    order = np.lexsort((rec["ply"], rec["gid"]))
    gid, ply, wdl = rec["gid"][order], rec["ply"][order], rec["wdl"][order]
    white = np.where(ply % 2 == 0, 1.0, -1.0)
    score = np.clip(rec["teacher"][order].astype(np.float64), -3000, 3000) * white
    first = np.concatenate([[0], np.nonzero(np.diff(gid))[0] + 1])
    end = np.append(first[1:], len(gid))
    last4 = np.minimum(4, end - first)
    total = np.concatenate([[0], np.cumsum(score)])
    mean = (total[end] - total[end - last4]) / last4
    capped = np.repeat((ply[end - 1] >= CAP_PLY) & (wdl[end - 1] == 1), end - first)
    expect = np.repeat(np.tanh(mean / (2 * SCORE_K)), end - first)
    rec["wdl"][order[capped]] = (1 + expect * white)[capped]
    return int(capped.sum())


def load_sets(specs, device, max_records=0, sample=1.0, seed=1, td=None):
    """Each set memory-mapped; a random `sample` of its records (whole games stay
    together) and their sparse features are copied out in chunks."""
    meta, parts = None, []
    rng = np.random.default_rng(seed)
    for si, spec in enumerate(specs):
        prefix, _, w = spec.partition("@")
        m = json.load(open(prefix + ".meta"))
        # The accumulator width (and the schema bits it sets) is a training choice, not a layout.
        same = lambda a, b: all(a[k] == b[k] for k in ("num_sparse", "dense", "qa"))
        assert meta is None or same(m, meta), f"{prefix}: layout differs from the first set"
        meta = meta or m
        rec_all = np.memmap(prefix + ".rec", dtype=rec_dtype(m["dense"]), mode="r")
        sp_all = np.memmap(prefix + ".sp", dtype="<u2", mode="r")
        if max_records:
            rec_all = rec_all[:max_records]
        lens_all = rec_all["n0"].astype(np.int64) + rec_all["n1"].astype(np.int64)
        off_all = np.concatenate([[0], np.cumsum(lens_all)[:-1]])
        assert off_all[-1] + lens_all[-1] <= len(sp_all), f"{prefix}: sparse stream too short"
        if sample < 1.0:
            gid = np.asarray(rec_all["gid"]).astype(np.uint64)
            keep_game = rng.random(int(gid.max()) + 1) < sample
            sel = np.nonzero(keep_game[gid])[0]
        else:
            sel = np.arange(len(rec_all))
        small = [(n, np.float32 if n == "wdl" else rec_all.dtype.fields[n][0])
                 for n in rec_all.dtype.names if n != "x"]
        rec = np.empty(len(sel), dtype=small)
        # What the result half of the training target reads: the bare result, or the set's own
        # game-course targets (game_course.py), one column per decay.
        course = None
        if td is not None and os.path.exists(prefix + ".td"):
            all_td = np.memmap(prefix + ".td", dtype="<f4", mode="r").reshape(len(lens_all), -1)
            course = np.asarray(all_td[sel, td])
        x = np.empty((len(sel), m["dense"]), dtype=np.int16)
        sp_parts = []
        nonpawn = np.empty(len(sel), dtype=np.int64)
        for i in range(0, len(sel), 1_000_000):
            s_ = sel[i : i + 1_000_000]
            chunk = rec_all[s_]
            x[i : i + len(s_)] = chunk["x"]
            for n, _ in small:
                rec[n][i : i + len(s_)] = chunk[n]
            del chunk
            ln, st = lens_all[s_], off_all[s_]
            idx = np.repeat(st - (np.cumsum(ln) - ln), ln) + np.arange(int(ln.sum()))
            sp_parts.append(np.asarray(sp_all[idx]))
            # View 0 lists every coloured piece but its own anchor king: count its pawns.
            pawn = np.concatenate([[0], np.cumsum((sp_parts[-1] // AXIS2) % NT == PAWN_T, dtype=np.int64)])
            n0c = rec["n0"][i : i + len(s_)].astype(np.int64)
            start = np.cumsum(ln) - ln
            nonpawn[i : i + len(s_)] = n0c + 1 - (pawn[start + n0c] - pawn[start])
        sp = np.concatenate(sp_parts) if sp_parts else np.zeros(0, np.uint16)
        lens = rec["n0"].astype(np.int64) + rec["n1"].astype(np.int64)
        off = np.concatenate([[0], np.cumsum(lens)[:-1]])
        capped = uncap_draws(rec) if len(rec) else 0
        del rec_all, sp_all
        parts.append((rec, x, sp, off, float(w or 1), si, nonpawn, course))
        print(f"{prefix}: {len(rec):,} records x{float(w or 1):g}, {len(sp) / max(len(rec), 1):.1f} features each"
              + (", game-course targets" if course is not None else "")
              + (f", {capped:,} from games stopped at the move limit" if capped else ""))
    return meta, parts


def to_device(parts, device, x_on_cpu=False):
    """One flat set on the device; repeated sets are indexed more than once instead of copied."""
    xs, eng, tea, wdl, crs, src, n0, n1, off, sps, gid, nn_rs, vid, npw = ([] for _ in range(14))
    base, index = 0, []
    first = 0
    for rec, x, sp, o, w, si, nonpawn, course in parts:
        npw.append(torch.from_numpy(nonpawn))
        xs.append(torch.from_numpy(x))
        eng.append(torch.from_numpy(rec["engine"].astype(np.float32)))
        tea.append(torch.from_numpy(rec["teacher"].astype(np.float32)))
        wdl.append(torch.from_numpy(rec["wdl"].astype(np.float32) / 2.0))
        crs.append(wdl[-1] if course is None else torch.from_numpy(course))
        src.append(torch.from_numpy(rec["source"].astype(np.int64)))
        n0.append(torch.from_numpy(rec["n0"].astype(np.int32)))
        n1.append(torch.from_numpy(rec["n1"].astype(np.int32)))
        off.append(torch.from_numpy(o + base))
        sps.append(torch.from_numpy(sp.view(np.int16)))
        gid.append(torch.from_numpy(rec["gid"].astype(np.int64) + (si << 32)))
        nn_rs.append(torch.from_numpy(rec["nn"].astype(np.int32)))
        vid.append(torch.from_numpy(rec["vid"].astype(np.int64)))
        index.append((first, len(rec), w))
        first += len(rec)
        base += len(sp)
    del rec, x, sp, o, nonpawn, course
    parts.clear()  # the caller's list: each source frees once its tensors are joined

    def cat(t, on_cpu=False):
        if on_cpu and len(t) > 1:
            # Joined piece by piece, each source freed once copied: the inputs are most of the memory.
            r, at = torch.empty((sum(len(p) for p in t), *t[0].shape[1:]), dtype=t[0].dtype), 0
            while t:
                p = t.pop(0)
                r[at : at + len(p)] = p
                at += len(p)
                del p
            return r
        r = t[0] if on_cpu else torch.cat(t).to(device)
        t.clear()
        return r
    d = dict(x=cat(xs, x_on_cpu), engine=cat(eng), teacher=cat(tea), wdl=cat(wdl), course=cat(crs), source=cat(src),
             n0=cat(n0), n1=cat(n1), off=cat(off), sp=cat(sps, x_on_cpu), gid=cat(gid), nn=cat(nn_rs), vid=cat(vid),
             nonpawn=cat(npw))
    return d, index


def bucket_of(nonpawn, n_buckets):
    """The head a position reads: by non-pawn pieces on the board, or 0 with one head."""
    if n_buckets == 1:
        return torch.zeros_like(nonpawn)
    edges = torch.as_tensor(BUCKET_EDGES, device=nonpawn.device)
    return torch.searchsorted(edges, nonpawn.contiguous(), right=False)


def head_forward(h, x):
    """EvalNet.forward in the head's finer steps."""
    if not h.qat:
        return h(x)
    lin, fq = nn.functional.linear, fake_quant
    a = lin(x, fq(h.l1.weight, 127.0 * K1), fq(h.l1.bias, 127.0 * 64.0 * K1))
    a = torch.clamp(fq(a, 127.0, torch.floor), 0.0, 1.0)
    a = lin(a, fq(h.l2.weight, 64.0 * K2), fq(h.l2.bias, 127.0 * 64.0 * K2))
    a = torch.clamp(fq(a, 127.0, torch.floor), 0.0, 1.0)
    return lin(a, fq(h.l3.weight, 64.0 * K3), fq(h.l3.bias, 64.0 * 127.0 * K3)).squeeze(-1)


class Nnue(nn.Module):
    def __init__(self, num_sparse, acc, dense, h1, h2, n_buckets=1):
        super().__init__()
        self.acc = acc
        self.ft = nn.Parameter(torch.empty(num_sparse, acc).uniform_(-0.05, 0.05))
        self.ft_b = nn.Parameter(torch.full((acc,), 0.3))
        self.heads = nn.ModuleList([EvalNet(dense + 2 * acc, h1, h2) for _ in range(n_buckets)])
        self.qat = False

    def load_state_dict(self, sd, strict=True):
        # One-head checkpoints name their head `head`; every bucket starts from it.
        if any(k.startswith("head.") for k in sd):
            sd = {k: v for k, v in sd.items() if not k.startswith("head.")} | {
                f"heads.{i}.{k[5:]}": v for i in range(len(self.heads)) for k, v in sd.items() if k.startswith("head.")}
        # Features added since the checkpoint start from nothing.
        if len(sd["ft"]) < len(self.ft):
            sd = sd | {"ft": torch.cat([sd["ft"], sd["ft"].new_zeros(len(self.ft) - len(sd["ft"]), self.acc)])}
        return super().load_state_dict(sd, strict)

    def set_qat(self, on):
        self.qat = on
        for h in self.heads:
            h.qat = on

    def forward(self, x, flat, bag_off, batch, bucket):
        w, b = self.ft, self.ft_b
        if self.qat:
            w, b = fake_quant(w, QW), fake_quant(b, QW)
        a = nn.functional.embedding_bag(flat, w, bag_off, mode="sum") + b
        if self.qat:
            a = fake_quant(a + 0.5 / QA, QA, torch.floor)  # halves go up, as in the engine
        a = torch.clamp(a, 0.0, 1.0).view(batch, 2 * self.acc)
        inp = torch.cat([x, a], dim=1)
        if len(self.heads) == 1:
            return head_forward(self.heads[0], inp)
        out = torch.stack([head_forward(h, inp) for h in self.heads], dim=1)
        return out.gather(1, bucket.view(-1, 1)).squeeze(1)

    def clamp_weights(self):
        with torch.no_grad():
            self.ft.clamp_(-FT_WMAX, FT_WMAX)
            self.ft_b.clamp_(-FT_WMAX, FT_WMAX)
        for h in self.heads:
            h.clamp_weights()
            with torch.no_grad():
                h.l1.weight[:, -2 * self.acc :].clamp_(-1.0 / K1, 1.0 / K1)
                h.l2.weight.clamp_(-127.0 / 64.0 / K2, 127.0 / 64.0 / K2)


def mirror_rows(n):
    """For each sparse row the row of the same piece on the other side of its view's royal (x offset
    negated): the board rows and the pawn promotion rows, as axis_bucket in src/eval_net/nnue.rs
    orders them. Relation rows have no side. Infinite chess has no left or right, so a mirrored
    position is worth the same."""
    ax = torch.tensor([6, 5, 4, 3, 2, 1, 0, 8, 7, 10, 9, 12, 11, 14, 13])
    p, board = torch.arange(n), 2 * NT * AXIS2
    i = torch.arange(board)
    p[:board] = i - i % AXIS2 + ax[i % AXIS2 // 15] * 15 + i % 15
    j = torch.arange(2 * 8 * 15)
    p[board : board + len(j)] = board + j - j % 15 + ax[j % 15]
    return p


def gather(d, ids, mirror=None):
    """The inputs of positions `ids`; with `mirror` (mirror_rows) a random half of them mirrored."""
    n0, n1, start = d["n0"][ids].long(), d["n1"][ids].long(), d["off"][ids]
    lens = n0 + n1
    total = int(lens.sum())
    seg = torch.repeat_interleave(start - (torch.cumsum(lens, 0) - lens), lens)
    idx = seg + torch.arange(total, device=ids.device)
    flat = d["sp"][idx.to(d["sp"].device)].to(ids.device, non_blocking=True).long()
    sizes = torch.stack([n0, n1], 1).reshape(-1)
    bag_off = torch.cumsum(sizes, 0) - sizes
    if mirror is not None:
        on = torch.repeat_interleave(torch.rand(len(ids), device=ids.device) < 0.5, lens)
        flat = torch.where(on, mirror[flat], flat)
    x = d["x"][ids.to(d["x"].device)].to(ids.device, non_blocking=True)
    return x.float() / IN_SCALE, flat, bag_off, d["bucket"][ids]


def targets(d, ids, lam, k, end="wdl"):
    l = lam[d["source"][ids].clamp(max=len(lam) - 1)]
    return l * torch.sigmoid(d["teacher"][ids] / k) + (1.0 - l) * d[end][ids]


def evaluate(model, d, ids, lam, k, batch=32768):
    """Mean losses of the engine's current eval, the NNUE alone, blends at 25/50/75%, the
    engine scaled by 0.75/0.5 (blending also shrinks the eval, which alone can help), and
    the 50% blend with the net the records were exported with (the net to beat)."""
    model.eval()
    sums = np.zeros(8)
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            b = ids[i : i + batch]
            x, flat, bag, bk = gather(d, b)
            nn_cp = model(x, flat, bag, len(b), bk) * OUT_SCALE
            t = targets(d, b, lam, k)
            e = d["engine"][b]
            outs = [e, nn_cp] + [(e * (100 - s) + nn_cp * s) / 100 for s in (25, 50, 75)] + [e * 0.75, e * 0.5]
            outs.append((e + d["nn"][b].to(e.device, torch.float32)) / 2)
            for j, o in enumerate(outs):
                sums[j] += float(((torch.sigmoid(o / k) - t) ** 2).sum())
    model.train()
    return sums / len(ids)


def export(model, meta, path):
    """Writes AINNUE01 for one head, else AINNUE02: the bucket count after the layout, then
    every head's AEVNET01 block in bucket order."""
    ft = np.clip(np.round(model.ft.detach().cpu().numpy() * QW), -32767, 32767).astype("<i2")
    fb = np.clip(np.round(model.ft_b.detach().cpu().numpy() * QW) + FINER // 2, -32767, 32767).astype("<i2")
    q = lambda w, s, top=32767: np.clip(np.round(w * s), -top, top).astype("<i2")
    heads = []
    for h in model.heads:
        w1, b1 = h.l1.weight.detach().cpu().numpy(), h.l1.bias.detach().cpu().numpy()
        w2, b2 = h.l2.weight.detach().cpu().numpy(), h.l2.bias.detach().cpu().numpy()
        w3, b3 = h.l3.weight.detach().cpu().numpy()[0], float(h.l3.bias.detach().cpu().numpy()[0])
        heads.append({
            "l1_w": q(w1, 127.0 * K1), "l1_b": np.round(b1 * 127.0 * 64.0 * K1).astype("<i4"),
            "l2_w": q(w2, 64.0 * K2, 127), "l2_b": np.round(b2 * 127.0 * 64.0 * K2).astype("<i4"),
            "l3_w": q(w3, 64.0 * K3), "l3_b": int(round(b3 * 64.0 * 127.0 * K3)),
            "out_scale": np.float32(OUT_SCALE / (64.0 * 127.0 * K3)),
        })
        lanes = heads[-1]["l1_w"][:, -2 * model.acc :]
        np.clip(lanes, -127, 127, out=lanes)
    net = {"ft_w": ft, "ft_b": fb, "heads": heads}
    with open(path, "wb") as f:
        f.write(b"AINNUE01" if len(heads) == 1 else b"AINNUE02")
        f.write(struct.pack("<III", meta["num_sparse"], meta["acc"], meta["dense"]))
        if len(heads) > 1:
            f.write(struct.pack("<I", len(heads)))
        f.write(ft.tobytes(order="C"))
        f.write(fb.tobytes())
        for hd in heads:
            h1, n_in = hd["l1_w"].shape
            f.write(b"AEVNET01")
            f.write(struct.pack("<IIIIII", 3, n_in, h1, hd["l2_w"].shape[0], S1, S2))
            f.write(struct.pack("<Q", meta["schema"]))
            f.write(struct.pack("<f", float(hd["out_scale"])))
            for k in ("l1_w", "l1_b", "l2_w", "l2_b", "l3_w"):
                f.write(hd[k].tobytes(order="C"))
            f.write(struct.pack("<i", hd["l3_b"]))
    return net


def read_blob(path):
    """An AINNUE01/02 blob back into export()'s integer arrays."""
    b = open(path, "rb").read()
    assert b[:8] in (b"AINNUE01", b"AINNUE02")
    ns, acc, dense = struct.unpack_from("<III", b, 8)
    o = 20
    nb = 1
    if b[:8] == b"AINNUE02":
        nb = struct.unpack_from("<I", b, o)[0]
        o += 4
    arr = lambda dt, n: np.frombuffer(b, dtype=dt, count=n, offset=o)
    net = {"ft_w": arr("<i2", ns * acc).reshape(ns, acc)}
    o += 2 * ns * acc
    net["ft_b"] = arr("<i2", acc)
    o += 2 * acc
    net["heads"] = []
    for _ in range(nb):
        o += 8
        version, n_in, h1, h2, _, _ = struct.unpack_from("<IIIIII", b, o)
        o += 24 + 8
        assert version == 3, "a head in the older, coarser steps"
        hd = {"out_scale": np.float32(struct.unpack_from("<f", b, o)[0])}
        o += 4
        for k, dt, n in (("l1_w", "<i2", h1 * n_in), ("l1_b", "<i4", h1), ("l2_w", "<i2", h2 * h1),
                         ("l2_b", "<i4", h2), ("l3_w", "<i2", h2)):
            hd[k] = arr(dt, n)
            o += hd[k].nbytes
        hd["l1_w"] = hd["l1_w"].reshape(h1, n_in)
        hd["l2_w"] = hd["l2_w"].reshape(h2, h1)
        hd["l3_b"] = struct.unpack_from("<i", b, o)[0]
        o += 4
        net["heads"].append(hd)
    return net, acc


def int_forward(net, d, ids, acc):
    """The engine's integer forward pass, on the device: each record through its bucket's head."""
    x = d["x"][ids.to(d["x"].device)].to(ids.device).long()
    _, flat, bag, bk = gather(d, ids)
    ft = torch.from_numpy(net["ft_w"].astype(np.int64)).to(x.device)
    fb = torch.from_numpy(net["ft_b"].astype(np.int64)).to(x.device)
    a = nn.functional.embedding_bag(flat, ft.double(), bag, mode="sum").round().long() + fb
    a = (a // FINER).clamp(0, int(QA)).view(len(ids), 2 * acc)
    xin = torch.cat([x, a], 1).cpu().numpy()
    bk = bk.cpu().numpy() if len(net["heads"]) > 1 else np.zeros(len(ids), np.int64)
    out = np.zeros(len(ids), np.int32)
    for i, hd in enumerate(net["heads"]):
        sel = bk == i
        if not sel.any():
            continue
        t = lambda k: np.asarray(hd[k]).astype(np.int64)
        h1 = np.clip((xin[sel] @ t("l1_w").T + t("l1_b")) >> S1, 0, 127)
        h2 = np.clip((h1 @ t("l2_w").T + t("l2_b")) >> S2, 0, 127)
        raw = h2 @ t("l3_w") + hd["l3_b"]
        out[sel] = (raw.astype(np.float32) * hd["out_scale"]).astype(np.int32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="export prefixes, optionally prefix@weight")
    ap.add_argument("--out", required=True, help="checkpoint (.pt); the blob goes next to it as .bin")
    ap.add_argument("--h1", type=int, default=32)
    ap.add_argument("--acc", type=int, default=0, help="accumulator width (default: the export's; the engine's ACC must match)")
    ap.add_argument("--h2", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--qat-epochs", type=int, default=3, help="last epochs trained quantization-aware")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=float, default=532.0)
    ap.add_argument("--lambda-texel", type=float, default=0.7)
    ap.add_argument("--lambda-sprt", type=float, default=0.5, help="validation target (the referee)")
    ap.add_argument("--train-lambda-sprt", type=float, default=None,
                    help="training target for SPRT records (default: --lambda-sprt); 1.0 = eval only")
    ap.add_argument("--td", type=int, help="column of the sets' .td files that replaces the bare result in training")
    ap.add_argument("--td-share", type=float, default=1.0, help="with --td, its share of the result half (the rest stays the bare result)")
    ap.add_argument("--fast-from", type=int, help="sparse features from this one on learn --fast times as fast (new ones, on top of a trained net)")
    ap.add_argument("--fast", type=float, default=8.0)
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay")
    ap.add_argument("--no-mirror", action="store_true", help="train without showing a random half of each batch mirrored left-right")
    ap.add_argument("--row-decay", type=float, default=3.0, help="AdamW weight decay of the sparse rows (0 overfits, 20 is too much)")
    ap.add_argument("--val-mod", type=int, default=20, help="games with id %% val-mod == 0 validate")
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of games kept from each set")
    ap.add_argument("--x-on-cpu", action="store_true", help="keep the dense inputs in host memory (bigger sets)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", help="start from this checkpoint (.pt) instead of random weights")
    ap.add_argument("--train-blend", type=int, default=0,
                    help="NNUE share (%%) of the score the loss reads, as the engine blends it with the "
                         "records' pre-blend eval; 0 trains the NNUE alone")
    ap.add_argument("--blend-mix", type=float, default=1.0,
                    help="with --train-blend, share of the loss on the blend (the rest on the NNUE alone)")
    ap.add_argument("--buckets", type=int, default=1, choices=(1, 8),
                    help="output heads, picked by non-pawn pieces on the board (BUCKET_EDGES)")
    ap.add_argument("--no-dense", action="store_true",
                    help="standalone net: the head reads the two accumulators only (blob dense = 0)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-blob", help="only compare this blob's integer pass with the records' embedded output")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    meta, parts = load_sets(args.sets, dev, args.max_records, args.sample, args.seed, args.td)
    d, index = to_device(parts, dev, args.x_on_cpu)
    del parts
    d["course"] = args.td_share * d["course"] + (1.0 - args.td_share) * d["wdl"]
    d["bucket"] = bucket_of(d.pop("nonpawn"), args.buckets)
    if args.no_dense:
        # src/eval_net/nnue.rs::schema_hash seals the missing Stage-A inputs in.
        meta = dict(meta, dense=0, schema=meta["schema"] ^ STANDALONE_TAG)
        d["x"] = d["x"][:, :0].clone()
    if args.buckets > 1:
        share = torch.bincount(d["bucket"], minlength=args.buckets).float() / len(d["bucket"])
        print("bucket shares " + " ".join(f"{100 * v:.1f}%" for v in share.tolist()))
    if args.acc and args.acc != meta["acc"]:
        # The schema seals ACC in (src/eval_net/nnue.rs::schema_hash).
        meta = dict(meta, schema=meta["schema"] ^ (meta["acc"] << 8) ^ (args.acc << 8), acc=args.acc)
    lam = torch.tensor([args.lambda_texel, args.lambda_sprt, 1.0], device=dev)
    tl_sprt = args.lambda_sprt if args.train_lambda_sprt is None else args.train_lambda_sprt
    lam_train = torch.tensor([args.lambda_texel, tl_sprt, 1.0], device=dev)
    if args.check_blob:
        net, acc = read_blob(args.check_blob)
        ids = torch.arange(len(d["nn"]), device=dev)
        diff = int_forward(net, d, ids, acc) - d["nn"].cpu().numpy()
        print(f"{args.check_blob}: {int(np.sum(diff != 0))} of {len(ids)} records differ from the engine "
              f"(max |diff| {int(np.abs(diff).max())})")
        return

    is_val = (d["gid"] * 2654435761 % 2**32) % args.val_mod == 0
    train_ids, val_parts = [], []
    for first, n, w in index:
        ids = torch.arange(first, first + n, device=dev)
        v = is_val[first : first + n]
        val_parts.append(ids[v])
        t = ids[~v]
        train_ids += [t] * int(w)
        if w % 1:  # a fractional weight keeps that share of the set, fixed for the run
            train_ids.append(t[torch.rand(len(t), device=dev) < w % 1])
    train_ids, val_ids = torch.cat(train_ids), torch.cat(val_parts)
    print(f"train {len(train_ids):,} (with repeats), validation {len(val_ids):,}")

    model = Nnue(meta["num_sparse"], meta["acc"], meta["dense"], args.h1, args.h2, args.buckets).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init)["state_dict"])
    rest = [p for p in model.parameters() if p is not model.ft]
    opt = torch.optim.AdamW([{"params": rest}, {"params": [model.ft], "weight_decay": args.row_decay}],
                            lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(train_ids) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    names = ("engine", "nnue", "blend25", "blend50", "blend75", "engine*0.75", "engine*0.5", "exported50")
    best = None
    mirror = None if args.no_mirror else mirror_rows(len(model.ft)).to(dev)
    for ep in range(1, args.epochs + 1):
        model.set_qat(ep > args.epochs - args.qat_epochs)
        t0, tl, nb = time.time(), 0.0, 0
        perm = train_ids[torch.randperm(len(train_ids), device=dev)]
        for i in range(0, len(perm), args.batch):
            b = perm[i : i + args.batch]
            x, flat, bag, bk = gather(d, b, mirror)
            out = model(x, flat, bag, len(b), bk) * OUT_SCALE
            t = targets(d, b, lam_train, args.k, "course")
            loss = ((torch.sigmoid(out / args.k) - t) ** 2).mean()
            if args.train_blend:
                s = args.train_blend
                blend = (d["engine"][b] * (100 - s) + out * s) / 100
                blend_loss = ((torch.sigmoid(blend / args.k) - t) ** 2).mean()
                loss = args.blend_mix * blend_loss + (1 - args.blend_mix) * loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            was = None if args.fast_from is None else model.ft.data[args.fast_from :].clone()
            opt.step()
            if was is not None:
                model.ft.data[args.fast_from :] = was + args.fast * (model.ft.data[args.fast_from :] - was)
            sched.step()
            model.clamp_weights()
            tl += float(loss.detach())
            nb += 1
        v = evaluate(model, d, val_ids, lam, args.k)
        gains = " ".join(f"{n} {100 * (v[0] - v[j]) / v[0]:+.2f}%" for j, n in enumerate(names) if j)
        print(f"epoch {ep} train {tl / nb:.6f} val engine {v[0]:.6f} | {gains} | qat {model.qat} | {time.time() - t0:.0f}s", flush=True)
        if len(val_parts) > 1:
            # The last set alone: fresh games, labelled by the engine with the exported net.
            w = evaluate(model, d, val_parts[-1], lam, args.k)
            print("  last set " + " ".join(f"{n} {100 * (w[0] - w[j]) / w[0]:+.2f}%" for j, n in enumerate(names) if j), flush=True)
        score = v[1] if args.no_dense else v[3]
        if model.qat and (best is None or score < best):
            best = score
            torch.save({"state_dict": model.state_dict(), "meta": meta, "h1": args.h1, "h2": args.h2,
                        "args": vars(args)}, args.out)

    model.load_state_dict(torch.load(args.out)["state_dict"])
    model.set_qat(True)
    blob = os.path.splitext(args.out)[0] + ".bin"
    net = export(model, meta, blob)
    ids = val_ids[:200000]
    i_out = int_forward(net, d, ids, meta["acc"])
    model.eval()
    with torch.no_grad():
        x, flat, bag, bk = gather(d, ids)
        f_out = (model(x, flat, bag, len(ids), bk) * OUT_SCALE).cpu().numpy()
    diff = np.abs(i_out - f_out)
    print(f"wrote {blob}: int vs float mean |diff| {diff.mean():.2f} cp, max {diff.max():.1f}; "
          f"nnue mean {i_out.mean():+.1f}, std {i_out.std():.1f}")


if __name__ == "__main__":
    main()
