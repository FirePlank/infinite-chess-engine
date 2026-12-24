#!/usr/bin/env python3
"""Writes `<prefix>.td`: for every record of an `export_eval_features --nnue-out` SPRT set, how its
game went on after it, as a win probability for the side to move (float32, one column per decay).

    target(ply) = (1 - L) * score(ply + 1) + L * target(ply + 1),   target(last ply) = the result

so a decay L of 0.98 looks about 50 plies ahead. A game drawn only by the move cap ends on its last
two scores instead. Game ids are rebuilt the way the exporter numbers them, and every record's stored
score and result must match the game found for it.

    python game_course.py PREFIX ARCHIVE_DIR [--filter SUBSTRING]
"""

import argparse
import json
import os
import re

import numpy as np

from train_nnue import rec_dtype

K, DECAYS = 532.0, (0.98, 0.95)
TAG = re.compile(r'\s*\[(\w+) "([^"]*)"\]\s*')
SCORE = re.compile(r"%(eval|mate) ([-+0-9.]+)")
RESULT = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def games(path):
    """One archive's games; read in blocks, since an archive can be 600 MB."""
    dec, buf, pos = json.JSONDecoder(), "", 0
    with open(path, encoding="utf8") as f:
        buf = f.read(1 << 24)
        pos = buf.index("[") + 1
        while True:
            while pos < len(buf) and buf[pos] in " \r\n\t,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                g, pos = dec.raw_decode(buf, pos)
                yield g
            except json.JSONDecodeError:
                more = f.read(1 << 24)
                if not more:
                    raise
                buf, pos = buf[pos:] + more, 0


def course(g):
    """(variant key, result, White's cp per ply, targets [ply, decay]) or None if the exporter skips it."""
    tags, at = {}, 0
    while m := TAG.match(g, at):
        tags[m.group(1)], at = m.group(2), m.end()
    end = tags.get("Termination", "").lower()
    if tags.get("Result") not in RESULT or "Variant" not in tags or any(w in end for w in ("time", "illegal", "failure")):
        return None
    i = g.find(">", at)
    if i < 0:
        return None
    wdl = RESULT[tags["Result"]]
    moves = [m for m in g[g.rfind(" ", 0, i) + 1 :].split("|") if m.strip()]
    cp = np.full(len(moves), np.nan)
    p = np.full(len(moves), np.nan)
    for ply, m in enumerate(moves):
        s = SCORE.search(m)
        if s and s.group(1) == "eval":  # archives store Black-ahead scores
            v = float(s.group(2)) * 100.0
            cp[ply] = -float(np.sign(v) * np.floor(abs(v) + 0.5))
            p[ply] = 1.0 / (1.0 + np.exp(-cp[ply] / K))
        elif s:
            p[ply] = 1.0 if s.group(2).startswith("-") else 0.0
    seen = p[~np.isnan(p)]
    capped = "maximum moves" in end and wdl == 0.5 and len(seen) > 1
    out = np.empty((len(moves), len(DECAYS)), np.float32)
    for c, L in enumerate(DECAYS):
        r = float(seen[-2:].mean()) if capped else wdl
        for ply in range(len(moves) - 1, -1, -1):
            out[ply, c] = r
            if p[ply] == p[ply]:
                r = (1.0 - L) * p[ply] + L * r
    return re.sub(r"[^a-z0-9]", "", tags["Variant"].lower()), wdl, cp.astype(np.float32), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("dir")
    ap.add_argument("--filter", default="")
    a = ap.parse_args()
    dense = json.load(open(a.prefix + ".meta"))["dense"]
    rec = np.memmap(a.prefix + ".rec", dtype=rec_dtype(dense), mode="r")
    gid, ply = np.empty(len(rec), np.int64), np.empty(len(rec), np.int64)
    teacher, wdl = np.empty(len(rec), np.int64), np.empty(len(rec), np.int64)
    for i in range(0, len(rec), 200_000):
        c = rec[i : i + 200_000]
        for name, to in (("gid", gid), ("ply", ply), ("teacher", teacher), ("wdl", wdl)):
            to[i : i + len(c)] = c[name]
    order = np.argsort(gid, kind="stable")
    sorted_gid = gid[order]
    td = np.full((len(rec), len(DECAYS)), np.nan, np.float32)
    next_id, bad = 1, 0
    files = sorted(f for f in os.listdir(a.dir) if "games" in f and f.endswith(".json") and a.filter in os.path.join(a.dir, f))
    for f in files:
        groups = {}
        for g in games(os.path.join(a.dir, f)):
            r = course(g)
            if r and r[0] != "abundance":
                groups.setdefault(r[0], []).append(r[1:])
        for _, group in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            for w, cp, out in group:
                lo, hi = np.searchsorted(sorted_gid, [next_id, next_id + 1])
                next_id += 1
                if lo == hi:
                    continue
                i = order[lo:hi]
                n = ply[i]
                if n.max() >= len(cp):
                    bad += len(i)
                    continue
                white = n % 2 == 0
                sign = np.where(white, 1, -1)
                ok = (cp[n] * sign == teacher[i]) & (np.where(white, w, 1 - w) * 2 == wdl[i])
                bad += int((~ok).sum())
                td[i] = np.where(white[:, None], out[n], 1.0 - out[n])
        print(f"{f}: {next_id - 1} games so far", flush=True)
    missing = int(np.isnan(td).any(1).sum())
    print(f"{a.prefix}: {len(rec)} records, {bad} do not match their game, {missing} without one")
    assert bad == 0 and missing == 0
    td.astype("<f4").tofile(a.prefix + ".td")


if __name__ == "__main__":
    main()
