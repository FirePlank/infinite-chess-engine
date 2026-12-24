#!/usr/bin/env python3
"""Averages the weights of NNUE checkpoints and writes the result with its blob:
    python average_nets.py OUT.pt A.pt=0.5 B.pt=0.5"""

import os
import sys

import torch

import train_nnue as T

out, parts = sys.argv[1], [a.rsplit("=", 1) for a in sys.argv[2:]]
cks = [(torch.load(p, map_location="cpu", weights_only=False), float(w)) for p, w in parts]
assert abs(sum(w for _, w in cks) - 1) < 1e-9
c = cks[0][0]
c["state_dict"] = {k: sum(w * x["state_dict"][k] for x, w in cks) for k in c["state_dict"]}
m = c["meta"]
model = T.Nnue(m["num_sparse"], m["acc"], m["dense"], c["h1"], c["h2"])
model.load_state_dict(c["state_dict"])
torch.save(c, out)
T.export(model, m, os.path.splitext(out)[0] + ".bin")
