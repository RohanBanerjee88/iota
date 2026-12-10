"""Gate timing on training snapshots (traj2): does layer 0 learn WHEN to forget before the model learns to match
key digits?

traj1 (PROGRESS.md 2026-12-09) found that the lottery is decided in a ~2-3.5k-step window: learners acquire
last-digit selectivity (pass 12's S_last), stallers never do. Every trained model needs layer 0's forgetting
(pass 9), and in learned models its TIMING matters (pass 10: shuffling it in time costs recall). The candidate cause:
layer 0 learns to forget in step with the prompt's structure (e.g. reset at each new fact) first, and digit
matching becomes possible only then.

For every snapshot, on the same fixed prompts, this records per GLA layer the gate trace gamma_t = sigmoid(g_proj(x_t))
over the context (facts + filler, before the first question), split by token role:

    set     the "SET" that opens a fact line        key     the key digits
    eq      the "=" of a fact line                  value   the value digits
    filler  distractor lines

and reports, in log10 gamma:
    lg_<role>        mean over tokens and heads
    eta2_mean/max    per head, the share of the variance of log gamma explained by role (between-role / total),
                     averaged / maxed over heads: 0 = forgetting ignores the prompt's structure, 1 = set by it
    logstd           per head std of log gamma over these tokens, averaged over heads (0 = a constant gate)
    value_retention  mean log10 of how much of a value token's write survives to the end of the context
and, for layer 0 only, a causal check at the same prompts (pass 10's shuffle, one permutation):
    recall           teacher-forced per-query recall of the snapshot
    shuffle_delta    recall with layer 0's context gates permuted in time, minus recall
"""

from __future__ import annotations

import csv
import glob
import math
import os
from typing import Dict, List, Optional

import torch

from .attribution import SEED_BASE as P12_SEED_BASE, _cell
from .data.tokenizer import Tokenizer, get_tokenizer
from .eval import EVAL_OFFSET, _cell_examples
from .gates import _gla_layers, token_roles
from .clamp import _short
from .replay import _score_chunk, effective_log_gamma, modify

ROLES = ("set", "key", "eq", "value", "filler")
GATE_FIELDS = (["step", "layer", "recall", "shuffle_delta", "eta2_mean", "eta2_max", "logstd"]
               + [f"lg_{r}" for r in ROLES] + ["value_retention", "n", "seed"])
LN10 = math.log(10)


def context_roles(tokens: List[int], tok: Tokenizer, end: int) -> List[Optional[str]]:
    """ROLES label (or None) for each of the first `end` tokens (the context before the first question)."""
    out: List[Optional[str]] = []
    for t, r in zip(tokens[:end], token_roles(tokens[:end], tok)):
        s = tok.itos[t]
        if r == "set_key":
            out.append("set" if s == "SET" else "eq" if s == "=" else "key")
        elif r == "set_value":
            out.append("value")
        elif r == "distractor":
            out.append("filler")
        else:
            out.append(None)
    return out


@torch.no_grad()
def gate_timing(model, examples, tok: Tokenizer, device: str = "cpu", minibatch: int = 32,
                shuffle_seed: int = 0) -> Dict[str, Dict[str, float]]:
    """{layer short name: metrics} for one model on `examples` (see module docstring)."""
    model.eval()
    layers = dict(_gla_layers(model))
    if not layers:
        return {}
    l0 = next(iter(layers))
    gen = torch.Generator().manual_seed(shuffle_seed)
    acc = {ln: {r: None for r in ROLES} for ln in layers}    # role -> [count, sum (H,), sumsq (H,)] in float64
    ret = {ln: [] for ln in layers}
    base: List[tuple] = []
    shuf: List[tuple] = []
    for start in range(0, len(examples), minibatch):
        chunk = examples[start: start + minibatch]
        spans = [e.true_len for e in chunk]
        cap: Dict[str, torch.Tensor] = {}
        base += _score_chunk(model, chunk, tok.pad_id, device, layers, capture=cap)
        shuf += _score_chunk(model, chunk, tok.pad_id, device, layers,
                             mods={l0: modify(cap[l0], spans, "shuffle", gen)})
        idx = []
        for e, end in zip(chunk, spans):
            roles = context_roles(e.tokens, tok, end)
            idx.append({r: torch.tensor([t for t, rr in enumerate(roles) if rr == r], dtype=torch.long)
                        for r in ROLES})
        for ln in layers:
            lg = (effective_log_gamma(cap[ln]).double() / LN10).cpu()          # (B, T, H) log10 gamma
            cum = torch.cumsum(lg, dim=1)
            for i, end in enumerate(spans):
                for r in ROLES:
                    if idx[i][r].numel() == 0:
                        continue
                    x = lg[i, idx[i][r]]                                        # (n, H)
                    a = acc[ln][r]
                    if a is None:
                        acc[ln][r] = [x.shape[0], x.sum(0), (x * x).sum(0)]
                    else:
                        a[0] += x.shape[0]
                        a[1] += x.sum(0)
                        a[2] += (x * x).sum(0)
                vt = idx[i]["value"]
                vt = vt[vt < end - 1]
                if vt.numel():
                    ret[ln] += ((cum[i, end - 1] - cum[i, vt]).mean(-1)).tolist()

    def pq(xs):
        return sum(h for h, _ in xs) / max(1, sum(t for _, t in xs))

    out: Dict[str, Dict[str, float]] = {}
    for ln in layers:
        present = [r for r in ROLES if acc[ln][r] is not None]
        n_r = {r: acc[ln][r][0] for r in present}
        mean_r = {r: acc[ln][r][1] / n_r[r] for r in present}                  # (H,)
        N = sum(n_r.values())
        grand = sum(acc[ln][r][1] for r in present) / N
        total = sum(acc[ln][r][2] for r in present) - N * grand * grand        # (H,)
        between = sum(n_r[r] * (mean_r[r] - grand) ** 2 for r in present)
        tol = 1e-10 * sum(acc[ln][r][2] for r in present) + 1e-12                # float error of sumsq - N mean^2
        eta2 = torch.where(total > tol, between / total.clamp_min(1e-12), torch.zeros_like(total)).clamp(0, 1)
        row = {"eta2_mean": float(eta2.mean()), "eta2_max": float(eta2.max()),
               "logstd": float((torch.where(total > tol, total, torch.zeros_like(total)) / N).sqrt().mean()),
               **{f"lg_{r}": (float(mean_r[r].mean()) if r in mean_r else float("nan")) for r in ROLES},
               "value_retention": sum(ret[ln]) / len(ret[ln]) if ret[ln] else float("nan")}
        if ln == l0:
            row["recall"] = pq(base)
            row["shuffle_delta"] = pq(shuf) - pq(base)
        out[_short(ln)] = row
    return out


def gate_trajectory(results_dir: str, cfg: Dict, run_name: str, device: str, n: int = 200, facts: int = 32,
                    seed: int = 0, out_csv: Optional[str] = None) -> List[Dict]:
    """gate_timing on every `snapshots/{run_name}_{step}.safetensors`, one row per (step, layer). Same prompts as
    attribution.trajectory, so the rows line up with `<job>_trajectory.csv`."""
    from safetensors.torch import load_file

    from .models import build_model

    tok = get_tokenizer()
    examples = _cell_examples(tok, _cell(facts, 256), n, EVAL_OFFSET + P12_SEED_BASE + 900_000_000 + seed * 1_000_000)
    model = build_model(dict(cfg, vocab_size=tok.vocab_size)).to(device)
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "snapshots", f"{run_name}_*.safetensors"))):
        step = int(os.path.basename(path)[len(run_name) + 1: -len(".safetensors")])
        model.load_state_dict(load_file(path))
        model.backbone.tie_weights()
        res = gate_timing(model, examples, tok, device, shuffle_seed=seed * 7919 + 1)
        for layer, m in res.items():
            rows.append({"step": step, "layer": layer, "recall": m.get("recall", ""),
                         "shuffle_delta": m.get("shuffle_delta", ""),
                         **{k: m[k] for k in GATE_FIELDS if k in m and k not in ("recall", "shuffle_delta")},
                         "n": n, "seed": seed})
        l0 = res[next(iter(res))]
        print(f"  gates {run_name} step {step:5d} L0 eta2 {l0['eta2_mean']:.3f} (max {l0['eta2_max']:.3f}) "
              f"std {l0['logstd']:.3f} value {l0['lg_value']:+.2f} filler {l0['lg_filler']:+.2f} "
              f"recall {l0['recall']:.3f} shuffle {l0['shuffle_delta']:+.3f}", flush=True)
    if out_csv:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=GATE_FIELDS)
            w.writeheader()
            w.writerows(rows)
    return rows
