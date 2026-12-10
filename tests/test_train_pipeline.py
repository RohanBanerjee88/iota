"""Phase 5 tests: the train/eval pipeline runs on CPU in seconds and learns.

This does NOT assert the near-100% milestone (too slow for unit tests) — it
checks that masked CE training reduces loss and that verifier-checked eval runs
end to end and returns a sane accuracy.
"""

import torch

from iota.data.dataset import DataSampler, TRAIN_OFFSET, collate
from iota.data.tokenizer import get_tokenizer
from iota.eval import exact_answer_accuracy
from iota.models import build_model
from iota.util import seed_everything


def _tiny_cfg():
    return {
        "arch": "transformer",
        "vocab_size": get_tokenizer().vocab_size,
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
    }


def _spec():
    return {"mode": "assoc_recall", "n_bindings": [2], "distractor_density": 0.0,
            "seq_len": 32, "query_type": "get"}


def test_masked_training_reduces_loss():
    seed_everything(0)
    tok = get_tokenizer()
    model = build_model(_tiny_cfg())
    sampler = DataSampler(_spec(), tok)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step(cursor):
        ex = sampler.batch_examples(list(range(cursor, cursor + 16)), TRAIN_OFFSET)
        inp, tgt, mask = collate(ex, tok.pad_id)
        logits = model(inp)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
        ).view_as(tgt)
        loss = (ce * mask).sum() / mask.sum().clamp_min(1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()

    first = step(0)
    last = first
    for c in range(1, 60):
        last = step(c * 16)
    assert last < first, f"loss did not drop: {first:.3f} -> {last:.3f}"


def test_exact_answer_accuracy_runs():
    seed_everything(0)
    model = build_model(_tiny_cfg())
    sampler = DataSampler(_spec(), get_tokenizer())
    acc, failures = exact_answer_accuracy(model, sampler, n=16, max_new=4)
    assert 0.0 <= acc <= 1.0
    assert isinstance(failures, list)


def test_sweep_writes_the_complete_history(tmp_path, monkeypatch):
    # {run}.json stops at the best checkpoint; {run}_history.json must hold every eval
    # up to the last step and say why training ended (r07's curve was cut at its best
    # step, 10.5k, although it trained to 14.5k).
    import json
    import os
    import iota.train as tr

    monkeypatch.setattr(tr, "RESULTS_DIR", str(tmp_path))
    cfg = {"arch": "gated_linear", "d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64,
           "chunk_size": 16, "short_conv": 4, "legacy_gate_init": False, "decay_bias_init": 0.0,
           "curriculum": [{"mode": "assoc_recall", "n_bindings": {"min": 2, "max": 4},
                           "seq_len": {"min": 32, "max": 48}, "n_queries": {"min": 1, "max": 2},
                           "distractor_density": 0.1, "query_pos": "uniform", "weight": 1.0}],
           "train": {"run_name": "tiny_sweep", "seed": 0, "device": "cpu"}}
    tr.train_sweep(cfg, smoke=True)                       # smoke: 60 steps, eval every 20
    h = json.load(open(tmp_path / "tiny_sweep_history.json"))
    assert [e["step"] for e in h["eval_acc"]] == [20, 40, 60]
    assert h["status"] == "max_steps" and h["last_step"] == 60
    assert h["best_step"] in (20, 40, 60)

    # stop_at (the seed sweep) keeps the schedule: a run stopped at 40 is the full run's first 40 steps.
    cfg["train"] = dict(cfg["train"], run_name="tiny_stopped", stop_at=40)
    tr.train_sweep(cfg, smoke=True)
    s = json.load(open(tmp_path / "tiny_stopped_history.json"))
    assert s["status"] == "stopped" and s["last_step"] == 40
    assert s["eval_acc"] == h["eval_acc"][:2]

    # snapshot_every (seed-sweep trajectories) saves weights at evals without changing training.
    cfg["train"] = dict(cfg["train"], run_name="tiny_snap", stop_at=60, snapshot_every=20)
    tr.train_sweep(cfg, smoke=True)
    snap = json.load(open(tmp_path / "tiny_snap_history.json"))
    assert snap["eval_acc"] == h["eval_acc"]
    assert sorted(os.listdir(tmp_path / "snapshots")) == [f"tiny_snap_{s:05d}.safetensors" for s in (20, 40, 60)]

    # A snapshot window between evals (traj2: every 100 steps over 500-4000) still leaves training unchanged.
    cfg["train"] = dict(cfg["train"], run_name="tiny_win", stop_at=60, snapshot_every=5, snapshot_from=25,
                        snapshot_to=45)
    tr.train_sweep(cfg, smoke=True)
    win = json.load(open(tmp_path / "tiny_win_history.json"))
    assert win["eval_acc"] == h["eval_acc"]
    assert sorted(f for f in os.listdir(tmp_path / "snapshots") if f.startswith("tiny_win")) == [
        f"tiny_win_{s:05d}.safetensors" for s in (25, 30, 35, 40, 45)]
