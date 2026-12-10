"""traj2 gate timing (iota/gatetraj.py): role labels, a constant gate reads as no timing, snapshot rows."""

import csv
import math
import os

import pytest
import torch

from iota.data.tokenizer import get_tokenizer
from iota.eval import EVAL_OFFSET, _cell_examples
from iota.gatetraj import GATE_FIELDS, context_roles, gate_timing, gate_trajectory
from iota.models import build_model

TOK = get_tokenizer()
CFG = {"arch": "gated_linear", "d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64, "chunk_size": 16,
       "short_conv": 4, "decay_bias_init": 0.0}


def _model(legacy: bool):
    torch.manual_seed(0)
    return build_model(dict(CFG, vocab_size=TOK.vocab_size, legacy_gate_init=legacy))


def _examples(n=6):
    cell = {"mode": "assoc_recall", "seq_len": 128, "n_bindings": 8, "n_queries": 8, "query_pos": "uniform"}
    return _cell_examples(TOK, cell, n, EVAL_OFFSET + 321)


def test_context_roles():
    ids = TOK.encode("SET 12 = 7 DISTRACTOR qx lk GET 12 =")
    assert context_roles(ids, TOK, 9) == ["set", "key", "key", "eq", "value", "filler", "filler", "filler", None]
    ex = _examples(1)[0]
    roles = context_roles(ex.tokens, TOK, ex.true_len)
    assert len(roles) == ex.true_len and roles.count("set") == 8 and roles.count("eq") == 8


def test_constant_gate_has_no_timing_and_shuffle_is_a_no_op():
    # zero gate weight: gamma = sigmoid(0) = 0.5 at every token of every layer
    res = gate_timing(_model(legacy=False), _examples(), TOK)
    assert set(res) == {"L0", "L1"}
    for m in res.values():
        assert m["eta2_mean"] == 0.0 and m["eta2_max"] == 0.0 and m["logstd"] == pytest.approx(0.0, abs=1e-6)
        for r in ("set", "key", "eq", "value", "filler"):
            assert m[f"lg_{r}"] == pytest.approx(math.log10(0.5), abs=1e-6)
        assert m["value_retention"] < 0
    assert res["L0"]["shuffle_delta"] == 0.0 and 0.0 <= res["L0"]["recall"] <= 1.0
    assert "recall" not in res["L1"]


def test_input_dependent_gate_has_timing():
    res = gate_timing(_model(legacy=True), _examples(), TOK)   # random gate weights: gamma varies with the token
    m = res["L0"]
    assert 0.0 < m["eta2_mean"] <= m["eta2_max"] <= 1.0 and m["logstd"] > 0


def test_gate_trajectory_reads_every_snapshot(tmp_path):
    from safetensors.torch import save_file

    os.makedirs(tmp_path / "snapshots")
    for step, legacy in ((100, False), (200, True)):
        state = {k: v.detach().clone() for k, v in _model(legacy).state_dict().items()}
        save_file(state, str(tmp_path / "snapshots" / f"job_{step:05d}.safetensors"))
    out = tmp_path / "job_gates.csv"
    rows = gate_trajectory(str(tmp_path), dict(CFG, legacy_gate_init=False), "job", "cpu", n=4, facts=8,
                           out_csv=str(out))
    assert [(r["step"], r["layer"]) for r in rows] == [(100, "L0"), (100, "L1"), (200, "L0"), (200, "L1")]
    got = list(csv.DictReader(open(out)))
    assert list(got[0]) == GATE_FIELDS and float(got[0]["eta2_mean"]) == 0.0 and float(got[2]["eta2_mean"]) > 0
    assert got[1]["recall"] == "" and got[0]["recall"] != ""
