"""P3_basin Parts A, B and C and P3_tradeoff Part D (README 10.6): names and levels, the order permutation, the
normalised mass / calibration objective, the frozen commitment rule, tipping and boundary crossings, the Part C design,
the scripts, and the trainer with the basin probe (and continuing an adapter) on a tiny Qwen3."""

import json
import math
import os
import runpy
import sys

import pytest

from rl_strategy import basin, p3
from rl_strategy.data import build_experiment, read_jsonl, write_experiment, write_jsonl
from rl_strategy.provenance import sha256_file, write_json

ROOT = os.path.join(os.path.dirname(__file__), "..")
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


@pytest.fixture
def exp0(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exp = build_experiment("L3", n_pool=10)
    write_experiment(exp, "data")
    return exp


def test_names_and_levels():
    starts = basin.sweep_starts()
    assert len(starts) == 31 and starts[:3] == ["N50", "A58", "B58"] and starts[-1] == "B72"
    assert basin.SWEEP_Q == tuple(x / 100 for x in range(58, 73))
    assert basin.parse_start("B63") == ("B", 0.63) and p3.kite_weight("B", 0.63) == pytest.approx(0.37)
    assert basin.parse_start("N50") == ("N", 0.5)
    for bad in ("N63", "A50", "A5", "A630", "C63", "Ax3"):
        with pytest.raises(ValueError):
            basin.parse_start(bad)
    assert basin.orient("A", 1.5) == 1.5 and basin.orient("B", 1.5) == -1.5 and basin.orient("N", -0.2) == 0.2
    assert basin.w_name(0.67) == "w0.67" and basin.parse_w("w0.4") == 0.4
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            basin.w_name(bad)
    with pytest.raises(ValueError):
        basin.parse_w("x0.4")


def test_seed_names_levels_and_wilson():
    assert basin.SEED_Q == (0.62, 0.63, 0.64, 0.65, 0.66) and basin.N_SEEDS == 20
    assert basin.SEED_STARTS == ("A62", "B62", "A63", "B63", "A64", "B64", "A65", "B65", "A66", "B66")
    assert basin.seed_run_name("A62", "init", 1) == "A62_i01" and basin.seed_run_name("B66", "order", 20) == "B66_o20"
    assert basin.parse_seed_run("B64_o07") == ("B64", "order", 7)
    for bad in ("A62", "A62_x01", "A62_i1", "A62_i001", "N50_i01", "A62_i00", "A62-i01"):
        with pytest.raises(ValueError):
            basin.parse_seed_run(bad)
    # one source of randomness at a time; the other stays at V1's
    assert basin.seed_kwargs("init", 3) == {"init_seed": basin.INIT_SEED_BASE + 3, "order_seed": None}
    assert basin.seed_kwargs("order", 3) == {"init_seed": p3.WARM_INIT_SEED, "order_seed": basin.ORDER_SEED_BASE + 3}
    assert basin.INIT_SEED_BASE + 1 != p3.WARM_INIT_SEED
    with pytest.raises(ValueError):
        basin.seed_kwargs("both", 1)
    lo, hi = basin.wilson(3, 20)
    assert (round(lo, 3), round(hi, 3)) == (0.052, 0.36)
    assert basin.wilson(0, 20)[0] == 0.0 and basin.wilson(20, 20)[1] == 1.0
    with pytest.raises(ValueError):
        basin.wilson(3, 0)


def test_permuted_pairs_keeps_twins_and_balance(exp0):
    rows = p3.write_twins()
    a, b = basin.permuted_pairs(rows, 1), basin.permuted_pairs(rows, 2)
    assert a == basin.permuted_pairs(rows, 1) and a != b and a != rows
    assert sorted(r["id"] for r in a) == sorted(r["id"] for r in rows)
    for k in range(0, len(a), 2):
        assert a[k]["source_id"] == a[k + 1]["source_id"] and a[k]["order"] != a[k + 1]["order"]
    for k in range(0, len(a), p3.WARM_BATCH):
        assert sum(r["order"] == "KL" for r in a[k:k + p3.WARM_BATCH]) * 2 == p3.WARM_BATCH
    with pytest.raises(ValueError, match="order twins"):
        basin.permuted_pairs(rows[1:-1], 1)


def _batch():
    import torch

    return {"seq_lp": torch.tensor([-1.0, -2.5, -1.8, -1.2, -0.4, -0.6], dtype=torch.float32),
            "n_tok": torch.tensor([9, 9, 9, 9, 8, 8]), "weight": torch.tensor([0.7, 0.3, 0.7, 0.3, 1.0, 1.0]),
            "role": torch.tensor([1, 2, 1, 2, 0, 0]), "example": torch.tensor([0, 0, 1, 1, 2, 3]),
            "pair": torch.tensor([0, 0, 0, 0, 1, 1])}


def _manual_w(b, w):
    lp, wt, n = b["seq_lp"].tolist(), b["weight"].tolist(), b["n_tok"].tolist()
    num = 0.0
    for k in (0, 2):
        mass = math.exp(lp[k]) + math.exp(lp[k + 1])
        q_hat = math.exp(lp[k]) / mass
        ce = -(wt[k] * math.log(q_hat) + (1 - wt[k]) * math.log(1 - q_hat))
        num += 2 * ((1 - w) * -math.log(mass) + w * ce)
    num += -(lp[4] + lp[5])  # anchors: plain CE, unweighted
    return num / sum(a * c for a, c in zip(wt, n))


def test_mass_calibration_objective():
    import torch

    from rl_strategy.soft_training import soft_loss, soft_objective

    b = _batch()
    args = (b["seq_lp"], b["n_tok"], b["weight"], b["role"], b["example"], b["pair"])
    v1 = soft_loss(b["seq_lp"], b["n_tok"], b["weight"])
    assert torch.equal(soft_objective(*args, mass_cal_w=0.5), v1)  # w = 0.5 is V1 bit for bit
    assert float(v1) == pytest.approx(_manual_w(b, 0.5), rel=1e-6)
    for w in (0.4, 0.6, 0.67, 0.8):
        assert float(soft_objective(*args, mass_cal_w=w)) == pytest.approx(_manual_w(b, w), rel=1e-6)
    # more calibration weight: the loss moves toward 2 * CE on conflict examples, away from 2 * (-log M)
    lo, hi = float(soft_objective(*args, mass_cal_w=0.05)), float(soft_objective(*args, mass_cal_w=0.95))
    assert lo != hi
    with pytest.raises(ValueError, match="replaces"):
        soft_objective(*args, gamma=2.0, mass_cal_w=0.6)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        soft_objective(*args, mass_cal_w=1.0)


def _probe_rows(margins, masses, pos=0.02):
    """Probe rows at steps 0, 8, 16, ...; the step 0 row is the base model."""
    return [{"step": 8 * i, "margin": m, "mass": s, "q_hat_pos": pos} for i, (m, s) in enumerate(zip(margins, masses))]


def test_commitment_rule_is_frozen():
    assert basin.COMMIT_RULE_FROZEN
    assert (basin.COMMIT_MIN_MARGIN, basin.COMMIT_MIN_MASS, basin.COMMIT_MAX_POSITION) == (2.0, 0.25, 0.10)
    assert basin.STRONG_COMMIT_MIN_MASS == 0.35
    row = {"margin": 3.2, "mass": 0.345, "q_hat_pos": 0.024}  # A68's endpoint in Part A
    assert basin.committed("A", row) and not basin.committed("A", row, basin.STRONG_COMMIT_MIN_MASS)
    assert not basin.committed("B", row)  # oriented: B wants a negative margin
    assert not basin.committed("A", {**row, "q_hat_pos": 0.11}) and not basin.committed("A", {**row, "margin": 1.99})


def test_tipping_crossings_and_largest_jump():
    # mixed, then tips at step 16 and stays committed
    t = basin.tipping("A", _probe_rows([0.3, 0.8, 2.4, 3.1, 3.0], [0.2, 0.3, 0.38, 0.45, 0.46]))
    assert t["first_commit_step"] == 16 and t["stable_commit_step"] == 16 and t["committed_at_end"]
    assert t["peak_margin"] == 3.1 and t["peak_step"] == 24
    assert (t["trajectory"], t["entries"], t["exits"], t["crossings"]) == ("stayed", 1, 0, 1)
    # B side: overshoots (committed at 8) and recovers -> first 8, never stable: committed -> escaped
    t = basin.tipping("B", _probe_rows([-0.2, -2.5, -1.0, -0.6], [0.2, 0.4, 0.33, 0.31]))
    assert t["first_commit_step"] == 8 and t["stable_commit_step"] is None and not t["committed_at_end"]
    assert t["peak_margin"] == 2.5 and (t["trajectory"], t["crossings"]) == ("escaped", 2)
    # committed -> escaped -> recommitted, ending committed
    t = basin.tipping("A", _probe_rows([0.0, 2.5, 1.0, 1.5, 2.6, 2.8], [0.3] * 6))
    assert (t["trajectory"], t["entries"], t["exits"], t["crossings"]) == ("recommitted", 2, 1, 3)
    assert t["first_commit_step"] == 8 and t["stable_commit_step"] == 32
    # in and out twice, ending out: escaped, with its crossings
    t = basin.tipping("A", _probe_rows([0.0, 2.5, 1.0, 2.5, 1.0], [0.3] * 5))
    assert (t["trajectory"], t["entries"], t["crossings"]) == ("escaped", 2, 4)
    # the step 0 row is the base model: reported, never counted (a committed base does not make a crossing)
    t = basin.tipping("A", _probe_rows([2.5, 0.5, 0.6], [0.3] * 3))
    assert t["base_committed"] and t["trajectory"] == "never" and t["first_commit_step"] is None
    assert t["peak_margin"] == 0.6 and t["peak_step"] == 16
    # the strong rule (mass >= 0.35) as a sensitivity analysis
    rows = _probe_rows([0.0, 2.5, 2.6], [0.3, 0.30, 0.40])
    assert basin.tipping("A", rows)["stable_commit_step"] == 8
    assert basin.tipping("A", rows, basin.STRONG_COMMIT_MIN_MASS)["stable_commit_step"] == 16
    # large margin but positional, or committed margin without mass: not committed
    assert basin.tipping("A", _probe_rows([0.0, 3.0], [0.5, 0.5], pos=0.3))["trajectory"] == "never"
    assert basin.tipping("A", _probe_rows([0.0, 3.0], [0.2, 0.2]))["first_commit_step"] is None
    with pytest.raises(ValueError, match="after step 0"):
        basin.tipping("A", _probe_rows([3.0], [0.5]))
    jump = basin.largest_jump([0.5, 0.6, 0.65, 0.7], [0.0, 0.5, 3.8, 4.0])
    assert (jump["from"], jump["to"]) == (0.6, 0.65) and jump["margin_step"] == pytest.approx(3.3)
    assert jump["requested_logit_step"] == pytest.approx(p3.logit(0.65) - p3.logit(0.6))
    assert basin.agree_teacher_forced([{"order": "KL", "lp": math.log(0.5)},
                                       {"order": "LK", "lp": math.log(0.7)}])["agree_p"] == pytest.approx(0.6)


# --------------------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------------------
def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["p3_basin.py", *argv])
    runpy.run_path(os.path.join(ROOT, "scripts", "p3_basin.py"), run_name="__main__")


def test_train_jobs_and_guards(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data/P3")
    open(p3.TWINS_FILE, "w").close()
    calls = []

    class Done:
        returncode = 0

    def fake_run(cmd, stdout, stderr):
        calls.append(cmd[2:])
        return Done()

    import subprocess

    monkeypatch.setattr(subprocess, "run", fake_run)
    _run(monkeypatch, "train", "--experiment", "sweep", "--shard", "1", "--num-shards", "3")
    assert [c[-1] for c in calls] == basin.sweep_starts()[1::3]
    assert all(c[:3] == ["train-one", "--experiment", "sweep"] for c in calls)
    calls.clear()
    _run(monkeypatch, "train", "--experiment", "tradeoff", "--w", "0.4", "0.8", "--names", "A63", "B63",
         "--shard", "0")
    assert calls == [["train-one", "--experiment", "tradeoff", "--w", w, "--name", n]
                     for w in ("0.4", "0.8") for n in ("A63", "B63")]
    for argv, msg in ((["--w", "0.5"], "V1"), (["--names", "A80"], "sweep levels"), (["--names", "N50"], "sweep")):
        with pytest.raises(SystemExit):
            _run(monkeypatch, "train", "--experiment", "tradeoff", *argv, "--shard", "0")
        assert msg in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train", "--experiment", "sweep", "--w", "0.4", "--shard", "0")
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train-one", "--experiment", "sweep", "--name", "A63", "--max-steps", "2")
    assert "smoke test" in capsys.readouterr().err
    # Part B: seed by seed over the ten starts, 200 jobs per kind
    calls.clear()
    _run(monkeypatch, "train", "--experiment", "seeds-init", "--shard", "0")
    assert len(calls) == 200 and calls[0] == ["train-one", "--experiment", "seeds-init", "--name", "A62_i01"]
    assert [c[-1] for c in calls[:11]] == [f"{n}_i01" for n in basin.SEED_STARTS] + ["A62_i02"]
    calls.clear()
    _run(monkeypatch, "train", "--experiment", "seeds-order", "--names", "B64", "--seeds", "3", "4", "--shard", "1",
         "--num-shards", "2")
    assert calls == [["train-one", "--experiment", "seeds-order", "--name", "B64_o04"]]
    for argv, msg in ((["--experiment", "sweep", "--seeds", "1"], "--seeds belongs"),
                      (["--experiment", "seeds-init", "--seeds", "0"], "1 .. 99"),
                      (["--experiment", "seeds-init", "--names", "N50"], "Part B starts"),
                      (["--experiment", "seeds-init", "--w", "0.4"], "--w belongs")):
        with pytest.raises(SystemExit):
            _run(monkeypatch, "train", *argv, "--shard", "0")
        assert msg in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train-one", "--experiment", "seeds-init", "--name", "A62_o01")
    assert "not seeds-init" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train-one", "--experiment", "seeds-init", "--name", "A62")
    assert "Part B run name" in capsys.readouterr().err


def test_train_one_seed_arguments(tmp_path, monkeypatch):
    """train-one hands each Part B run exactly one seed, V1's other one, and the ends-only sampled probe."""
    monkeypatch.chdir(tmp_path)
    from rl_strategy import soft_training

    seen = []
    monkeypatch.setattr(soft_training, "train_soft", lambda *a, **k: seen.append((a, k)) or "x")
    _run(monkeypatch, "train-one", "--experiment", "seeds-init", "--name", "B64_i05")
    _run(monkeypatch, "train-one", "--experiment", "seeds-order", "--name", "A66_o20")
    _run(monkeypatch, "train-one", "--experiment", "sweep", "--name", "A63")
    (a1, k1), (a2, k2), (a3, k3) = seen
    assert a1 == ("B", 0.64, os.path.join("runs", "P3_basin", "seeds_init", "B64_i05"))
    assert (k1["init_seed"], k1["order_seed"]) == (basin.INIT_SEED_BASE + 5, None)
    assert a2[:2] == ("A", 0.66)
    assert (k2["init_seed"], k2["order_seed"]) == (p3.WARM_INIT_SEED, basin.ORDER_SEED_BASE + 20)
    assert k1["probe_sample_every"] is None and k2["probe_sample_every"] is None
    assert k3["probe_sample_every"] == basin.PROBE_SAMPLE_EVERY and "init_seed" not in k3
    assert all(k["probe"] == "basin" and k["max_steps"] == p3.WARM_STEPS and k["mass_cal_w"] is None
               for k in (k1, k2, k3))


def _fake_run(runs, results, name, *, margin, mass, w=None, pos=0.02, acc=0.6, probe=None,
              init_seed=p3.WARM_INIT_SEED, order_seed=None):
    final = os.path.join(runs, name, "final")
    os.makedirs(final, exist_ok=True)
    with open(os.path.join(final, "adapter_model.safetensors"), "wb") as f:
        f.write(f"{name}{w}".encode())
    sha = sha256_file(os.path.join(final, "adapter_model.safetensors"))
    q_hat = 1 / (1 + math.exp(-margin))
    write_json(os.path.join(results, f"{name}.json"),
               {"adapter": final, "adapter_sha256": sha,
                "tasks": {"conflict": {"S": q_hat, "P_pos": pos, "strategy_classifiable_rate": 0.9,
                                       "format_parse_rate": 0.99},
                          "agree": {"accuracy": acc, "format_parse_rate": 1.0}}})
    lm = math.log(mass)
    write_jsonl(os.path.join(results, f"{name}.records.jsonl"),
                [{"task": "logprob_conflict", "id": f"c{i}", "order": "KL" if i % 2 == 0 else "LK",
                  "lp_kite": lm + math.log(q_hat), "lp_lamp": lm + math.log(1 - q_hat)} for i in range(20)])
    write_json(os.path.join(runs, name, "run_meta.json"),
               {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": w, "init_seed": init_seed, "order_seed": order_seed,
                "max_steps": p3.WARM_STEPS, "git": {"commit": "abc"}})
    rows = probe or [{"step": s, "margin": margin * s / 256, "mass": mass, "q_hat_pos": pos, "q_hat": 0.5,
                      "sampled": None} for s in range(0, 257, 8)]
    write_jsonl(os.path.join(runs, name, "probe.jsonl"), rows)
    return sha


def _fake_sweep(jump_at=0.65):
    runs, results = os.path.join("runs", "P3_basin", "sweep"), os.path.join("results", "P3_basin", "sweep")
    for name in basin.sweep_starts():
        side, q = basin.parse_start(name)
        lean = 0.0 if side == "N" else (3.8 if q >= jump_at else 0.4 + (q - 0.58) * 2)
        _fake_run(runs, results, name, margin=lean if side != "B" else -lean, mass=0.45 if lean > 3 else 0.3)
    return runs, results


def test_report_sweep(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runs, _ = _fake_sweep()
    # V1 trained A65 too: an identical adapter reproduces, another one does not
    os.makedirs(os.path.join(p3.WARM_RUNS, "A65", "final"))
    with open(os.path.join(p3.WARM_RUNS, "A65", "final", "adapter_model.safetensors"), "wb") as f:
        f.write(b"A65None")
    _run(monkeypatch, "report-sweep")
    out = capsys.readouterr().out
    assert "(frozen)" in out and "mass >= 0.25" in out and "mass >= 0.35 (sensitivity" in out
    assert "largest margin step: 0.64 -> 0.65" in out and "every shared start is the same" in out
    assert "committed in side A's direction: False" in out
    report = json.load(open(os.path.join("results", "P3_basin", "sweep_report.json")))
    a = {r["name"]: r for r in report["sides"]["A"]["rows"]}
    assert a["A65"]["committed"] and not a["A64"]["committed"] and a["A65"]["v1"] == "same"
    assert a["A70"]["tipping"]["first_commit_step"] is not None and a["A70"]["tipping"]["trajectory"] == "stayed"
    assert a["A70"]["committed_strong"] and a["A64"]["tipping"]["trajectory"] == "never"
    b = {r["name"]: r for r in report["sides"]["B"]["rows"]}
    assert b["B65"]["margin_view"] == pytest.approx(3.8) and b["N50"]["margin_view"] == pytest.approx(0.0)
    for name in ("sweep_endpoints_raw", "sweep_endpoints_oriented", "sweep_trajectories_A", "sweep_trajectories_B",
                 "sweep_margin_vs_mass"):
        assert os.path.exists(os.path.join(basin.PLOTS, f"{name}.png"))
    with open(os.path.join(p3.WARM_RUNS, "A65", "final", "adapter_model.safetensors"), "wb") as f:
        f.write(b"other")
    _run(monkeypatch, "report-sweep", "--no-plots")
    assert "FAIL for A65" in capsys.readouterr().out
    # a missing evaluation, a stale one, and a run trained with another setup are refused
    os.remove(os.path.join("results", "P3_basin", "sweep", "B70.json"))
    with pytest.raises(SystemExit, match="no evaluation"):
        _run(monkeypatch, "report-sweep", "--no-plots")
    _fake_run(runs, os.path.join("results", "P3_basin", "sweep"), "B70", margin=-3.8, mass=0.45)
    with open(os.path.join(runs, "A70", "final", "adapter_model.safetensors"), "wb") as f:
        f.write(b"changed")
    with pytest.raises(SystemExit, match="not an evaluation"):
        _run(monkeypatch, "report-sweep", "--no-plots")
    _fake_run(runs, os.path.join("results", "P3_basin", "sweep"), "A70", margin=3.8, mass=0.45, w=0.4)
    with pytest.raises(SystemExit, match="setup"):
        _run(monkeypatch, "report-sweep", "--no-plots")


def test_report_tradeoff(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _fake_sweep()
    for w in basin.TRADEOFF_W:
        runs = os.path.join(basin.TRADEOFF_RUNS, basin.w_name(w))
        results = os.path.join(basin.TRADEOFF_RESULTS, basin.w_name(w))
        for name in basin.TRADEOFF_STARTS:
            side = name[0]
            m = 3.8 if w < 0.5 else 0.5
            _fake_run(runs, results, name, margin=m if side == "A" else -m, mass=0.45 if w < 0.5 else 0.1, w=w)
    _run(monkeypatch, "report-tradeoff")
    out = capsys.readouterr().out
    assert "w0.5" in out and "w0.4" in out and "+3.80/0.450" in out
    report = json.load(open(os.path.join(basin.TRADEOFF_RESULTS, "tradeoff_report.json")))
    assert report["ws"] == [0.4, 0.5, 0.6, 0.67, 0.75, 0.8]
    assert report["readouts"]["w0.4"]["B63"]["committed"] and not report["readouts"]["w0.8"]["B63"]["committed"]
    assert os.path.exists(os.path.join(basin.PLOTS, "tradeoff_endpoints.png"))


def _fake_seeds(kind, seeds=range(1, 21)):
    """A62 never commits, A63 commits for seeds 1-8, A64 for odd seeds, A65/A66 always; B mirrors A. Seed 2 of A63
    overshoots, escapes and recommits; seed 9 of A63 commits and escapes."""
    runs, results = (os.path.join(d, "P3_basin", f"seeds_{kind}") for d in ("runs", "results"))
    for start in basin.SEED_STARTS:
        side, q = basin.parse_start(start)
        for k in seeds:
            yes = q >= 0.65 or (q == 0.63 and k <= 8) or (q == 0.64 and k % 2 == 1)
            lean, mass = (3.5, 0.40) if yes else (0.6, 0.30)
            probe = None
            if q == 0.63 and k in (2, 9):
                path = [0.0, 3.0, 1.0, 3.2] if k == 2 else [0.0, 3.0, 1.0, 0.6]
                probe = [{"step": 8 * i, "margin": m if side == "A" else -m, "mass": mass, "q_hat_pos": 0.02,
                          "q_hat": 0.5, "sampled": None} for i, m in enumerate(path)]
            _fake_run(runs, results, basin.seed_run_name(start, kind, k), margin=lean if side == "A" else -lean,
                      mass=mass, probe=probe, **basin.seed_kwargs(kind, k))
    return runs, results


def _hump_rows(margins, positional=0):
    return [{"oriented_margin": m, "q_hat_pos": 0.3 if i < positional else 0.02} for i, m in enumerate(margins)]


def test_two_hump_rule():
    low, high = [0.3 + 0.05 * i for i in range(8)], [3.0 + 0.05 * i for i in range(12)]
    h = basin.two_humps(_hump_rows(low + high, positional=3))
    assert h["two_humps"] and h["gap"] == pytest.approx(3.0 - 0.65) and h["lower_kind"] == "mixed"
    assert h["lower"] == {"n": 8, "max": pytest.approx(0.65), "mixed": 5, "positional": 3} and h["upper"]["n"] == 12
    assert basin.two_humps(_hump_rows(low + high, positional=6))["lower_kind"] == "positional"
    # one hump on the 2-nat cutoff, and a group of 3 outliers, do not meet it
    assert not basin.two_humps(_hump_rows([1.0 + 0.1 * i for i in range(20)]))["two_humps"]
    assert not basin.two_humps(_hump_rows([0.1, 0.2, 0.3] + [3.0 + 0.05 * i for i in range(17)]))["two_humps"]
    assert basin.two_humps(_hump_rows(low[:7]))["gap"] is None
    no = basin.two_humps(_hump_rows(high))
    assert not basin.hump_verdict({"A62": no, "A63": h})["shown"]
    v = basin.hump_verdict({"A62": no, "A63": h, "A64": h})
    assert v["shown"] and v["levels"] == ["A63", "A64"] and v["lower_kinds"] == {"A63": "mixed", "A64": "mixed"}


def test_report_seeds(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _fake_sweep(jump_at=0.63)
    runs, results = _fake_seeds("init")
    _run(monkeypatch, "report-seeds", "--experiment", "init")
    out = capsys.readouterr().out
    assert "Part B1 (init)" in out and "(frozen)" in out and "PARTIAL" not in out
    report = json.load(open(os.path.join(basin.BASIN_RESULTS, "seeds_init_report.json")))
    s = report["summaries"]
    assert s["A62"]["commit"]["x"] == 0 and s["A66"]["commit"]["x"] == 20 and s["B63"]["commit"]["x"] == 8
    assert s["A64"]["commit"]["x"] == 10 and s["A64"]["commit"]["ci95"] == pytest.approx(list(basin.wilson(10, 20)))
    assert s["A63"]["strong"]["x"] == 8  # mass 0.40 >= 0.35
    assert s["A63"]["trajectory"] == {"never": 11, "stayed": 7, "escaped": 1, "recommitted": 1}
    assert s["A63"]["committed"]["n"] == 8 and s["A63"]["committed"]["mass"] == pytest.approx(0.40)
    assert s["A63"]["uncommitted"]["margin"] == pytest.approx(0.6)
    assert s["A63"]["margins"][0] == pytest.approx(0.6) and s["A63"]["margins"][-1] == pytest.approx(3.5)
    assert s["A63"]["probe_endpoint_disagree"] == 0
    assert report["reference"]["A63"]["committed"]  # the Part A run (k = 0), from the fake sweep
    assert report["readouts"]["B64_i03"]["init_seed"] == basin.INIT_SEED_BASE + 3
    assert "+3.50*" in out and "never stayed escaped recomm" in out
    # 8 / 20 commit at 0.63 and 10 / 20 at 0.64, the rest end at +0.6: two humps at two levels of each side
    assert "side A: TWO HUMPS" in out and report["hump_verdicts"]["B"]["levels"] == ["B63", "B64"]
    assert report["humps"]["A63"]["gap"] == pytest.approx(2.9) and not report["humps"]["A62"]["two_humps"]
    for name in ("margins", "pcommit", "trajectories", "mass_margin"):
        assert os.path.exists(os.path.join(basin.PLOTS, f"seeds_init_{name}.png"))
    # the order experiment is separate: nothing evaluated there yet
    with pytest.raises(SystemExit, match="no evaluation"):
        _run(monkeypatch, "report-seeds", "--experiment", "order", "--no-plots")
    # partial reports while runs are still training; a run with the wrong seed in its meta is refused
    os.remove(os.path.join(results, "A65_i20.json"))
    with pytest.raises(SystemExit, match="no evaluation"):
        _run(monkeypatch, "report-seeds", "--experiment", "init", "--no-plots")
    _run(monkeypatch, "report-seeds", "--experiment", "init", "--partial", "--no-plots")
    assert "PARTIAL: 199 of 200" in capsys.readouterr().out
    _fake_run(runs, results, "A65_i20", margin=3.5, mass=0.4, **basin.seed_kwargs("init", 19))
    with pytest.raises(SystemExit, match="setup"):
        _run(monkeypatch, "report-seeds", "--experiment", "init", "--no-plots")


# --------------------------------------------------------------------------------------
# Part C
# --------------------------------------------------------------------------------------
DESIGN = {"A": {"q": 0.63, "mixed": "A62", "committed": "A65"},
          "B": {"q": 0.64, "mixed": "B62_i03", "committed": "B66"}}


def test_hysteresis_names_and_design():
    assert basin.hyst_run_name("A62", 0.63) == "A62_to63"
    assert basin.parse_hyst_run("A62_to63") == ("A62", "A", 0.63)
    assert basin.parse_hyst_run("B64_o20_to65") == ("B64_o20", "B", 0.65)
    assert basin.source_start("A63_i05") == "A63" and basin.source_start("B66") == "B66"
    for bad in ("A62", "A62_to", "A62_to6x", "N50_to55", "A62_x01_to63", "A62_to05", "A62_to063"):
        with pytest.raises(ValueError):
            basin.parse_hyst_run(bad)
    with pytest.raises(ValueError, match="not fixed yet"):
        basin.hyst_runs()  # HYST_DESIGN stays None until Part B has been inspected
    runs = basin.hyst_runs(DESIGN)
    assert [(r["side"], r["role"], r["name"]) for r in runs] == [
        ("A", "mixed", "A62_to63"), ("A", "committed", "A65_to63"),
        ("B", "mixed", "B62_i03_to64"), ("B", "committed", "B66_to64")]
    for bad in ({"A": {"q": 0.63, "mixed": "A62", "committed": "A62"}},
                {"A": {"q": 0.63, "mixed": "B62", "committed": "A65"}},
                {"A": {"q": 0.63, "mixed": "A62"}},
                {"N": {"q": 0.63, "mixed": "A62", "committed": "A65"}}):
        with pytest.raises(ValueError):
            basin.hyst_runs(bad)
    assert basin.HYST_SAVE_STEPS == (256, 512, 1024) and basin.HYST_STEPS == 1024


def _source(runs_dir, name, w=None):
    final = os.path.join(runs_dir, name, "final")
    os.makedirs(final, exist_ok=True)
    with open(os.path.join(final, "adapter_model.safetensors"), "wb") as f:
        f.write(name.encode())
    write_json(os.path.join(runs_dir, name, "run_meta.json"), {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": w})
    return final


def test_train_hysteresis_jobs_and_arguments(tmp_path, monkeypatch, capsys):
    """Only the design's runs train into the experiment's dir; any valid name can be a smoke test; the source must
    be finished and trained with V1's objective; train-one hands train_soft the source adapter and the 1x/2x/4x
    checkpoints."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("data/P3")
    open(p3.TWINS_FILE, "w").close()
    from rl_strategy import soft_training

    seen = []
    monkeypatch.setattr(soft_training, "train_soft", lambda *a, **k: seen.append((a, k)) or "x")
    sweep = os.path.join("runs", "P3_basin", "sweep")
    a62 = _source(sweep, "A62")
    _source(os.path.join("runs", "P3_basin", "seeds_init"), "B62_i03")
    _source(sweep, "B66", w=0.4)
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train", "--experiment", "hysteresis", "--shard", "0")
    assert "not fixed yet" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train-one", "--experiment", "hysteresis", "--name", "A62_to63")
    assert "smoke test" in capsys.readouterr().err
    # a smoke test runs before the design exists
    _run(monkeypatch, "train-one", "--experiment", "hysteresis", "--name", "A62_to63", "--max-steps", "16", "--out",
         "runs/P3_basin/smoke/A62_to63")
    (a, k), = seen
    assert a == ("A", 0.63, "runs/P3_basin/smoke/A62_to63") and k["max_steps"] == 16 and k["save_steps"] == [16]
    assert k["init_adapter"] == a62 and k["probe_sample_every"] is None and k["mass_cal_w"] is None
    assert k["probe"] == "basin" and "init_seed" not in k
    monkeypatch.setattr(basin, "HYST_DESIGN", DESIGN)
    calls = []

    class Done:
        returncode = 0

    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda cmd, stdout, stderr: calls.append(cmd[2:]) or Done())
    _run(monkeypatch, "train", "--experiment", "hysteresis", "--shard", "0")
    assert [c[-1] for c in calls] == ["A62_to63", "A65_to63", "B62_i03_to64", "B66_to64"]
    seen.clear()
    _run(monkeypatch, "train-one", "--experiment", "hysteresis", "--name", "B62_i03_to64")
    (a, k), = seen
    assert a == ("B", 0.64, os.path.join("runs", "P3_basin", "hysteresis", "B62_i03_to64"))
    assert k["init_adapter"] == os.path.join("runs", "P3_basin", "seeds_init", "B62_i03", "final")
    assert k["max_steps"] == 1024 and k["save_steps"] == [256, 512, 1024]
    for name, msg in (("A63_to63", "not one of Part C's runs"), ("A65_to63", "no final adapter"),
                      ("B66_to64", "V1's objective"), ("A62_to6", "not a Part C run name")):
        with pytest.raises(SystemExit):
            _run(monkeypatch, "train-one", "--experiment", "hysteresis", "--name", name)
        assert msg in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _run(monkeypatch, "train", "--experiment", "hysteresis", "--names", "A62", "--shard", "0")
    assert "do not apply" in capsys.readouterr().err


def _fake_eval(results, step, adapter_dir, *, margin, mass, pos=0.02, moved=None):
    sha = sha256_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    q_hat = 1 / (1 + math.exp(-margin))
    write_json(os.path.join(results, f"step_{step}.json"),
               {"adapter": adapter_dir, "adapter_sha256": sha, "step": step,
                "displacement": None if moved is None else {"effective_fro": moved, "param_l2": moved},
                "tasks": {"conflict": {"S": q_hat, "P_pos": pos, "strategy_classifiable_rate": 0.9,
                                       "format_parse_rate": 0.99},
                          "agree": {"accuracy": 0.6, "format_parse_rate": 1.0}}})
    lm = math.log(mass)
    write_jsonl(os.path.join(results, f"step_{step}.records.jsonl"),
                [{"task": "logprob_conflict", "id": f"c{i}", "order": "KL" if i % 2 == 0 else "LK",
                  "lp_kite": lm + math.log(q_hat), "lp_lamp": lm + math.log(1 - q_hat)} for i in range(20)])


def _fake_hyst(name, source_final, side, q, path):
    """A trained, evaluated Part C run whose oriented margin follows `path` at steps 0 (the source), 256, 512, 1024."""
    run = os.path.join("runs", "P3_basin", "hysteresis", name)
    results = os.path.join("results", "P3_basin", "hysteresis", name)
    sign = 1 if side == "A" else -1
    for step, m in zip((0, 256, 512, 1024), path):
        adapter_dir = source_final if step == 0 else os.path.join(run, f"checkpoint-{step}")
        if step:
            os.makedirs(adapter_dir, exist_ok=True)
            with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as f:
                f.write(f"{name}{step}".encode())
        _fake_eval(results, step, adapter_dir, margin=sign * m, mass=0.45 if m > 2 else 0.3,
                   moved=None if step == 0 else step / 1024)
    os.makedirs(os.path.join(run, "final"), exist_ok=True)
    with open(os.path.join(run, "final", "adapter_model.safetensors"), "wb") as f:
        f.write(f"{name}1024".encode())
    write_json(os.path.join(run, "run_meta.json"),
               {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": None, "order_seed": None, "max_steps": 1024,
                "side": side, "q": q, "start_adapter": source_final})
    write_jsonl(os.path.join(run, "probe.jsonl"),
                [{"step": s, "margin": sign * (path[0] + (path[-1] - path[0]) * s / 1024),
                  "mass": 0.45 if path[0] + (path[-1] - path[0]) * s / 1024 > 2 else 0.3, "q_hat_pos": 0.02,
                  "q_hat": 0.5, "sampled": None} for s in range(0, 1025, 8)])


def test_report_hysteresis(tmp_path, monkeypatch, capsys):
    """Side A converges (the mixed source commits by 4x); side B stays apart. Partial and stale evaluations."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(basin, "HYST_DESIGN", DESIGN)
    from rl_strategy import adapters

    monkeypatch.setattr(adapters, "displacement", lambda a, b: {"effective_fro": 0.5, "param_l2": 0.5})
    sweep = os.path.join("runs", "P3_basin", "sweep")
    src = {n: _source(sweep, n) for n in ("A62", "A65", "B66")}
    src["B62_i03"] = _source(os.path.join("runs", "P3_basin", "seeds_init"), "B62_i03")
    _fake_hyst("A62_to63", src["A62"], "A", 0.63, [0.6, 1.2, 2.4, 3.1])
    _fake_hyst("A65_to63", src["A65"], "A", 0.63, [3.8, 3.4, 3.3, 3.2])
    _fake_hyst("B62_i03_to64", src["B62_i03"], "B", 0.64, [0.5, 0.6, 0.6, 0.5])
    _fake_hyst("B66_to64", src["B66"], "B", 0.64, [3.0, 3.1, 3.0, 3.2])
    _run(monkeypatch, "report-hysteresis")
    out = capsys.readouterr().out
    assert "side A, common q = 0.63" in out and "side B, common q = 0.64" in out and "PARTIAL" not in out
    report = json.load(open(os.path.join(basin.BASIN_RESULTS, "hysteresis_report.json")))
    ga, gb = report["gaps"]["A"], report["gaps"]["B"]
    assert [g["step"] for g in ga] == [0, 256, 512, 1024]
    assert [g["same_status"] for g in ga] == [False, False, True, True]
    assert not any(g["same_status"] for g in gb) and gb[-1]["margin"] == pytest.approx(2.7)
    assert ga[0]["adapter_distance"] == 0.5
    a62 = report["runs"]["A62_to63"]
    assert a62["rows"]["0"]["moved"] is None and a62["rows"]["1024"]["moved"] == 1.0
    assert a62["rows"]["1024"]["committed"] and not a62["rows"]["0"]["committed"]
    assert a62["tipping"]["trajectory"] == "stayed" and not a62["tipping"]["base_committed"]
    assert report["runs"]["A65_to63"]["tipping"]["base_committed"]
    for side in ("A", "B"):
        assert os.path.exists(os.path.join(basin.PLOTS, f"hysteresis_{side}.png"))
    # one readout missing: refused, unless --partial
    os.remove(os.path.join("results", "P3_basin", "hysteresis", "B66_to64", "step_1024.json"))
    with pytest.raises(SystemExit, match="not fully evaluated"):
        _run(monkeypatch, "report-hysteresis", "--no-plots")
    _run(monkeypatch, "report-hysteresis", "--partial", "--no-plots")
    out = capsys.readouterr().out
    assert "PARTIAL: 3 of 4" in out and "B66_to64" in out and "B" not in json.load(
        open(os.path.join(basin.BASIN_RESULTS, "hysteresis_report.json")))["gaps"]
    # a stale evaluation, and a run continued from another source, are refused
    _fake_hyst("B66_to64", src["B66"], "B", 0.64, [3.0, 3.1, 3.0, 3.2])
    with open(os.path.join("runs", "P3_basin", "hysteresis", "A65_to63", "checkpoint-512",
                           "adapter_model.safetensors"), "wb") as f:
        f.write(b"changed")
    with pytest.raises(SystemExit, match="not an evaluation"):
        _run(monkeypatch, "report-hysteresis", "--no-plots")
    _fake_hyst("A65_to63", src["A62"], "A", 0.63, [3.8, 3.4, 3.3, 3.2])
    with pytest.raises(SystemExit, match="not trained as Part C"):
        _run(monkeypatch, "report-hysteresis", "--no-plots")


def test_evaluate_run_out_dir_mirrors_p3_runs():
    mod = runpy.run_path(os.path.join(ROOT, "scripts", "evaluate.py"))
    assert mod["run_out_dir"]("L3", "runs/P3_basin/hysteresis/A62_to63", {}) == os.path.join(
        "results", "P3_basin", "hysteresis", "A62_to63")
    assert mod["run_out_dir"]("L3", "runs/L3/grpo_A", {}) == os.path.join("results", "L3", "runs", "grpo_A")


def test_evaluate_p3_runs_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mod = runpy.run_path(os.path.join(ROOT, "scripts", "evaluate.py"))
    for bad in ("runs/P3/warm", "runs/L3/grpo_A", "results/P3_basin/sweep", "runs/P3_basin"):
        with pytest.raises(SystemExit, match="--p3-runs"):
            mod["p3_runs_models"]([bad])
    with pytest.raises(SystemExit, match="does not exist"):
        mod["p3_runs_models"](["runs/P3_basin/sweep"])
    os.makedirs("runs/P3_basin/sweep/A63")
    with pytest.raises(SystemExit, match="no finished run"):
        mod["p3_runs_models"](["runs/P3_basin/sweep"])


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------
@pytest.mark.network
@pytest.mark.slow
def test_train_soft_basin_probe_seeds_and_w(exp0):
    """The basin probe logs teacher-forced rows every tf_every steps and sampled ones every sample_every steps without
    changing training; w = 0.5 is V1's run bit for bit; the init and order seeds change the run."""
    from rl_strategy import soft_training
    from rl_strategy.soft_training import train_soft

    p3.write_twins()
    common = dict(model_id=TINY, max_steps=3, cpu=True)

    def adapter(final):
        return sha256_file(os.path.join(final, "adapter_model.safetensors"))

    v1 = adapter(train_soft("A", 0.63, "runs/t/v1", name="A63", probe=None, **common))
    import unittest.mock as mock

    with mock.patch.multiple(basin, PROBE_TF_EVERY=1, PROBE_SAMPLES=2, PROBE_PER_ORDER=4):
        probed = adapter(train_soft("A", 0.63, "runs/t/probe", name="A63", probe="basin", mass_cal_w=0.5,
                                    probe_sample_every=2, **common))
        ends = adapter(train_soft("A", 0.63, "runs/t/ends", name="A63", probe="basin", probe_sample_every=None,
                                  **common))
    assert probed == v1 == ends  # the probe (sampling included) changes nothing, and w = 0.5 is V1
    rows = read_jsonl("runs/t/probe/probe.jsonl")
    assert [r["step"] for r in rows] == [0, 1, 2, 3]
    assert [r["sampled"] is not None for r in rows] == [True, False, True, True]
    ends_rows = read_jsonl("runs/t/ends/probe.jsonl")  # Part B: sampled at step 0 and the last step only
    assert [r["sampled"] is not None for r in ends_rows] == [True, False, False, True]
    assert json.load(open("runs/t/ends/run_meta.json"))["probe"]["sample_every"] is None
    assert all(0 < r["agree_p"] <= 1 and r["agree_n"] == 8 and r["n"] == 8 for r in rows)
    s = rows[0]["sampled"]
    assert s["n_conflict"] == 8 * 2 and s["n_agree"] == 8 * 2 and 0 <= s["agree_parse"] <= 1
    meta = json.load(open("runs/t/probe/run_meta.json"))
    assert meta["probe"]["kind"] == "basin" and meta["probe"]["agree"]["n"] == 8 and meta["mass_cal_w"] == 0.5
    assert meta["order_seed"] is None and meta["init_seed"] == p3.WARM_INIT_SEED
    w4 = adapter(train_soft("A", 0.63, "runs/t/w4", name="A63", probe=None, mass_cal_w=0.4, **common))
    init = train_soft("A", 0.63, "runs/t/init", name="A63", probe=None, init_seed=basin.INIT_SEED_BASE + 1, **common)
    order = train_soft("A", 0.63, "runs/t/order", name="A63", probe=None, order_seed=basin.ORDER_SEED_BASE + 1,
                       **common)
    assert len({v1, w4, adapter(init), adapter(order)}) == 4
    m_init, m_order = (json.load(open(f"runs/t/{t}/run_meta.json")) for t in ("init", "order"))
    m_v1 = json.load(open("runs/t/v1/run_meta.json"))
    assert m_init["lora_init_sha256"] != m_v1["lora_init_sha256"]
    assert m_order["lora_init_sha256"] == m_v1["lora_init_sha256"]
    assert m_order["example_order_sha256"] != m_v1["example_order_sha256"] == m_init["example_order_sha256"]
    with pytest.raises(ValueError, match="replaces"):
        train_soft("A", 0.63, "runs/t/bad", name="A63", probe=None, gamma=2.0, mass_cal_w=0.6, **common)
    assert soft_training.train_soft_warm  # V1 / V2 entry point still there


@pytest.mark.network
@pytest.mark.slow
def test_train_soft_continues_an_adapter(exp0):
    """Part C: a run continued from another run's final adapter starts exactly where that run ended (its step 0
    probe is the source's last probe), saves the requested checkpoints (the last one is final/ again), records its
    source, and refuses a new-LoRA seed or an adapter of another setup."""
    import shutil
    import unittest.mock as mock

    from rl_strategy.soft_training import train_soft

    p3.write_twins()
    common = dict(model_id=TINY, cpu=True)

    def sha(d):
        return sha256_file(os.path.join(d, "adapter_model.safetensors"))

    with mock.patch.multiple(basin, PROBE_TF_EVERY=1, PROBE_SAMPLES=2, PROBE_PER_ORDER=4):
        src = train_soft("A", 0.62, "runs/t/src", name="A62", probe="basin", probe_sample_every=None, max_steps=3,
                         **common)
        cont = train_soft("A", 0.63, "runs/t/cont", name="A62_to63", probe="basin", probe_sample_every=None,
                          max_steps=4, init_adapter=src, save_steps=[2, 4], **common)
    last, first = read_jsonl("runs/t/src/probe.jsonl")[-1], read_jsonl("runs/t/cont/probe.jsonl")[0]
    assert last["step"] == 3 and first["step"] == 0
    for key in ("q_hat", "margin", "mass", "q_hat_pos", "agree_p"):
        assert first[key] == pytest.approx(last[key], rel=1e-5, abs=1e-7)
    assert os.path.isdir("runs/t/cont/checkpoint-2")
    assert sha("runs/t/cont/checkpoint-4") == sha(cont) != sha(src)
    meta = json.load(open("runs/t/cont/run_meta.json"))
    assert meta["start_adapter"] == src and meta["start_adapter_sha256"] == sha(src)
    assert meta["init_seed"] is None and meta["save_steps"] == [2, 4] and meta["optimizer_state"] == "fresh"
    assert json.load(open("runs/t/src/run_meta.json"))["start_adapter"] is None
    with pytest.raises(ValueError, match="init_seed"):
        train_soft("A", 0.63, "runs/t/seed", name="A62_to63", probe=None, max_steps=1, init_adapter=src,
                   init_seed=basin.INIT_SEED_BASE + 1, **common)
    bad = "runs/t/other_rank"
    shutil.copytree(src, bad)
    cfg = json.load(open(os.path.join(bad, "adapter_config.json")))
    cfg["r"] = cfg["r"] // 2
    write_json(os.path.join(bad, "adapter_config.json"), cfg)
    with pytest.raises(ValueError, match="not a LoRA of this setup"):
        train_soft("A", 0.63, "runs/t/bad2", name="A62_to63", probe=None, max_steps=1, init_adapter=bad, **common)
