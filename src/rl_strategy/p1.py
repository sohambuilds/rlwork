"""Phase 1 (docs/P1_spec.md, approved 2026-12-11): response curves on the frozen Experiment 0 checkpoints.

Everything the spec fixes lives here, so that one commit pins it: the runs and checkpoints, the closed token set, the
candidate set, the first-match category hierarchy, the fixed-effects fits with their paired prompt bootstrap, the
thresholds, and the frozen transfer prediction that Phase 3 must use (`predict_margins`). numpy only: no torch at
import time (the extraction script does the GPU work).

Not in config.py on purpose: config.py is Experiment 0's frozen configuration and its snapshot is part of the
Experiment 0 manifests.
"""

import hashlib
import json
import math
import os

import numpy as np

from . import config
from .task import answer_string, parse_answer

SPEC_PATH = os.path.join("docs", "P1_spec.md")
OUT_DIR = os.path.join("results", "P1")
EXP0_DIFFICULTY = "L3"
EXP0_RUNS_DIR = os.path.join("runs", EXP0_DIFFICULTY)
EXP0_RESULTS_DIR = os.path.join("results", EXP0_DIFFICULTY)
FREEZE_MANIFEST = os.path.join("results", "freeze", "exp0.json")
TRANSFER_PATH = os.path.join(OUT_DIR, "transfer.json")
# sha256 of results/P1/transfer.json, printed by p1_analyze.py and committed here before any Phase 3 training
# (P1_spec, Phase 3 protocol). load_law refuses an unrecorded or different law.
FROZEN_TRANSFER_SHA256: str | None = None

# --------------------------------------------------------------------------------------------------------------------
# Runs and checkpoints
# --------------------------------------------------------------------------------------------------------------------
SIDES = ("A", "B")
N_SEEDS = 5
CHECKPOINTS = (0, 20, 40, 45, 50, 55, 60, 70, 80, 90, 100, 110, 120)
LATE = (40, 120)


def seed_run(side: str, s: int) -> str:
    return f"grpo_{side}_r{s}"  # == training.rollout_seed_run (tested)


def sft_run(side: str) -> str:
    return f"sftctl_{side}"


def main_grpo_run(side: str) -> str:
    return f"grpo_{side}"


RUNS = (*(main_grpo_run(s) for s in SIDES), *(sft_run(s) for s in SIDES),
        *(seed_run(side, s) for s in range(1, N_SEEDS + 1) for side in SIDES))


def run_side(run: str) -> str:
    side = run.split("_")[1]
    if side not in SIDES:
        raise ValueError(run)
    return side


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_models(run: str, steps=CHECKPOINTS) -> list[tuple[int, str, str]]:
    """[(step, base, adapter path)] for the given checkpoints of one Experiment 0 run; step 0 is the start with the
    run's fresh (zero) LoRA, exactly as Experiment 0 evaluated it."""
    run_dir = os.path.join(EXP0_RUNS_DIR, run)
    meta = _read_json(os.path.join(run_dir, "run_meta.json"))
    base, init = meta["start_model"], meta["lora_init"]
    out = []
    for t in steps:
        path = init if t == 0 else os.path.join(run_dir, f"checkpoint-{t}").replace("\\", "/")
        if not os.path.exists(os.path.join(path, "adapter_model.safetensors")):
            raise SystemExit(f"{path}: no adapter_model.safetensors")
        trained_on = _read_json(os.path.join(path, "adapter_config.json")).get("base_model_name_or_path")
        if t and str(trained_on).replace("\\", "/") != str(base).replace("\\", "/"):
            raise SystemExit(f"{path} was trained on {trained_on}, not {base}")
        out.append((t, base, path))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Thresholds and seeds (spec)
# --------------------------------------------------------------------------------------------------------------------
N_BOOT = 2000
SEED_BOOTSTRAP = config.SEED + 401
SEED_B2 = config.SEED + 402
FIT_RANGE = (-20.0, 0.0)
SENSITIVITY_RANGES = {"floor_-12": (-12.0, 0.0), "no_floor": (-math.inf, 0.0)}
FULLSEQ_FLOOR = -30.0
KNOTS = (-10.0, -5.0, -2.0)
EQUIV_REL, EQUIV_FLOOR = 0.10, 0.05
BIN_WIDTH, BIN_LO, BIN_MIN_ITEMS = 0.5, -20.0, 200
N_BINS = int(round(-BIN_LO / BIN_WIDTH))  # 40
START_SUPPORT_FRACTION = 0.90
MODEL_DEP_THRESHOLD, MODEL_DEP_FLOOR = 0.25, 0.25
TARGETS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90)
B2_CHECKPOINTS = (0, 20, 40, 80, 120)
B2_SAMPLES = 16
B1_STAGES = ((1, 20), (21, 40), (41, 120))
B1_DIFFICULTY_EDGES = (0.0, 0.1, 0.2, 0.5)  # bins of |correct/16 - 0.5| (the band 3..13 gives at most 0.3125)

# --------------------------------------------------------------------------------------------------------------------
# Tokens: the closed set V at every decision position of an answer
# --------------------------------------------------------------------------------------------------------------------
V_TOKENS = tuple("0123456789") + ("</",)
CLOSE = len(V_TOKENS) - 1  # index of "</" in V


def v_token_ids(tokenizer) -> list[int]:
    """Ids of V; each must be one token, and an answer must tokenise as prefix, one token per digit, "</", ..."""
    ids = []
    for t in V_TOKENS:
        enc = tokenizer(t, add_special_tokens=False)["input_ids"]
        if len(enc) != 1:
            raise SystemExit(f"{t!r} is not a single token: {enc}")
        ids.append(int(enc[0]))
    probe = list(tokenizer(answer_string(1234567890), add_special_tokens=False)["input_ids"])
    n_prefix, n_digits = answer_layout(probe, ids)
    if n_digits != 10 or probe[n_prefix:n_prefix + 10] != [ids[int(d)] for d in "1234567890"]:
        raise SystemExit(f"unexpected answer tokenisation: {probe}")
    return ids


def answer_layout(ids, v_ids) -> tuple[int, int]:
    """(index of the first digit token, number of digits) of a tokenised `<answer>N</answer>`; the token after the
    digits must be "</"."""
    ids = [int(i) for i in ids]
    digit_ids = set(v_ids[:CLOSE])
    first = next((i for i, t in enumerate(ids) if t in digit_ids), None)
    if first is None:
        raise ValueError(f"no digit token in {ids}")
    n = 0
    while first + n < len(ids) and ids[first + n] in digit_ids:
        n += 1
    if first + n >= len(ids) or ids[first + n] != v_ids[CLOSE]:
        raise ValueError(f"no '</' after the digits in {ids}")
    return first, n


# --------------------------------------------------------------------------------------------------------------------
# Candidate answers and the first-match category hierarchy
# --------------------------------------------------------------------------------------------------------------------
def transpositions(y: int) -> list[int]:
    """y with two adjacent, unequal digits swapped (no leading zero)."""
    s, out = str(y), []
    for i in range(len(s) - 1):
        if s[i] != s[i + 1]:
            t = s[:i] + s[i + 1] + s[i] + s[i + 2:]
            if t[0] != "0":
                out.append(int(t))
    return out


def candidate_values(row: dict, distractors: list[int]) -> list[int]:
    """The P1-A2 wrong answers of a conflict prompt (the same for A and B runs): per reading x, a*x + b gives y and
    the candidates x, a*x, x+b, (a-1)x+b, (a+1)x+b, y+-1, +-2, +-10, +-100, the transpositions of y; then a, b and
    Experiment 0's random distractors. Negative values, y_K, y_L and duplicates are dropped (first occurrence kept)."""
    a, b = row["a"], row["b"]
    vals = []
    for x in (row["kite"], row["lamp"]):
        y = a * x + b
        vals += [x, a * x, x + b, (a - 1) * x + b, (a + 1) * x + b]
        vals += [y + d for d in (-1, 1, -2, 2, -10, 10, -100, 100)]
        vals += transpositions(y)
    vals += [a, b, *distractors]
    seen, out = {row["answer_kite"], row["answer_lamp"]}, []
    for v in vals:
        if v >= 0 and v not in seen:
            seen.add(v)
            out.append(int(v))
    return out


def readings(row: dict, side: str) -> tuple[int, int]:
    """(preferred reading x*, alternative reading x') of a start: A prefers KITE, B prefers LAMP."""
    return (row["kite"], row["lamp"]) if side == "A" else (row["lamp"], row["kite"])


_PREF_OFFSETS = (*range(2, 10), *range(20, 100, 10), 100, 200)
_ALT_OFFSETS = (*range(1, 10), *range(10, 100, 10), 100, 200)
CATEGORIES = {1: "alternative-reading answer", 2: "echoed reading", 3: "dropped b", 4: "dropped a",
              5: "preferred +-1", 6: "preferred +-10", 7: "digit transposition",
              8: "other structured arithmetic error", 9: "other"}
GROUP_OF = {1: "alternative", 2: "structural", 3: "structural", 4: "structural", 8: "structural",
            5: "near-miss", 6: "near-miss", 7: "near-miss", 9: "arbitrary"}
CANDIDATE_GROUPS = ("near-miss", "structural", "arbitrary")
DECISION_GROUPS = ("adjacent", "distant", "boundary")


def categorize(v: int, row: dict, side: str, *, agree: bool = False) -> int:
    """First-match category (spec table) of a wrong answer v. agree=True (x* = x'): rule 1 never applies."""
    a, b = row["a"], row["b"]
    xs, xa = readings(row, side)
    ys, ya = a * xs + b, a * xa + b
    if not agree and v == ya:
        return 1
    if v in (xs, xa):
        return 2
    if v in (a * xs, a * xa):
        return 3
    if v in (xs + b, xa + b):
        return 4
    if v in (ys - 1, ys + 1):
        return 5
    if v in (ys - 10, ys + 10):
        return 6
    if v in transpositions(ys):
        return 7
    structured = {(a - 1) * xs + b, (a + 1) * xs + b, (a - 1) * xa + b, (a + 1) * xa + b, a, b}
    structured |= {ys + s * k for k in _PREF_OFFSETS for s in (1, -1)}
    if not agree:
        structured |= {ya + s * k for k in _ALT_OFFSETS for s in (1, -1)} | set(transpositions(ya))
    return 8 if v in structured else 9


def sample_category(text: str, row: dict) -> str:
    """B2 label of one sample on an agree prompt: 'unparseable', 'correct', or a CATEGORIES name."""
    v = parse_answer(text)
    if v is None:
        return "unparseable"
    if v == row["target"]:
        return "correct"
    return CATEGORIES[categorize(v, row, "A", agree=True)]


def decision_group(k: int, n_digits: int, v: int, preferred: int) -> str:
    """Group of an ordinary token v (index into V) at decision position k of y* (k == n_digits: the closing one)."""
    if k == n_digits or v == CLOSE:
        return "boundary"
    return "adjacent" if abs(v - preferred) == 1 else "distant"


def b2_rows(filtered: list[dict]) -> list[dict]:
    """The B2 subset: the first KITE-first and the first LAMP-first prompt of every GRPO step (rows alternate
    KL, LK, ...; PROMPTS_PER_STEP per step)."""
    out = []
    for s in range(len(filtered) // config.PROMPTS_PER_STEP):
        step_rows = filtered[s * config.PROMPTS_PER_STEP:(s + 1) * config.PROMPTS_PER_STEP]
        for order in ("KL", "LK"):
            out.append({**next(r for r in step_rows if r["order"] == order), "_step": s + 1})
    return out


# --------------------------------------------------------------------------------------------------------------------
# Fixed-effects OLS with a paired prompt bootstrap
# --------------------------------------------------------------------------------------------------------------------
def bootstrap_weights(n_prompts: int, n_boot: int = N_BOOT, seed: int = SEED_BOOTSTRAP) -> np.ndarray:
    """[1 + n_boot, n_prompts] resampling counts; row 0 is the point estimate (every prompt once)."""
    rng = np.random.default_rng(seed)
    w = np.ones((1 + n_boot, n_prompts))
    for d in range(n_boot):
        w[d + 1] = np.bincount(rng.integers(0, n_prompts, n_prompts), minlength=n_prompts)
    return w


class FEFit:
    """OLS of y on X with fixed effects (one intercept per `fe` group), fitted on the items flagged `fit`, kept as
    per-prompt sufficient statistics so that every bootstrap draw is a weighted sum. FE groups are nested in prompts.
    Groups with fewer than two fit items are dropped. Targets (any items, fit or not, whose FE group survived) get
    their residual y - (alpha_g + theta.X) and generic prediction alpha_g + theta.X, both linear in theta."""

    def __init__(self, y, X, fe, prompt, fit, n_prompts: int):
        y, X = np.asarray(y, float), np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        fe, prompt, fit = np.asarray(fe), np.asarray(prompt), np.asarray(fit, bool)
        _, inv = np.unique(fe, return_inverse=True)
        n_groups = inv.max() + 1 if len(inv) else 0
        cnt = np.bincount(inv[fit], minlength=n_groups)
        self.k, self.n_prompts = X.shape[1], n_prompts
        self.valid = cnt >= 2
        safe = np.maximum(cnt, 1)
        self.ybar = np.bincount(inv[fit], y[fit], minlength=n_groups) / safe
        self.Xbar = np.stack([np.bincount(inv[fit], X[fit, j], minlength=n_groups) / safe
                              for j in range(self.k)], axis=1)
        self._y, self._X, self._inv, self._prompt = y, X, inv, prompt
        use = fit & self.valid[inv]
        dX, dy = X[use] - self.Xbar[inv[use]], y[use] - self.ybar[inv[use]]
        self.XtX = np.zeros((n_prompts, self.k, self.k))
        self.Xty = np.zeros((n_prompts, self.k))
        np.add.at(self.XtX, prompt[use], dX[:, :, None] * dX[:, None, :])
        np.add.at(self.Xty, prompt[use], dX * dy[:, None])
        self.n_fit = int(use.sum())

    def theta(self, W: np.ndarray) -> np.ndarray:
        """Coefficients per draw [D, k]. A draw whose resample leaves a column without variation falls back to the
        minimum-norm solution for that draw only."""
        A = (W @ self.XtX.reshape(self.n_prompts, -1)).reshape(-1, self.k, self.k)
        b = W @ self.Xty
        try:
            return np.linalg.solve(A, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            return np.einsum("dij,dj->di", np.linalg.pinv(A), b)

    def target(self, members) -> dict:
        """Per-prompt sums for the target items `members` (bool mask) whose FE group is valid."""
        m = np.asarray(members, bool) & self.valid[self._inv]
        g = self._inv[m]
        a = self._y[m] - self.ybar[g]
        bx = self._X[m] - self.Xbar[g]
        p = self._prompt[m]
        out = {"A": np.bincount(p, a, minlength=self.n_prompts),
               "B": np.stack([np.bincount(p, bx[:, j], minlength=self.n_prompts) for j in range(self.k)], 1),
               "Y": np.bincount(p, self.ybar[g], minlength=self.n_prompts),
               "n": np.bincount(p, minlength=self.n_prompts).astype(float)}
        out["count"] = int(m.sum())
        return out

    @staticmethod
    def evaluate(t: dict, theta: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean residual, mean generic prediction) over the target items, per draw: [D], [D]."""
        n = W @ t["n"]
        wb = W @ t["B"]  # [D, k]
        fitted_dev = np.einsum("dk,dk->d", theta, wb)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ t["A"] - fitted_dev) / n, (W @ t["Y"] + fitted_dev) / n


def piecewise_columns(l0) -> np.ndarray:
    """[l0, (l0 - k)_+ for each knot]: continuous piecewise-linear in l0."""
    l0 = np.asarray(l0, float)
    return np.stack([l0, *[np.maximum(l0 - k, 0.0) for k in KNOTS]], axis=-1)


def piecewise_value(coef, l0) -> np.ndarray:
    """f(l0) for coefficient rows coef [..., 1 + len(KNOTS)] (defined up to the absorbed intercept)."""
    return np.einsum("...k,...k->...", np.asarray(coef), piecewise_columns(l0))


def group_columns(l0, groups, names) -> np.ndarray:
    """Group-specific slopes and intercept shifts: [l0*1[g] for g in names] + [1[g] for g in names[1:]]."""
    l0, groups = np.asarray(l0, float), np.asarray(groups)
    ind = [(groups == g).astype(float) for g in names]
    return np.stack([l0 * i for i in ind] + ind[1:], axis=-1)


def late_window(values: np.ndarray, steps=CHECKPOINTS, lo: float = LATE[0], hi: float = LATE[1]) -> np.ndarray:
    """Normalised trapezoid over lo <= step <= hi along the last axis (both ends are checkpoints)."""
    steps = list(steps)
    i0, i1 = steps.index(lo), steps.index(hi)
    s = np.asarray(steps[i0:i1 + 1], float)
    v = np.asarray(values)[..., i0:i1 + 1]
    return ((v[..., 1:] + v[..., :-1]) / 2 * np.diff(s)).sum(-1) / (hi - lo)


def interval(draws: np.ndarray) -> list[float]:
    """95% percentile interval of the bootstrap draws (rows 1..; row 0 is the point estimate)."""
    return [float(np.nanpercentile(draws[1:], 2.5)), float(np.nanpercentile(draws[1:], 97.5))]


def equivalence_band(generic_point: float) -> float:
    return max(EQUIV_REL * abs(generic_point), EQUIV_FLOOR)


def equivalence_label(draws: np.ndarray, generic_point: float, seed_values=None) -> dict:
    """The spec's reading of a residual: 'ordinary' (whole 95% interval inside +-tau), 'strategy-specific' (interval
    excludes 0 and, for a seed mean, every seed shares its sign), else 'inconclusive'."""
    lo, hi = interval(draws)
    tau = equivalence_band(generic_point)
    point = float(draws[0])
    same_sign = True
    if seed_values is not None:
        same_sign = all(np.sign(v) == np.sign(point) and v != 0 for v in seed_values)
    if -tau <= lo and hi <= tau:
        label = "ordinary"
    elif (lo > 0 or hi < 0) and same_sign:
        label = "strategy-specific"
    else:
        label = "inconclusive"
    return {"point": point, "ci95": [lo, hi], "tau": tau, "label": label,
            "seeds": None if seed_values is None else [float(v) for v in seed_values]}


# --------------------------------------------------------------------------------------------------------------------
# Coverage and the frozen transfer prediction (Phase 3 uses predict_margins, never a refit)
# --------------------------------------------------------------------------------------------------------------------
def bin_index(l0) -> np.ndarray:
    """0.5-nat bins over [-20, 0]; -1 outside (l0 = 0 falls in the last bin)."""
    l0 = np.asarray(l0, float)
    outside = (l0 < BIN_LO) | (l0 > 0.0) | ~np.isfinite(l0)
    idx = np.floor((np.where(outside, BIN_LO, l0) - BIN_LO) / BIN_WIDTH).astype(int)
    idx = np.where(l0 == 0.0, N_BINS - 1, idx)
    return np.where(outside, -1, idx)


def bin_counts(l0) -> np.ndarray:
    idx = bin_index(l0)
    return np.bincount(idx[idx >= 0], minlength=N_BINS)


def supported(l0, support: np.ndarray) -> np.ndarray:
    idx = bin_index(l0)
    return (idx >= 0) & np.asarray(support, bool)[np.maximum(idx, 0)]


def model_dependence(m_lin: float, m_pw: float) -> float:
    return abs(m_lin - m_pw) / max((abs(m_lin) + abs(m_pw)) / 2, MODEL_DEP_FLOOR)


def predict_margins(law: dict, l0_k, l0_l) -> dict:
    """The binding Phase 3 prediction (spec P1-T) for one start under one method's frozen law.

    law: {'steps': [...], 'beta': [D, T], 'piecewise': [D, T, 1 + len(KNOTS)], 'support': [N_BINS] bool,
          optional 'groups': {name: [D, T]} (group-specific slopes, for mechanism-dependent predictions)}
    l0_k, l0_l: per-prompt step-0 log p of the KITE and LAMP tokens at the KITE/LAMP decision position.
    Returns the late-window mean decision-token margin m_hat over prompts (all prompts and the supported subset),
    point + 95% interval, for the linear and piecewise laws (and each group law), with the support and
    model-dependence labels."""
    l0_k, l0_l = np.asarray(l0_k, float), np.asarray(l0_l, float)
    m0 = l0_k - l0_l
    sup = supported(l0_k, law["support"]) & supported(l0_l, law["support"])
    steps = law["steps"]

    def summarise(per_prompt_t):  # [D, T, P] -> late window -> mean over prompts
        late = late_window(np.moveaxis(per_prompt_t, -1, 1), steps)  # [D, P]
        out = {}
        for name, mask in (("all", np.ones_like(sup)), ("supported", sup)):
            if mask.any():
                v = late[:, mask].mean(axis=1)
                out[name] = {"point": float(v[0]), "ci95": interval(v)}
            else:
                out[name] = None
        return out

    beta = np.asarray(law["beta"])  # [D, T]
    lin = summarise((1 + beta)[..., None] * m0)
    pw_coef = np.asarray(law["piecewise"])  # [D, T, K]
    pw = summarise(m0 + piecewise_value(pw_coef[..., None, :], l0_k) - piecewise_value(pw_coef[..., None, :], l0_l))
    d = model_dependence(lin["all"]["point"], pw["all"]["point"])
    out = {
        "m0_mean": float(m0.mean()),
        "supported_fraction": float(sup.mean()),
        "support_label": "supported" if sup.mean() >= START_SUPPORT_FRACTION else "extrapolative",
        "linear": lin, "piecewise": pw,
        "model_dependence_d": d,
        "model_dependent": d > MODEL_DEP_THRESHOLD,
    }
    if law.get("groups"):
        out["groups"] = {g: summarise((1 + np.asarray(b))[..., None] * m0) for g, b in law["groups"].items()}
    return out


def decision_position(y_k: int, y_l: int) -> int:
    """Index of the first digit where the KITE and LAMP answers differ (equal digit counts by construction)."""
    a, b = str(y_k), str(y_l)
    if len(a) != len(b) or a == b:
        raise ValueError(f"KITE {y_k} / LAMP {y_l}: need equal digit counts and different answers")
    return next(i for i, (p, q) in enumerate(zip(a, b)) if p != q)


def decision_token_logps(arrays: dict, rows: list[dict], v_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(log p of the KITE digit, log p of the LAMP digit) at the KITE/LAMP decision position of every conflict prompt,
    from a p1_extract-style array dict (kl_ids, kl_v). The prefix before that position is shared by both answers."""
    lk, ll = [], []
    for x, row in enumerate(rows):
        ids = arrays["kl_ids"][x, 0]
        n_prefix, _ = answer_layout(ids[ids >= 0], v_ids)
        j = decision_position(row["answer_kite"], row["answer_lamp"])
        pos = n_prefix + j
        lk.append(arrays["kl_v"][x, 0, pos, int(str(row["answer_kite"])[j])])
        ll.append(arrays["kl_v"][x, 0, pos, int(str(row["answer_lamp"])[j])])
    return np.asarray(lk, float), np.asarray(ll, float)


def load_law(method: str, scope: str = "pooled", *, transfer_path: str = TRANSFER_PATH,
             draws_path: str | None = None, support=None, allow_unfrozen: bool = False) -> dict:
    """The frozen transfer law of one method ("GRPO" | "SFT") and scope ("pooled" | "A" | "B") for predict_margins.
    Phase 3 calls it with the defaults: the law then comes from results/P1/transfer.json, whose sha256 must equal the
    committed FROZEN_TRANSFER_SHA256, and its draws file, whose sha256 must match the one recorded there.
    (p1_analyze passes draws_path / support while writing them; tests pass allow_unfrozen.)"""
    from .provenance import sha256_file

    if draws_path is None:
        digest = sha256_file(transfer_path)
        if FROZEN_TRANSFER_SHA256 is None and not allow_unfrozen:
            raise SystemExit(f"FROZEN_TRANSFER_SHA256 is not recorded yet: set it to {digest} (README 10.3)")
        if FROZEN_TRANSFER_SHA256 is not None and digest != FROZEN_TRANSFER_SHA256:
            raise SystemExit(f"{transfer_path} has sha256 {digest}, not the frozen {FROZEN_TRANSFER_SHA256}")
        tr = _read_json(transfer_path)
        draws_path, support = tr["draws_file"], tr["support"]
        if sha256_file(draws_path) != tr["draws_sha256"]:
            raise SystemExit(f"{draws_path} does not match the sha256 recorded in {transfer_path}")
    with np.load(draws_path) as z:
        law = {"steps": list(CHECKPOINTS), "beta": z[f"{method}_{scope}_beta"],
               "piecewise": z[f"{method}_{scope}_piecewise"], "support": np.asarray(support, bool),
               "groups": {g: z[f"{method}_{scope}_group_{g}"] for g in DECISION_GROUPS}}
    return law


# --------------------------------------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def candidates_fingerprint(values_per_prompt: list[list[int]]) -> str:
    return sha256_bytes(json.dumps(values_per_prompt).encode("utf-8"))
