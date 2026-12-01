from dataclasses import dataclass, field

ROLES = ["baseline", "substitute", "assistant", "mentor"]
N_REPLICATIONS = 25
SHIFTS = 45
SHIFT_MINUTES = 480.0
PHASE_OF_SHIFT = lambda s: "normal" if s <= 30 else ("peak" if s <= 40 else "outage")
EXC_PER_SHIFT = {"normal": 3, "peak": 6, "outage": 3}

ROUTINE_MEDIAN_MIN = 2.0
ROUTINE_SIGMA = 0.3

T0_MIN = 8.0
TMIN_MIN = 2.5
BETA = 0.35
LAMBDA = 0.98
E0_NOVICE = 0.0
E0_EXPERIENCED = 150.0
MEMORY_WINDOW = 30

T_SUBSTITUTE = 0.5
T_ASSISTANT_REVIEW = 1.5
T_MENTOR_FEEDBACK = 0.5

PROBE_EVERY = 5
PROBE_SIZE = 5
IDEA_EVERY = 10
IDEA_MAX = 3
KAPPA = 5.0
PRE_WINDOW = (26, 30)

FAMILIES = [
    "inventory_discrepancy", "damaged_item", "substitution_decision",
    "delivery_promise_conflict", "packaging_constraint", "faulty_system_data",
]
POOL_PER_FAMILY = 150
PROBE_RESERVE_PER_FAMILY = 25
INIT_RESERVE_PER_FAMILY = 10
N_OPTIONS = 4
RULES_PER_FAMILY = 4
TACIT_PER_FAMILY = 1
CAPABILITIES = ["documented", "full"]
import os as _os
CAPABILITY = _os.environ.get("SIM_CAPABILITY", "documented")
AUDIT_SHARE = 0.5
GOLD_LONGEST_CAP = 0.25
GOLD_DETAIL_CAP = 0.25
PRETEST_NAIVE_RUNS = 2
PRETEST_NAIVE_MAX_CORRECT = 1
PRETEST_INFORMED_RUNS = 1
PRETEST_WORKERS = 4
MAX_ATTEMPTS_PER_RULE = 80
MIN_PER_RULE = 20

AGENT_MODEL = "claude-haiku-5-5"
WORKER_MODEL = AGENT_MODEL
GENAI_MODEL = AGENT_MODEL
VIGNETTE_MODEL = AGENT_MODEL
STRICT_TOOLS = True
EFFORT = "low"
JUDGE_MODEL = "claude-sonnet-5-5"
MAX_TOKENS_RESOLUTION = 400
MAX_TOKENS_DECIDE = 100
MAX_TOKENS_PROBE = 400
MAX_TOKENS_IDEAS = 900
MAX_TOKENS_GENAI = 350
MAX_TOKENS_VIGNETTE_BATCH = 12000
MAX_TOKENS_CEILING = 16000

MAX_RETRIES = 6
OUTAGE_WAIT_S = 60
OUTAGE_MAX_S = 1800
ALLOW_FALLBACK = False
FALLBACK_SHARE_MAX = 0.01
FALLBACK_MAX_REPEATS = 2

PRICES = {
    "claude-haiku-5-5":          {"in": 0.10, "out": 0.50, "cw": 0.125, "cr": 0.01},
    "claude-sonnet-5-5":         {"in": 2.00, "out": 10.00, "cw": 2.50, "cr": 0.10},
}
PRICE_IN = PRICES[AGENT_MODEL]["in"]
PRICE_OUT = PRICES[AGENT_MODEL]["out"]
PRICE_CACHE_WRITE = PRICES[AGENT_MODEL]["cw"]
PRICE_CACHE_READ = PRICES[AGENT_MODEL]["cr"]
PRICES_CONFIRMED = True
BUDGET_USD = 90.0
BUDGET_WARN = 0.8

MASTER_SEED = 20261101

ROLE_COLORS = {
    "baseline": "#6B57C8",
    "substitute": "#D55E00",
    "assistant": "#0072B2",
    "mentor": "#009E73",
}
ROLE_LABELS = {
    "baseline": "No-GenAI baseline", "substitute": "Substitute",
    "assistant": "Assistant", "mentor": "Mentor",
}


def _suffix() -> str:
    if CAPABILITY not in CAPABILITIES:
        raise ValueError(f"CAPABILITY must be one of {CAPABILITIES}, got {CAPABILITY!r}")
    return "" if CAPABILITY == "documented" else "_full"


@dataclass
class Paths:
    root: str = "data"
    pools: str = "data/pools.json"
    scenarios: str = "data/scenarios"
    runs: str = field(default_factory=lambda: "data/runs" + _suffix())
    analysis: str = field(default_factory=lambda: "data/analysis" + _suffix())
    figures: str = field(default_factory=lambda: "data/figures" + _suffix())
    audit: str = "data/audit"


def stable_seed(*parts) -> int:
    import hashlib
    h = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & 0x7FFFFFFFFFFFFFFF


def t_of_E(E: float) -> float:
    return TMIN_MIN + (T0_MIN - TMIN_MIN) * (1.0 + E) ** (-BETA)


def update_E(E: float, a: int) -> float:
    return LAMBDA * E + a
