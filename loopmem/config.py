from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LOCKED_PATH = RUNS / "locked.json"

# Vocab: 16 special + 256 entities + 240 attributes = 512
VOCAB_SIZE = 512
N_SPECIAL = 16
N_ENTITIES = 256
N_ATTRS = 240
CHANCE = 1.0 / N_ATTRS  # 1/240 = 0.004166666...

N_FACTS = 100  # 4 early sessions * 25 facts/session = 100 presented facts
FACTS_PER_EARLY_SESSION = 25
N_EARLY_SESSIONS = 4
N_LATE_SESSIONS = 4
N_SESSIONS = 8
QUESTIONS_PER_EARLY_SESSION = 25
QUESTIONS_PER_LATE_SESSION = 25
N_VAL_EPISODES = 200
N_TEST_EPISODES = 500

TRAIN_GEN_SEED = 10001
VAL_GEN_SEED = 10002
TEST_GEN_SEED = 10003

D_MODEL = 384
N_HEADS = 6
N_PRELUDE = 2
N_CORE = 2
N_CODA = 2
D_FF = 4096
D_FF_VANILLA_A = 4736
D_FF_CHOC = 3648
D_FF_CHOC_A = 4096
N_SLOTS = 1024

# Chocolate sparse associative-memory parameters (in-LLM PKM table + 1,024-slot Kanerva SDM)
IN_LLM_ENTRIES = 256
IN_LLM_HEADS = 4
IN_LLM_K = 8
MEM_HEADS = 16
MEM_K_SPARSE = 2

L_TRAIN_MIN = 1
L_TRAIN_MAX = 6
L_TEST = 4
L_SWEEP = (1, 2, 4, 6, 8)

LR = 5e-4
MIN_LR = 1e-5
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
LOG_EVERY = 100
VAL_EVERY = 1000
CKPT_EVERY = 500
GATE_BIAS = -2.0

VANILLA_ARMS = ("A", "B", "C", "D", "REF")
CHOCOLATE_ARMS = ("CA", "CB", "CC", "CD", "CREF")
ARMS = VANILLA_ARMS + CHOCOLATE_ARMS
SLEEP_ARMS = ("Sleep-B", "Sleep-CB")
ALL_ARMS = ARMS + SLEEP_ARMS
SLEEP_LOOPS = (1, 2, 4, 8)
SEEDS_AD = (0, 1, 2)
SEEDS_REF = (0,)

VRAM_BUDGET_GB = 10.0
TARGET_HOURS = 28.0
N_RUNS = 26  # Vanilla (13) + Chocolate (13), baseline queue untouched

# Follow-up suites after the locked 26-job 8k baseline. Stored in separate dirs so 8k scores stay intact.
EXTEND_SUBDIR = "extend"            # 8k -> 14k WSD rescue on the 3 late-grokking seeds (CB s1, B s2, C s0)
V2_SUBDIR = "v2_12k"                # 12k WSD from scratch with v2 (memory-aware write + loop-step emb)
SCALE_SUBDIR = "scale_84m"          # ~83.6M scaled pilot (d=768, h=12, slots=2048) with v2 + WSD
MULTIHOP_SUBDIR = "multihop_pilot"  # Cross-session 2-hop composition pilot (CB vs CC vs B + CD leak check)
MULTIHOP_V3_SUBDIR = "multihop_v3"  # Fixed 2-hop pilot (--freeze-late-writes --aux-1hop --no-usage-deflect)
CLOUD_1HOP_SUBDIR = "cloud_84m_1hop"
CLOUD_2HOP_SUBDIR = "cloud_84m_2hop"
CLOUD_2HOP_V3_SUBDIR = "cloud_84m_2hop_v3"  # Fixed 2-hop (--freeze-late-writes --aux-1hop --no-usage-deflect)
FOLLOWUP_SUBDIR = "long"            # 16k B/CB reruns from scratch
SLEEP_SUBDIR = "sleep"              # Optional parked Sleep suite (Sleep-B / Sleep-CB, N=1,2,4,8 at 16k)
SLEEP_V2_SUBDIR = "sleep_v2"        # Post-fix 16k Sleep suite (shuffled late_qs, exact N, usage_deflect=False on Sleep-B)
FOLLOWUP_ARMS = ("B", "CB")
FOLLOWUP_STEP_MULT = 2

# Schedule & v2 / scale constants
MAX_LOOP_EMB = 16
WSD_STABLE_FRAC = 0.80
REWARMUP_STEPS = 200
REWARMUP_PEAK_RATIO = 0.70

EXTEND_STEPS = 14000
V2_STEPS = 12000
SCALE_STEPS = 10000
MULTIHOP_STEPS = 10000
LEAK_CHECK_STEPS = 3000

LARGE_D_MODEL = 768
LARGE_N_HEADS = 12
LARGE_N_SLOTS = 2048
LARGE_D_FF = 6144
LARGE_D_FF_CHOC = 5312
LARGE_D_FF_VANILLA_A = 7424
LARGE_D_FF_CHOC_A = 6144
LARGE_IN_LLM_ENTRIES = 512
LARGE_LR = 3.5e-4


def is_sleep_arm(arm: str) -> bool:
    return arm in SLEEP_ARMS


def parse_arm_spec(arm: str, sleep_loops: int | None = None) -> tuple[str, int | None]:
    """Accept either (`Sleep-B`, sleep_loops=4) or shorthand `Sleep-B-N4`."""
    for s_arm in SLEEP_ARMS:
        prefix = f"{s_arm}-N"
        if arm.startswith(prefix) and arm[len(prefix) :].isdigit():
            inferred = int(arm[len(prefix) :])
            eff = sleep_loops if sleep_loops is not None else inferred
            assert eff == inferred, f"conflicting {arm!r} vs --sleep-loops {sleep_loops}"
            return s_arm, eff
    if arm in SLEEP_ARMS:
        return arm, (1 if sleep_loops is None else int(sleep_loops))
    return arm, sleep_loops


def arm_flavor(arm: str) -> str:
    assert arm in ALL_ARMS, f"unknown arm {arm!r}"
    return "chocolate" if (arm in CHOCOLATE_ARMS or arm == "Sleep-CB") else "vanilla"


def base_arm(arm: str) -> str:
    assert arm in ALL_ARMS, f"unknown arm {arm!r}"
    if arm in SLEEP_ARMS:
        return "B"
    return arm[1:] if arm in CHOCOLATE_ARMS else arm


@dataclass
class Locked:
    batch_size: int
    n_steps: int
    trunc_sessions: int
    activation_checkpointing: bool
    steps_per_sec_b: float
    peak_vram_gb: float
    estimated_hours: float
    param_count: int
    steps_per_sec_cb: float = 0.0
    d_ff: int = D_FF
    d_ff_choc: int = D_FF_CHOC
    d_model: int = D_MODEL
    n_slots: int = N_SLOTS


def load_locked() -> Locked | None:
    if not LOCKED_PATH.exists():
        return None
    data = json.loads(LOCKED_PATH.read_text())
    return Locked(**{k: data[k] for k in Locked.__dataclass_fields__ if k in data})


def save_locked(locked: Locked) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    payload = asdict(locked)
    payload["chance"] = CHANCE
    payload["n_attrs"] = N_ATTRS
    LOCKED_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def queue_jobs() -> list[tuple[str, int]]:
    """Seed-0 across Vanilla & Chocolate first for early head-to-head visibility, then seeds 1 and 2."""
    jobs: list[tuple[str, int]] = []
    for seed in SEEDS_AD:
        for base in ("A", "B", "C", "D"):
            jobs.append((base, seed))
            jobs.append((f"C{base}", seed))
        if seed in SEEDS_REF:
            jobs.append(("REF", seed))
            jobs.append(("CREF", seed))
    assert len(jobs) == N_RUNS
    return jobs


def run_dir(
    arm: str,
    seed: int,
    subdir: str | None = None,
    sleep_loops: int | None = None,
) -> Path:
    if is_sleep_arm(arm):
        n = 1 if sleep_loops is None else int(sleep_loops)
        eff_sub = SLEEP_SUBDIR if subdir is None else subdir
        name = f"{arm}_N{n}_seed{seed}"
        return (RUNS / eff_sub / name) if eff_sub else (RUNS / name)
    if subdir:
        return RUNS / subdir / f"{arm}_seed{seed}"
    return RUNS / f"{arm}_seed{seed}"


def sleep_jobs() -> list[tuple[str, int, int, int]]:
    """Optional parked Sleep suite: Sleep-B and Sleep-CB across N=1,2,4,8 and seeds 0,1,2
    at the 16k followup step budget (seed-0 across all variants first, then seeds 1 and 2;
    never prune an N early)."""
    steps = followup_n_steps()
    jobs: list[tuple[str, int, int, int]] = []
    for seed in SEEDS_AD:
        for n_loops in SLEEP_LOOPS:
            for arm in SLEEP_ARMS:
                jobs.append((arm, n_loops, seed, steps))
    return jobs


def followup_n_steps() -> int:
    locked = load_locked()
    base = locked.n_steps if locked else 8000
    return FOLLOWUP_STEP_MULT * int(base)


def followup_jobs() -> list[tuple[str, int]]:
    return [(arm, seed) for seed in SEEDS_AD for arm in FOLLOWUP_ARMS]


def extend_jobs() -> list[tuple[str, int, int]]:
    """Continue the 3 late-grokking 8k checkpoints (CB s1, B s2, C s0) to 14k with WSD re-warmup
    to verify they were choked by Cosine LR decay rather than structurally stuck."""
    return [
        ("CB", 1, EXTEND_STEPS),
        ("B", 2, EXTEND_STEPS),
        ("C", 0, EXTEND_STEPS),
    ]


def v2_jobs() -> list[tuple[str, int, int]]:
    """12k WSD from scratch with v2 (memory-aware prelude write + loop-step embeddings),
    interleaved CB vs B head-to-head plus a fast CD memory-reset leak control."""
    return [
        ("CD", 0, LEAK_CHECK_STEPS),
        ("CB", 0, V2_STEPS),
        ("B", 0, V2_STEPS),
        ("CB", 1, V2_STEPS),
        ("B", 1, V2_STEPS),
        ("CB", 2, V2_STEPS),
        ("B", 2, V2_STEPS),
    ]


def scale_jobs() -> list[tuple[str, int, int]]:
    """Local scaling pilot: ~83.6M model (d_model=768, n_heads=12, n_slots=2048) with v2 + WSD
    ahead of the $200 cloud GPU scaling sweep."""
    return [
        ("CB", 0, SCALE_STEPS),
        ("B", 0, SCALE_STEPS),
    ]


def multihop_jobs() -> list[tuple[str, int, int]]:
    """Cross-session 2-hop composition pilot (E1->E2 in session i, E2->Attr in session j, query E1->Attr in 5..8)
    ahead of the $200 cloud multi-hop & high-capacity sweep."""
    return [
        ("CD", 0, LEAK_CHECK_STEPS),
        ("CB", 0, MULTIHOP_STEPS),
        ("CC", 0, MULTIHOP_STEPS),
        ("B", 0, MULTIHOP_STEPS),
    ]


def cloud_84m_jobs() -> list[tuple[str, int, int]]:
    """83.7M cloud sweep job list (CD leak check at 4k + CB/CC/B across seeds 0..2 at 20k)."""
    jobs: list[tuple[str, int, int]] = [("CD", 0, 4000)]
    for seed in SEEDS_AD:
        for arm in ("CB", "CC", "B"):
            jobs.append((arm, seed, 20000))
    return jobs
