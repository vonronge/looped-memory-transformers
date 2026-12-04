from __future__ import annotations

from loopmem import config as C


def layer_passes_per_token(arm: str, L: int) -> int:
    if C.is_sleep_arm(arm):
        # Wake phase always executes ONE pass of core (2 prelude + 2 core + 2 coda = 6).
        return C.N_PRELUDE + C.N_CORE + C.N_CODA
    if C.base_arm(arm) == "C":
        return C.N_PRELUDE + C.N_CORE + C.N_CODA
    return C.N_PRELUDE + C.N_CORE * L + C.N_CODA


def sleep_fact_layer_passes_per_token(sleep_loops: int) -> int:
    """Fact-bearing session passes for Sleep arms: 2 prelude + 2*(1 + N) core + 2 coda."""
    return C.N_PRELUDE + C.N_CORE * (1 + max(int(sleep_loops), 1)) + C.N_CODA


def mem_reads_per_token(arm: str, L: int) -> int:
    if C.is_sleep_arm(arm):
        # Wake phase performs 1 memory read; during sleep over a fact batch, N reads + N writes run.
        return 1
    base = C.base_arm(arm)
    if base == "A":
        return 0
    if base == "C":
        return 4
    return L


def default_d_ff_for_arm(
    arm: str,
    d_ff_override: int | None = None,
    d_model: int = C.D_MODEL,
) -> int:
    if d_ff_override is not None:
        return d_ff_override
    flavor = C.arm_flavor(arm)
    base = C.base_arm(arm)
    if d_model == C.LARGE_D_MODEL:
        if flavor == "vanilla":
            return C.LARGE_D_FF_VANILLA_A if base == "A" else C.LARGE_D_FF
        return C.LARGE_D_FF_CHOC_A if base == "A" else C.LARGE_D_FF_CHOC
    scale = d_model / C.D_MODEL
    if flavor == "vanilla":
        raw = C.D_FF_VANILLA_A if base == "A" else C.D_FF
    else:
        raw = C.D_FF_CHOC_A if base == "A" else C.D_FF_CHOC
    return int(round(raw * scale / 64.0)) * 64


def flops_per_token(
    arm: str,
    L: int,
    seq_len: int,
    d: int = C.D_MODEL,
    d_ff: int | None = None,
    slots: int = C.N_SLOTS,
    in_llm_entries: int | None = None,
) -> int:
    """Approximate multiply-adds per token for one session forward."""
    base = C.base_arm(arm)
    flavor = C.arm_flavor(arm)
    eff_dff = default_d_ff_for_arm(arm, d_ff, d_model=d)
    eff_entries = in_llm_entries if in_llm_entries is not None else (
        C.LARGE_IN_LLM_ENTRIES if d >= C.LARGE_D_MODEL else C.IN_LLM_ENTRIES
    )
    n_layers = layer_passes_per_token(arm, L)
    # short_conv: 6 d; qkv+o: 8 d^2; mlp: 4 d eff_dff; attn scores/av: 4 T d
    layer = 6 * d + 8 * d * d + 4 * d * eff_dff + 4 * seq_len * d
    if flavor == "chocolate":
        # In-LLM sparse associative table: q_proj + out_proj (4 d^2) + bmm over N_entries (4 * N_entries * d)
        layer += 4 * d * d + 4 * eff_entries * d
    mem_r = mem_reads_per_token(arm, L)
    if flavor == "chocolate":
        # Multi-head sparse table: conv_q + read_out (8 d^2) + H sub-tables of (slots/H) x (d/H) = 4 * (slots/H) * d
        slots_per_head = max(slots // C.MEM_HEADS, 1)
        read = mem_r * (8 * d * d + 4 * slots_per_head * d)
    else:
        read = mem_r * (8 * d * d + 4 * slots * d)
    write = 0
    if base != "A":
        if flavor == "chocolate":
            slots_per_head = max(slots // C.MEM_HEADS, 1)
            write = (12 * d * d + 4 * slots_per_head * d) // max(seq_len, 1)
        else:
            write = (12 * d * d + 4 * slots * d) // max(seq_len, 1)
    if C.is_sleep_arm(arm):
        n_sleep = max(int(L), 1)
        # Average per-session FLOPs across 4 fact+sleep sessions and 4 wake-only recall sessions:
        wake_ops = (C.N_PRELUDE + C.N_CORE + C.N_CODA) * layer + (read // max(mem_r, 1))
        one_write = write
        sleep_extra_reads = n_sleep * (read // max(mem_r, 1))
        sleep_extra_layers = n_sleep * C.N_CORE * layer
        fact_ops = wake_ops + sleep_extra_reads + sleep_extra_layers + n_sleep * one_write
        return int((fact_ops + wake_ops) // 2)
    return int(n_layers * layer + read + write)


def compute_row(
    arm: str,
    L: int = C.L_TEST,
    seq_len: int = 180,
    d: int = C.D_MODEL,
    d_ff: int | None = None,
    slots: int = C.N_SLOTS,
) -> dict:
    if C.is_sleep_arm(arm):
        n_sleep = max(int(L), 1)
        return {
            "arm": arm,
            "flavor": C.arm_flavor(arm),
            "L_wake": 1,
            "sleep_loops": n_sleep,
            "d_model": d,
            "n_slots": slots,
            "layer_passes_per_token": layer_passes_per_token(arm, 1),
            "fact_session_layer_passes_per_token": sleep_fact_layer_passes_per_token(n_sleep),
            "mem_reads_per_token": 1,
            "sleep_writes_per_fact_session": n_sleep,
            "flops_per_token_approx": flops_per_token(arm, n_sleep, seq_len, d=d, d_ff=d_ff, slots=slots),
        }
    base = C.base_arm(arm)
    L_eff = L if base != "C" else 1
    return {
        "arm": arm,
        "flavor": C.arm_flavor(arm),
        "L_test": L_eff,
        "d_model": d,
        "n_slots": slots,
        "layer_passes_per_token": layer_passes_per_token(arm, L_eff),
        "mem_reads_per_token": mem_reads_per_token(arm, L),
        "flops_per_token_approx": flops_per_token(arm, L_eff, seq_len, d=d, d_ff=d_ff, slots=slots),
    }
