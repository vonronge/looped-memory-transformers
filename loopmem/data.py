from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from loopmem import config as C
from loopmem.rng import episode_rng
from loopmem.tokens import ANSWER, ATTR_START, BOS, ENTITY_START, EOS, FACT, PAD, QUERY


@dataclass
class Session:
    tokens: np.ndarray
    loss_mask: np.ndarray


@dataclass
class Episode:
    facts: list[tuple[int, int]]
    presented: list[tuple[int, int]]
    sessions: list[Session]


@dataclass
class Batch:
    tokens: list[torch.Tensor]
    loss_mask: list[torch.Tensor]


def entity_token(i: int) -> int:
    return ENTITY_START + int(i)


def attr_token(i: int) -> int:
    return ATTR_START + int(i)


def encode_fact(entity: int, attr: int) -> list[int]:
    return [FACT, entity, attr]


def encode_qa(entity: int, attr: int) -> list[int]:
    return [QUERY, entity, ANSWER, attr]


def _pack(parts: list[list[int]]) -> Session:
    toks = [BOS]
    mask = [0]
    for part in parts:
        toks.extend(part)
        if part[0] == QUERY:
            # loss only on the attribute after ANSWER
            mask.extend([0, 0, 0, 1])
        else:
            mask.extend([0] * len(part))
    toks.append(EOS)
    mask.append(0)
    return Session(
        tokens=np.asarray(toks, dtype=np.int64),
        loss_mask=np.asarray(mask, dtype=np.float32),
    )


def make_world(rng: np.random.Generator) -> list[tuple[int, int]]:
    ents = rng.choice(C.N_ENTITIES, size=C.N_FACTS, replace=False)
    attrs = rng.integers(0, C.N_ATTRS, size=C.N_FACTS)
    facts = [(entity_token(e), attr_token(a)) for e, a in zip(ents, attrs)]
    rng.shuffle(facts)
    return facts


def make_multihop2_episode(
    split_seed: int,
    episode_id: int,
    ref: bool = False,
    aux_1hop: bool = False,
) -> Episode:
    """Cross-session 2-hop composition episode:
    - 50 disjoint chains (e_src -> e_mid) and (e_mid -> attr), 100 facts total (25/early session).
    - Every chain places Hop-1 and Hop-2 in strictly different early sessions (half forward in time,
      half reverse in time), so within-session attention can never shortcut the 2-hop join.
    - Early sessions 1..4 test direct 1-hop in-context recall of that session's 25 facts.
    - Late fact-free sessions 5..8 ask 25 shuffled questions per session (100 total: two independent
      random permutations of the 50 chains partitioned across (S5, S6) and (S7, S8), with zero
      within-session repeats; chance = 1/240).
    - When `aux_1hop=True` (training curriculum only; never set on val/test), the 50 disjoint chains
      are partitioned into 30 pure 2-hop queries (e_src -> attr), 10 Hop-1 queries (e_src -> e_mid),
      and 10 Hop-2 queries (e_mid -> attr) so permanent memory gets direct first-order gradient signal
      to store both hops keyed by entity without leaking any 2-hop chain's intermediate entity."""
    rng = episode_rng(split_seed, episode_id)
    n_chains = (C.N_EARLY_SESSIONS * C.FACTS_PER_EARLY_SESSION) // 2  # 50 chains = 100 facts
    ents = rng.choice(C.N_ENTITIES, size=2 * n_chains, replace=False)
    e_srcs = [entity_token(e) for e in ents[:n_chains]]
    e_mids = [entity_token(e) for e in ents[n_chains:]]
    attrs = [attr_token(a) for a in rng.integers(0, C.N_ATTRS, size=n_chains)]

    perm = rng.permutation(C.N_EARLY_SESSIONS)
    # Schedule (s_hop1, s_hop2) with s_hop1 != s_hop2 and exact 25 facts in each of the 4 early sessions:
    pairs_sched: list[tuple[int, int]] = []
    for k in range(4):
        pairs_sched.extend([(int(perm[k]), int(perm[(k + 1) % 4]))] * 6)
        pairs_sched.extend([(int(perm[k]), int(perm[(k + 3) % 4]))] * 6)
    pairs_sched.append((int(perm[0]), int(perm[1])))
    pairs_sched.append((int(perm[2]), int(perm[3])))
    assert len(pairs_sched) == n_chains
    rng.shuffle(pairs_sched)

    early_facts: list[list[tuple[int, int]]] = [[] for _ in range(C.N_EARLY_SESSIONS)]
    chains: list[tuple[int, int]] = []
    presented: list[tuple[int, int]] = []
    for i in range(n_chains):
        s1, s2 = pairs_sched[i]
        f1 = (e_srcs[i], e_mids[i])
        f2 = (e_mids[i], attrs[i])
        early_facts[s1].append(f1)
        early_facts[s2].append(f2)
        presented.extend([f1, f2])
        chains.append((e_srcs[i], attrs[i]))

    for s in range(C.N_EARLY_SESSIONS):
        assert len(early_facts[s]) == C.FACTS_PER_EARLY_SESSION
        rng.shuffle(early_facts[s])

    if aux_1hop:
        c_order = rng.permutation(n_chains)
        q_chains = []
        for idx, c_i in enumerate(c_order):
            c = int(c_i)
            if idx < 30:
                q_chains.append((e_srcs[c], attrs[c]))
            elif idx < 40:
                q_chains.append((e_srcs[c], e_mids[c]))
            else:
                q_chains.append((e_mids[c], attrs[c]))
    else:
        q_chains = chains.copy()
    assert len(q_chains) == n_chains == 2 * C.QUESTIONS_PER_LATE_SESSION
    # Deal two independent random permutations of the 50 disjoint queries into (S5, S6) and (S7, S8)
    # so every late session asks the full 25 distinct questions (100 total) with shuffled slot order.
    p1 = q_chains.copy()
    p2 = q_chains.copy()
    rng.shuffle(p1)
    rng.shuffle(p2)
    late_qs: list[list[tuple[int, int]]] = [
        p1[: C.QUESTIONS_PER_LATE_SESSION],
        p1[C.QUESTIONS_PER_LATE_SESSION :],
        p2[: C.QUESTIONS_PER_LATE_SESSION],
        p2[C.QUESTIONS_PER_LATE_SESSION :],
    ]
    for s in range(C.N_LATE_SESSIONS):
        assert len(late_qs[s]) == C.QUESTIONS_PER_LATE_SESSION
        rng.shuffle(late_qs[s])

    sessions: list[Session] = []
    for s in range(C.N_EARLY_SESSIONS):
        q_order = early_facts[s].copy()
        rng.shuffle(q_order)
        parts = [encode_fact(x, y) for x, y in early_facts[s]]
        parts += [encode_qa(x, y) for x, y in q_order[: C.QUESTIONS_PER_EARLY_SESSION]]
        sessions.append(_pack(parts))
    for s in range(C.N_LATE_SESSIONS):
        parts = []
        if ref:
            for es in range(C.N_EARLY_SESSIONS):
                parts += [encode_fact(x, y) for x, y in early_facts[es]]
        parts += [encode_qa(e, a) for e, a in late_qs[s]]
        sessions.append(_pack(parts))
    assert len(sessions) == C.N_SESSIONS
    return Episode(facts=chains, presented=presented, sessions=sessions)


def make_episode(
    split_seed: int,
    episode_id: int,
    ref: bool = False,
    hops: int = 1,
    aux_1hop: bool = False,
) -> Episode:
    if hops == 2:
        return make_multihop2_episode(split_seed, episode_id, ref=ref, aux_1hop=aux_1hop)
    assert hops == 1, f"unsupported hops={hops}"
    rng = episode_rng(split_seed, episode_id)
    facts = make_world(rng)
    n_presented = C.N_EARLY_SESSIONS * C.FACTS_PER_EARLY_SESSION
    assert len(facts) == n_presented, f"N_FACTS ({len(facts)}) must equal presented facts ({n_presented})"
    presented = list(facts)
    early_facts = [
        presented[i * C.FACTS_PER_EARLY_SESSION : (i + 1) * C.FACTS_PER_EARLY_SESSION]
        for i in range(C.N_EARLY_SESSIONS)
    ]
    q_pool = presented.copy()
    rng.shuffle(q_pool)
    late_qs: list[list[tuple[int, int]]] = [[] for _ in range(C.N_LATE_SESSIONS)]
    for i, fa in enumerate(q_pool):
        late_qs[i % C.N_LATE_SESSIONS].append(fa)
    for s in range(C.N_LATE_SESSIONS):
        rng.shuffle(late_qs[s])

    sessions: list[Session] = []
    for s in range(C.N_EARLY_SESSIONS):
        q_order = early_facts[s].copy()
        rng.shuffle(q_order)
        parts = [encode_fact(e, a) for e, a in early_facts[s]]
        parts += [encode_qa(e, a) for e, a in q_order[: C.QUESTIONS_PER_EARLY_SESSION]]
        sessions.append(_pack(parts))
    for s in range(C.N_LATE_SESSIONS):
        parts: list[list[int]] = []
        if ref:
            parts += [encode_fact(e, a) for e, a in presented]
        parts += [encode_qa(e, a) for e, a in late_qs[s]]
        sessions.append(_pack(parts))
    assert len(sessions) == C.N_SESSIONS
    return Episode(facts=facts, presented=presented, sessions=sessions)


def make_batch(
    split_seed: int,
    start_id: int,
    batch_size: int,
    ref: bool,
    device: torch.device,
    hops: int = 1,
    aux_1hop: bool = False,
) -> Batch:
    episodes = [
        make_episode(split_seed, start_id + i, ref=ref, hops=hops, aux_1hop=aux_1hop)
        for i in range(batch_size)
    ]
    return collate(episodes, device)


def collate(episodes: list[Episode], device: torch.device) -> Batch:
    tokens_out: list[torch.Tensor] = []
    mask_out: list[torch.Tensor] = []
    for s in range(C.N_SESSIONS):
        seqs = [ep.sessions[s].tokens for ep in episodes]
        masks = [ep.sessions[s].loss_mask for ep in episodes]
        max_t = max(len(t) for t in seqs)
        b = len(episodes)
        tok = np.full((b, max_t), PAD, dtype=np.int64)
        m = np.zeros((b, max_t), dtype=np.float32)
        for i, (t, mm) in enumerate(zip(seqs, masks)):
            tok[i, : len(t)] = t
            m[i, : len(mm)] = mm
        tokens_out.append(torch.from_numpy(tok).to(device))
        mask_out.append(torch.from_numpy(m).to(device))
    return Batch(tokens=tokens_out, loss_mask=mask_out)


def assert_no_pair_repeats_above_chance(n_episodes: int = 80, split_seed: int = C.TRAIN_GEN_SEED) -> dict:
    """(entity, attribute) pairs must not recur across episodes more often than chance."""
    from collections import Counter

    counts: Counter[tuple[int, int]] = Counter()
    for i in range(n_episodes):
        ep = make_episode(split_seed, i, ref=False)
        ents = [e for e, _ in ep.facts]
        assert len(set(ents)) == C.N_FACTS
        for pair in ep.facts:
            counts[pair] += 1

    p = (C.N_FACTS / C.N_ENTITIES) * (1.0 / C.N_ATTRS)
    universe = C.N_ENTITIES * C.N_ATTRS
    expected_unique = universe * (1.0 - (1.0 - p) ** n_episodes)
    expected_multi = universe * (
        1.0
        - (1.0 - p) ** n_episodes
        - n_episodes * p * (1.0 - p) ** (n_episodes - 1)
    )
    n_unique = len(counts)
    n_multi = sum(1 for v in counts.values() if v >= 2)
    max_count = max(counts.values()) if counts else 0

    # Mean unique should track chance; repeats must not explode above chance.
    rel = abs(n_unique - expected_unique) / max(expected_unique, 1.0)
    assert rel < 0.25, f"unique pairs {n_unique} vs chance {expected_unique:.1f}"
    assert n_multi <= expected_multi * 4 + 20, (
        f"repeated pairs {n_multi} vs chance {expected_multi:.1f} (max count {max_count})"
    )
    return {
        "n_episodes": n_episodes,
        "p_pair": p,
        "n_unique": n_unique,
        "expected_unique": expected_unique,
        "n_multi": n_multi,
        "expected_multi": expected_multi,
        "max_count": max_count,
        "chance_recall": C.CHANCE,
    }
