from __future__ import annotations

import torch

from loopmem import config as C
from loopmem.data import _pack, collate, encode_qa, make_episode
from loopmem.model import LoopedMemoryTransformer
from loopmem.tokens import ANSWER, FACT, PAD, QUERY


def shift_for_next_token(
    logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """logits[t] predicts tokens[t+1]. Score the attribute from the ANSWER slot, not from the attribute itself."""
    return logits[:, :-1], tokens[:, 1:], mask[:, 1:]


def permute_query_entities(tokens: torch.Tensor) -> torch.Tensor:
    """Cyclically shift queried entity tokens within each row (`e_q[k] <- e_q[(k+1) % n_q]`).
    Every query now asks about a different presented entity while keeping answers/context intact:
    - True entity-bound recall drops to ~chance (~0.42%).
    - Entity-blind episode-bag / elimination shortcuts score identically to unshuffled `recall_58`."""
    out = tokens.clone()
    b, t = out.shape
    for i in range(b):
        q_pos = (out[i, : max(t - 1, 0)] == QUERY).nonzero(as_tuple=False).flatten()
        if q_pos.numel() >= 2:
            ent_pos = q_pos + 1
            out[i, ent_pos] = out[i, ent_pos.roll(-1, dims=0)]
    return out


@torch.no_grad()
def masked_recall(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[int, int]:
    logits, labels, mask = shift_for_next_token(logits, tokens, mask)
    pred = logits.argmax(dim=-1)
    hits = ((pred == labels) & mask.bool()).sum().item()
    total = mask.sum().item()
    return int(hits), int(total)


def _episode_origin_batches(ep, hops: int) -> dict[int, int]:
    """Map each queried entity to the early fact-batch index (0..3) that taught it."""
    fact_sess: dict[tuple[int, int], int] = {}
    ent_sess: dict[int, int] = {}
    for s in range(C.N_EARLY_SESSIONS):
        toks = ep.sessions[s].tokens.tolist()
        i = 0
        while i + 2 < len(toks):
            if toks[i] == FACT:
                e_tok, y_tok = int(toks[i + 1]), int(toks[i + 2])
                fact_sess[(e_tok, y_tok)] = s
                ent_sess[e_tok] = s
                i += 3
            else:
                i += 1
    if hops == 1:
        return ent_sess
    # For 2-hop chains (e_src -> e_mid -> attr), map e_src to the earlier of its two hops.
    e_to_mid = {x: y for (x, y) in ep.presented if y < 272}
    mid_to_attr = {x: y for (x, y) in ep.presented if y >= 272}
    out: dict[int, int] = {}
    for e_src, attr in ep.facts:
        e_mid = e_to_mid.get(e_src)
        if e_mid is None:
            continue
        s1 = fact_sess.get((e_src, e_mid), 0)
        s2 = fact_sess.get((e_mid, attr), 0)
        out[e_src] = min(s1, s2)
    return out


def _collate_batch1_probe(episodes, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a wake-only probe session asking the 25 Batch-1 facts of each episode."""
    import numpy as np

    sessions = [_pack([encode_qa(e, a) for e, a in ep.presented[: C.FACTS_PER_EARLY_SESSION]]) for ep in episodes]
    max_t = max(len(s.tokens) for s in sessions)
    b = len(sessions)
    tok = np.full((b, max_t), PAD, dtype=np.int64)
    m = np.zeros((b, max_t), dtype=np.float32)
    for i, s in enumerate(sessions):
        tok[i, : len(s.tokens)] = s.tokens
        m[i, : len(s.loss_mask)] = s.loss_mask
    return torch.from_numpy(tok).to(device), torch.from_numpy(m).to(device)


@torch.no_grad()
def evaluate(
    model: LoopedMemoryTransformer,
    split_seed: int,
    n_episodes: int,
    L: int,
    batch_size: int,
    device: torch.device,
    ref: bool,
    hops: int = 1,
    freeze_late_writes: bool = False,
    check_entity_binding: bool = True,
    track_batch_survival: bool = False,
) -> dict:
    model.eval()
    use_amp = device.type == "cuda"
    hits14 = tot14 = 0
    hits58 = tot58 = 0
    hits58_shuf = tot58_shuf = 0
    orig_hits = [0] * C.N_EARLY_SESSIONS
    orig_tot = [0] * C.N_EARLY_SESSIONS
    b1_surv_hits = [0] * C.N_EARLY_SESSIONS
    b1_surv_tot = [0] * C.N_EARLY_SESSIONS
    episode_recall58: list[float] = []
    ids = list(range(n_episodes))
    for start in range(0, n_episodes, batch_size):
        chunk = ids[start : start + batch_size]
        episodes = [make_episode(split_seed, i, ref=ref, hops=hops) for i in chunk]
        origins = [_episode_origin_batches(ep, hops) for ep in episodes]
        probe_tok, probe_mask = (
            _collate_batch1_probe(episodes, device)
            if (track_batch_survival and hops == 1 and model.use_memory)
            else (None, None)
        )
        batch = collate(episodes, device)
        b = len(chunk)
        if model.use_memory:
            assert model.memory is not None
            mk, mv, usage = model.memory.initial_state(b, device)
        else:
            mk = mv = usage = None
        ep_hit = [0] * b
        ep_tot = [0] * b
        for s in range(C.N_SESSIONS):
            if model.reset_each_session and model.use_memory:
                assert model.memory is not None
                mk, mv, usage = model.memory.initial_state(b, device)
                init_k = model.memory.init_k.float().unsqueeze(0).expand_as(mk)
                init_v = model.memory.init_v.float().unsqueeze(0).expand_as(mv)
                assert torch.allclose(mk, init_k)
                assert torch.allclose(mv, init_v)
            is_late = s >= C.N_EARLY_SESSIONS
            if is_late and check_entity_binding:
                tok_shuf = permute_query_entities(batch.tokens[s])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    lg_shuf, _, _, _ = model.session(tok_shuf, mk, mv, usage, L, write=False)
                hs, ts = masked_recall(lg_shuf, batch.tokens[s], batch.loss_mask[s])
                hits58_shuf += hs
                tot58_shuf += ts
            # Never write teacher-forced late-session answers on Sleep arms, frozen-write runs,
            # or 2-hop episodes (where S7-S8 re-query chains from S5-S6 to reach 25 questions/session).
            do_write = not (is_late and (freeze_late_writes or model.sleep_mode or hops == 2) and not ref)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, mk, mv, usage = model.session(batch.tokens[s], mk, mv, usage, L, write=do_write)
            h, t = masked_recall(logits, batch.tokens[s], batch.loss_mask[s])
            if not is_late:
                hits14 += h
                tot14 += t
                if probe_tok is not None and probe_mask is not None:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        p_logits, _, _, _ = model.session(probe_tok, mk, mv, usage, L, write=False)
                    ph, pt = masked_recall(p_logits, probe_tok, probe_mask)
                    b1_surv_hits[s] += ph
                    b1_surv_tot[s] += pt
            else:
                hits58 += h
                tot58 += t
                sl, lab, sm = shift_for_next_token(logits, batch.tokens[s], batch.loss_mask[s])
                pred = sl.argmax(dim=-1)
                tok_cpu = batch.tokens[s].detach().cpu()
                pred_cpu = pred.detach().cpu()
                lab_cpu = lab.detach().cpu()
                sm_cpu = sm.detach().cpu().bool()
                for i in range(b):
                    m = sm_cpu[i]
                    ep_tot[i] += int(m.sum().item())
                    ep_hit[i] += int(((pred_cpu[i] == lab_cpu[i]) & m).sum().item())
                    ans_positions = m.nonzero(as_tuple=False).flatten().tolist()
                    for pos in ans_positions:
                        assert int(tok_cpu[i, pos].item()) == ANSWER
                        q_ent = int(tok_cpu[i, pos - 1].item())
                        ob = origins[i].get(q_ent)
                        if ob is not None and 0 <= ob < C.N_EARLY_SESSIONS:
                            orig_tot[ob] += 1
                            orig_hits[ob] += int(pred_cpu[i, pos].item() == lab_cpu[i, pos].item())
        for i in range(b):
            episode_recall58.append(ep_hit[i] / max(ep_tot[i], 1))
    r58 = hits58 / max(tot58, 1)
    r58_shuf = (hits58_shuf / max(tot58_shuf, 1)) if check_entity_binding else None
    origin_recall = [orig_hits[k] / max(orig_tot[k], 1) for k in range(C.N_EARLY_SESSIONS)]
    old_tot = sum(orig_tot[:-1])
    old_facts_recall = (sum(orig_hits[:-1]) / old_tot) if old_tot > 0 else None
    b1_survival = (
        [b1_surv_hits[k] / max(b1_surv_tot[k], 1) for k in range(C.N_EARLY_SESSIONS)]
        if (track_batch_survival and hops == 1 and model.use_memory)
        else None
    )
    return {
        "recall_14": hits14 / max(tot14, 1),
        "recall_58": r58,
        "recall_58_shuf": r58_shuf,
        "recall_58_bound": (r58 - r58_shuf) if r58_shuf is not None else None,
        "old_facts_recall_58": old_facts_recall,
        "origin_batch_recall_58": origin_recall,
        "batch1_survival_by_batch": b1_survival,
        "n_14": tot14,
        "n_58": tot58,
        "episode_recall_58": episode_recall58,
    }
