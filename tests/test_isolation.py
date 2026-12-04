import unittest

import torch
import torch.nn.functional as F

from loopmem.eval import shift_for_next_token
from loopmem.flops import mem_reads_per_token
from loopmem.model import CausalAttention, build_model, causal_conv3
from loopmem.tokens import ANSWER, PAD


def _tok(n=20):
    return torch.randint(1, 100, (2, n))


class TestIsolation(unittest.TestCase):
    def test_session_clears_kv_loop_conv_and_positions(self):
        for arm in ("B", "CB"):
            model = build_model(arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            mk, mv, us = model.memory.initial_state(2, torch.device("cpu"))
            logits, mk2, mv2, us2 = model.session(_tok(), mk, mv, us, L=2)
            self.assertEqual(logits.shape[-1], 512)
            model.assert_session_cleared()
            self.assertEqual(model.last_aux.pos0, 0)
            self.assertIsNone(model._kv_cache)
            self.assertIsNone(model._conv_state)
            self.assertEqual(model._position_offset, 0)
            self.assertFalse(torch.allclose(mv2, mv))

    def test_arm_d_and_cd_reset_to_learned_initial_memory(self):
        for arm in ("D", "CD"):
            model = build_model(arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            mk, mv, us = model.memory.initial_state(2, torch.device("cpu"))
            _, mk2, mv2, us2 = model.session(_tok(), mk, mv, us, L=2)
            self.assertFalse(torch.allclose(mv2, model.memory.init_v.float().unsqueeze(0).expand_as(mv2)))
            mk3, mv3, us3 = model.memory.initial_state(2, torch.device("cpu"))
            self.assertTrue(torch.allclose(mk3, model.memory.init_k.float().unsqueeze(0).expand_as(mk3)))
            self.assertTrue(torch.allclose(mv3, model.memory.init_v.float().unsqueeze(0).expand_as(mv3)))
            self.assertTrue(torch.all(us3 == 0))
            self.assertTrue(model.reset_each_session)

    def test_b_and_c_same_memory_reads_at_test_L(self):
        for b_arm, c_arm in (("B", "C"), ("CB", "CC")):
            self.assertEqual(mem_reads_per_token(b_arm, 4), 4)
            self.assertEqual(mem_reads_per_token(c_arm, 4), 4)
            tok = _tok()
            b = build_model(b_arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            c = build_model(c_arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            mk, mv, us = b.memory.initial_state(2, tok.device)
            b.session(tok, mk, mv, us, L=4)
            mk, mv, us = c.memory.initial_state(2, tok.device)
            c.session(tok, mk, mv, us, L=4)
            self.assertEqual(b.last_aux.mem_reads, c.last_aux.mem_reads)
            self.assertEqual(b.last_aux.mem_reads, 4)
            self.assertGreater(b.last_aux.layer_passes, c.last_aux.layer_passes)

    def test_attention_mask_matches_is_causal(self):
        torch.manual_seed(0)
        attn = CausalAttention(d=32, n_heads=4)
        x = torch.randn(2, 6, 32)
        no_pad = torch.zeros(2, 6, dtype=torch.bool)
        pos = torch.arange(6)
        b, t, d = x.shape
        x_shifted = x + causal_conv3(attn.short_conv, x, no_pad)
        qkv = attn.qkv(x_shifted).view(b, t, 3, 4, 8).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = attn.rope(q, k, pos)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        proj_ref = attn.proj(ref.transpose(1, 2).contiguous().view(b, t, d))
        out = attn(x, no_pad, pos)
        self.assertTrue(torch.allclose(out, proj_ref, atol=1e-5, rtol=1e-4))
        # Also verify additive mask path (when PAD is present at last position) matches causal prefix!
        with_pad = torch.zeros(2, 6, dtype=torch.bool)
        with_pad[:, 5] = True
        out_pad = attn(x, with_pad, pos)
        self.assertTrue(torch.allclose(out_pad[:, :5], out[:, :5], atol=1e-5, rtol=1e-4))

    def test_strict_causality_no_future_token_leak_all_flavors(self):
        """Mutating future tokens t > cut must change logits[:, :cut+1] by ZERO on both Vanilla & Chocolate."""
        torch.manual_seed(7)
        cut = 8
        tok1 = torch.randint(1, 200, (2, 16))
        tok2 = tok1.clone()
        tok2[:, cut + 1 :] = torch.randint(201, 400, (2, 16 - cut - 1))
        for arm in ("A", "B", "CA", "CB"):
            model = build_model(arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            model.eval()
            mk, mv, us = model.memory.initial_state(2, tok1.device) if model.use_memory else (None, None, None)
            with torch.no_grad():
                lg1, _, _, _ = model.session(tok1, mk, mv, us, L=3)
                lg2, _, _, _ = model.session(tok2, mk, mv, us, L=3)
            self.assertTrue(
                torch.allclose(lg1[:, : cut + 1], lg2[:, : cut + 1], atol=1e-5, rtol=1e-4),
                f"future token leaked into prefix on arm {arm}",
            )

    def test_pad_tokens_do_not_write_to_memory(self):
        tok = torch.randint(1, 100, (2, 10))
        tok_padded = F.pad(tok, (0, 6), value=PAD)
        for arm in ("B", "CB"):
            model = build_model(arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            model.eval()
            mk, mv, us = model.memory.initial_state(2, tok.device)
            with torch.no_grad():
                _, _, mv1, us1 = model.session(tok, mk, mv, us, L=2)
                _, _, mv2, us2 = model.session(tok_padded, mk, mv, us, L=2)
            self.assertTrue(torch.allclose(mv1, mv2, atol=1e-5, rtol=1e-4))
            self.assertTrue(torch.allclose(us1, us2, atol=1e-5, rtol=1e-4))

    def test_loss_scores_next_token_not_current(self):
        logits = torch.zeros(1, 5, 10)
        tokens = torch.tensor([[1, 4, 16, ANSWER, 426]])
        mask = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]])
        lg, lab, m = shift_for_next_token(logits, tokens, mask)
        self.assertEqual(int(m.sum().item()), 1)
        scored_at = int(m[0].argmax().item())
        self.assertEqual(int(tokens[0, scored_at].item()), ANSWER)
        self.assertEqual(int(lab[0, scored_at].item()), 426)

    def test_arm_a_and_ca_do_not_read_memory(self):
        for arm in ("A", "CA"):
            model = build_model(arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            self.assertIsNone(model.memory)
            logits, mk, mv, us = model.session(_tok(), None, None, None, L=3)
            self.assertIsNone(mk)
            self.assertEqual(model.last_aux.mem_reads, 0)
            self.assertEqual(logits.shape[0], 2)

    def test_v2_causality_pad_isolation_and_read_count(self):
        torch.manual_seed(11)
        cut = 7
        tok1 = torch.randint(1, 200, (2, 14))
        tok2 = tok1.clone()
        tok2[:, cut + 1 :] = torch.randint(201, 400, (2, 14 - cut - 1))
        tok_padded = F.pad(tok1, (0, 5), value=PAD)

        for arm in ("A", "B", "CA", "CB", "CD"):
            model = build_model(
                arm,
                d_model=64,
                n_heads=4,
                d_ff=128,
                n_slots=16,
                mem_aware_write=True,
                loop_step_emb=True,
            )
            model.eval()
            for L in (1, 2, 4, 6):
                mk, mv, us = model.memory.initial_state(2, tok1.device) if model.use_memory else (None, None, None)
                with torch.no_grad():
                    lg1, _, mv1, us1 = model.session(tok1, mk, mv, us, L=L)
                    lg2, _, _, _ = model.session(tok2, mk, mv, us, L=L)
                    _, _, mv_pad, us_pad = model.session(tok_padded, mk, mv, us, L=L)
                expected_reads = 0 if arm in ("A", "CA") else L
                self.assertEqual(model.last_aux.mem_reads, expected_reads)
                self.assertEqual(model.last_aux.layer_passes, 4 + 2 * L)
                self.assertTrue(
                    torch.allclose(lg1[:, : cut + 1], lg2[:, : cut + 1], atol=1e-5, rtol=1e-4),
                    f"v2 future token leaked on {arm} L={L}",
                )
                if model.use_memory:
                    self.assertTrue(torch.allclose(mv1, mv_pad, atol=1e-5, rtol=1e-4))
                    self.assertTrue(torch.allclose(us1, us_pad, atol=1e-5, rtol=1e-4))

    def test_multihop2_strict_cross_session_separation(self):
        from loopmem.data import make_episode
        from loopmem.tokens import FACT, QUERY

        for ep_id in range(20):
            ep = make_episode(10001, ep_id, ref=False, hops=2)
            # Map each presented fact to which early session(s) contained it
            fact_sess = {}
            for s in range(4):
                toks = ep.sessions[s].tokens.tolist()
                n_f = 0
                i = 0
                while i < len(toks):
                    if toks[i] == FACT:
                        fact_sess[(toks[i + 1], toks[i + 2])] = s
                        n_f += 1
                        i += 3
                    else:
                        i += 1
                self.assertEqual(n_f, 25)
            # Verify every 2-hop chain (e_src, attr) has its two hops in DIFFERENT early sessions
            e_to_mid = {x: y for (x, y) in ep.presented if y < 272}
            mid_to_attr = {x: y for (x, y) in ep.presented if y >= 272}
            self.assertEqual(len(ep.facts), 50)
            for e_src, attr in ep.facts:
                e_mid = e_to_mid[e_src]
                self.assertEqual(mid_to_attr[e_mid], attr)
                self.assertNotEqual(fact_sess[(e_src, e_mid)], fact_sess[(e_mid, attr)])
            # Late sessions 5..8 must contain zero FACT tokens when ref=False and ask 25 questions each.
            late_q = 0
            for s in range(4, 8):
                toks = ep.sessions[s].tokens.tolist()
                self.assertNotIn(FACT, toks)
                self.assertEqual(toks.count(QUERY), 25)
                late_q += toks.count(QUERY)
            self.assertEqual(late_q, 100)

    def test_no_usage_deflect_checkpoint_compat_and_invariance(self):
        m_old = build_model("B", d_model=64, n_heads=4, d_ff=128, n_slots=16, usage_deflect=True)
        m_new = build_model("B", d_model=64, n_heads=4, d_ff=128, n_slots=16, usage_deflect=False)
        self.assertEqual(set(m_old.state_dict().keys()), set(m_new.state_dict().keys()))
        m_new.load_state_dict(m_old.state_dict(), strict=True)
        m_new.eval()
        tok = _tok(12)
        mk, mv, us0 = m_new.memory.initial_state(2, tok.device)
        us_big = torch.full_like(us0, 500.0)
        with torch.no_grad():
            _, _, mv_a, _ = m_new.session(tok, mk, mv, us0, L=2, write=True)
            _, _, mv_b, _ = m_new.session(tok, mk, mv, us_big, L=2, write=True)
        self.assertTrue(torch.allclose(mv_a, mv_b, atol=1e-6, rtol=1e-5))

    def test_freeze_late_writes_and_entity_shuffle_and_ckpt_grad(self):
        from loopmem.data import make_episode, collate
        from loopmem.eval import evaluate, permute_query_entities
        from loopmem.tokens import ANSWER, FACT, QUERY

        ep = make_episode(10003, 0, ref=True, hops=2)
        batch = collate([ep, make_episode(10003, 1, ref=True, hops=2)], torch.device("cpu"))
        tok = batch.tokens[4]
        shuf = permute_query_entities(tok)
        for b_i in range(2):
            q_pos = (tok[b_i] == QUERY).nonzero(as_tuple=False).flatten()
            self.assertGreaterEqual(q_pos.numel(), 12)
            # Every queried entity changed, while FACT, QUERY, ANSWER, and target tokens stayed identical.
            self.assertTrue(torch.all(shuf[b_i, q_pos + 1] != tok[b_i, q_pos + 1]))
            non_q_ent = torch.ones_like(tok[b_i], dtype=torch.bool)
            non_q_ent[q_pos + 1] = False
            self.assertTrue(torch.equal(shuf[b_i, non_q_ent], tok[b_i, non_q_ent]))
            self.assertEqual(int((shuf[b_i] == FACT).sum()), int((tok[b_i] == FACT).sum()))
            self.assertEqual(int((shuf[b_i] == ANSWER).sum()), int((tok[b_i] == ANSWER).sum()))

        for arm in ("B", "CB"):
            model = build_model(
                arm,
                d_model=64,
                n_heads=4,
                d_ff=128,
                n_slots=16,
                mem_aware_write=True,
                loop_step_emb=True,
                usage_deflect=False,
            )
            mk, mv, us = model.memory.initial_state(2, torch.device("cpu"))
            # write=False must leave memory state completely unchanged while still propagating gradients to mk/mv
            mk_req = mk.detach().requires_grad_(True)
            mv_req = mv.detach().requires_grad_(True)
            logits = torch.utils.checkpoint.checkpoint(
                lambda t_, k_, v_, u_: model.session(t_, k_, v_, u_, L=2, write=False)[0],
                batch.tokens[5],
                mk_req,
                mv_req,
                us,
                use_reentrant=False,
            )
            logits.sum().backward()
            self.assertIsNotNone(mv_req.grad)
            self.assertGreater(float(mv_req.grad.abs().sum().item()), 0.0)
            with torch.no_grad():
                _, mk2, mv2, us2 = model.session(batch.tokens[5], mk, mv, us, L=2, write=False)
            self.assertTrue(torch.equal(mk2, mk))
            self.assertTrue(torch.equal(mv2, mv))
            self.assertTrue(torch.equal(us2, us))
            res = evaluate(
                model,
                10003,
                4,
                L=2,
                batch_size=2,
                device=torch.device("cpu"),
                ref=False,
                hops=2,
                freeze_late_writes=True,
            )
            self.assertIsNotNone(res["recall_58_shuf"])
            self.assertIsNotNone(res["recall_58_bound"])

    def test_per_run_flock_blocks_duplicate_train_and_curves_dedup(self):
        import fcntl
        import shutil
        from pathlib import Path
        from loopmem import config as C
        from loopmem.curves import _parse_log
        from loopmem.train import train_arm

        sub = "_test_flock_tmp"
        run_dir = C.RUNS / sub / "A_seed0"
        run_dir.mkdir(parents=True, exist_ok=True)
        fh = (run_dir / "train.lock").open("w")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(SystemExit):
                train_arm(
                    "A",
                    0,
                    n_steps=1,
                    batch_size=2,
                    device=torch.device("cpu"),
                    skip_val=True,
                    subdir=sub,
                )
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()
            shutil.rmtree(C.RUNS / sub, ignore_errors=True)

        cb_log = Path(C.RUNS / "multihop_pilot" / "CB_seed0" / "train.log")
        if cb_log.exists():
            parsed = _parse_log(cb_log)
            steps = [p["step"] for p in parsed["recall_58"]]
            self.assertEqual(steps, sorted(set(steps)))

    def test_sleep_arms_preserve_existing_arms_and_match_b_cb_params(self):
        from loopmem import config as C
        from loopmem.flops import sleep_fact_layer_passes_per_token
        from loopmem.model import count_params
        from loopmem.queue import build_sleep_plan

        self.assertEqual(C.ARMS, ("A", "B", "C", "D", "REF", "CA", "CB", "CC", "CD", "CREF"))
        self.assertEqual(len(C.queue_jobs()), 26)
        self.assertEqual(len(C.sleep_jobs()), 24)
        for base_a, sleep_a in (("B", "Sleep-B"), ("CB", "Sleep-CB")):
            mb = build_model(base_a, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            ms = build_model(sleep_a, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            self.assertEqual(count_params(mb), count_params(ms))
            self.assertEqual(set(mb.state_dict().keys()), set(ms.state_dict().keys()))
        # Sleep-B must disable write-only usage deflection by default (prevents read/write slot drift across sleep loops).
        ms_b = build_model("Sleep-B", d_model=64, n_heads=4, d_ff=128, n_slots=16)
        self.assertFalse(ms_b.usage_deflect)
        self.assertFalse(ms_b.memory.usage_deflect)
        self.assertFalse(ms_b.memory.usage_scale.requires_grad)
        plan = build_sleep_plan("python", [])
        for job in plan:
            if "Sleep-B " in job.label:
                self.assertIn("--no-usage-deflect", job.cmd)
        for n_loops in (1, 2, 4, 8):
            self.assertEqual(sleep_fact_layer_passes_per_token(n_loops), 6 + 2 * n_loops)

    def test_sleep_wake_one_pass_sleep_loops_context_clear_and_grad_path(self):
        from loopmem.data import collate, make_episode
        from loopmem.eval import evaluate
        from loopmem.train import masked_ce

        eps = [make_episode(10003, 0, ref=False), make_episode(10003, 1, ref=False)]
        batch = collate(eps, torch.device("cpu"))
        fact_tok = batch.tokens[0]
        fact_mask = batch.loss_mask[0]
        query_tok = batch.tokens[4]
        query_mask = batch.loss_mask[4]

        for arm in ("Sleep-B", "Sleep-CB"):
            torch.manual_seed(42)
            model = build_model(arm, d_model=64, n_heads=4, d_ff=128, n_slots=16)
            model.eval()
            mk0, mv0, us0 = model.memory.initial_state(2, torch.device("cpu"))

            wake_logits_by_n = {}
            post_sleep_mv = {}
            with torch.no_grad():
                for n_loops in (1, 2, 4, 8):
                    lg, _, mv_n, _ = model.session(fact_tok, mk0, mv0, us0, L=n_loops, write=True)
                    model.assert_session_cleared()
                    self.assertEqual(model.last_aux.layer_passes, 6 + 2 * n_loops)
                    self.assertEqual(model.last_aux.mem_reads, 1 + n_loops)
                    self.assertEqual(model.last_aux.mem_writes, n_loops)
                    wake_logits_by_n[n_loops] = lg
                    post_sleep_mv[n_loops] = mv_n

                # Wake logits must be identical for N=1,2,4,8 (ONE core pass during wake, no extra loops).
                for n_loops in (2, 4, 8):
                    self.assertTrue(
                        torch.allclose(wake_logits_by_n[1], wake_logits_by_n[n_loops], atol=1e-6, rtol=1e-5),
                        f"{arm} wake logits changed with N={n_loops}",
                    )
                    self.assertFalse(
                        torch.allclose(post_sleep_mv[1], post_sleep_mv[n_loops], atol=1e-6, rtol=1e-5),
                        f"{arm} post-sleep memory did not evolve from N=1 to N={n_loops}",
                    )

                # PAD invariance during N=4 sleep writes:
                fact_padded = F.pad(fact_tok, (0, 6), value=PAD)
                _, _, mv_pad, _ = model.session(fact_padded, mk0, mv0, us0, L=4, write=True)
                self.assertTrue(torch.allclose(post_sleep_mv[4], mv_pad, atol=1e-5, rtol=1e-4))

                # Fact-free query session (S5) must do 1 wake pass and ZERO sleep writes,
                # and depend strictly on permanent memory (context cleared after sleep).
                lg_q1, _, mv_after_q, _ = model.session(query_tok, mk0, post_sleep_mv[4], us0, L=4)
                self.assertEqual(model.last_aux.layer_passes, 6)
                self.assertEqual(model.last_aux.mem_reads, 1)
                self.assertEqual(model.last_aux.mem_writes, 0)
                self.assertTrue(torch.equal(mv_after_q, post_sleep_mv[4]))

                # Run an unrelated dummy session before S5, then pass the same permanent memory:
                # S5 logits must be bit-for-bit identical (zero hidden/KV/conv state leak across sessions).
                _ = model.session(_tok(30), mk0, mv0, us0, L=4, write=True)
                lg_q2, _, _, _ = model.session(query_tok, mk0, post_sleep_mv[4], us0, L=4)
                self.assertTrue(torch.allclose(lg_q1, lg_q2, atol=1e-6, rtol=1e-5))

            # Gradient check (a): single-session wake loss must NOT send gradient to memory.write!
            model.train()
            model.zero_grad(set_to_none=True)
            mk, mv, us = model.memory.initial_state(2, torch.device("cpu"))
            lg0, mk1, mv1, us1 = model.session(fact_tok, mk, mv, us, L=4, write=True)
            loss_wake0 = masked_ce(lg0, fact_tok, fact_mask)
            loss_wake0.backward()
            self.assertIsNone(model.memory.conv_v.weight.grad)

            # Gradient check (b): cross-session wake loss (S1 sleep -> S5 wake recall) MUST send gradient
            # through the N=4 sleep memory writes into memory.write and core!
            model.zero_grad(set_to_none=True)
            mk, mv, us = model.memory.initial_state(2, torch.device("cpu"))
            _, mk1, mv1, us1 = model.session(fact_tok, mk, mv, us, L=4, write=True)
            lg4, _, _, _ = model.session(query_tok, mk1, mv1, us1, L=4, write=False)
            loss_wake4 = masked_ce(lg4, query_tok, query_mask)
            loss_wake4.backward()
            self.assertIsNotNone(model.memory.conv_v.weight.grad)
            self.assertGreater(float(model.memory.conv_v.weight.grad.abs().sum().item()), 0.0)

            # Survival & held-out evaluation check:
            ev = evaluate(
                model,
                10003,
                4,
                L=4,
                batch_size=2,
                device=torch.device("cpu"),
                ref=False,
                track_batch_survival=True,
            )
            self.assertIsNotNone(ev["old_facts_recall_58"])
            self.assertEqual(len(ev["origin_batch_recall_58"]), 4)
            self.assertEqual(len(ev["batch1_survival_by_batch"]), 4)

    def test_memory_write_uses_post_loop_core_with_nonzero_grad(self):
        tok = _tok(16)
        for arm in ("B", "CB"):
            for v2 in (False, True):
                torch.manual_seed(123)
                model = build_model(
                    arm,
                    d_model=64,
                    n_heads=4,
                    d_ff=128,
                    n_slots=16,
                    mem_aware_write=v2,
                    loop_step_emb=v2,
                )
                model.eval()
                mk0, mv0, us0 = model.memory.initial_state(2, tok.device)
                with torch.no_grad():
                    _, _, mv_l1, _ = model.session(tok, mk0, mv0, us0, L=1, write=True)
                    _, _, mv_l4, _ = model.session(tok, mk0, mv0, us0, L=4, write=True)
                self.assertFalse(
                    torch.allclose(mv_l1, mv_l4, atol=1e-6, rtol=1e-5),
                    f"{arm} (v2={v2}) stored identical memory at L=1 and L=4",
                )

                model.train()
                model.zero_grad(set_to_none=True)
                mk, mv, us = model.memory.initial_state(2, tok.device)
                # Backprop ONLY from post-session memory state (not logits), isolating memory.write -> core.
                _, mk1, mv1, _ = model.session(tok, mk, mv, us, L=3, write=True)
                write_obj = (mv1.pow(2).sum() + mk1.pow(2).sum())
                write_obj.backward()
                core_grads = [
                    float(p.grad.detach().abs().sum().item())
                    for _, p in model.core.named_parameters()
                    if p.requires_grad and p.grad is not None
                ]
                n_core_params = sum(1 for p in model.core.parameters() if p.requires_grad)
                self.assertEqual(len(core_grads), n_core_params)
                self.assertTrue(
                    all(g > 0.0 for g in core_grads),
                    f"{arm} (v2={v2}) had zero gradient in core from memory.write: {core_grads}",
                )


if __name__ == "__main__":
    unittest.main()
