import unittest

import numpy as np

from loopmem import config as C
from loopmem.data import assert_no_pair_repeats_above_chance, make_episode
from loopmem.tokens import ANSWER, FACT, QUERY


class TestData(unittest.TestCase):
    def test_chance_is_one_over_attrs(self):
        self.assertEqual(C.N_SPECIAL + C.N_ENTITIES + C.N_ATTRS, C.VOCAB_SIZE)
        self.assertAlmostEqual(C.CHANCE, 1.0 / 240)
        self.assertEqual(C.N_ATTRS, 240)

    def test_replay_same_stream(self):
        a = make_episode(C.TEST_GEN_SEED, 17, ref=False)
        b = make_episode(C.TEST_GEN_SEED, 17, ref=False)
        for s in range(C.N_SESSIONS):
            np.testing.assert_array_equal(a.sessions[s].tokens, b.sessions[s].tokens)
            np.testing.assert_array_equal(a.sessions[s].loss_mask, b.sessions[s].loss_mask)

    def test_test_questions_fixed_and_identical(self):
        a = make_episode(C.TEST_GEN_SEED, 3, ref=False)
        b = make_episode(C.TEST_GEN_SEED, 3, ref=True)
        # Questions in late sessions must match; REF only adds facts.
        for s in range(4, 8):
            q_a = [i for i, t in enumerate(a.sessions[s].tokens) if t == QUERY]
            q_b = [i for i, t in enumerate(b.sessions[s].tokens) if t == QUERY]
            self.assertEqual(len(q_a), C.QUESTIONS_PER_LATE_SESSION)
            self.assertEqual(len(q_b), C.QUESTIONS_PER_LATE_SESSION)
            for ia, ib in zip(q_a, q_b):
                self.assertEqual(a.sessions[s].tokens[ia + 1], b.sessions[s].tokens[ib + 1])
                self.assertEqual(a.sessions[s].tokens[ia + 3], b.sessions[s].tokens[ib + 3])

    def test_late_sessions_have_no_facts(self):
        ep = make_episode(C.VAL_GEN_SEED, 0, ref=False)
        for s in range(4, 8):
            self.assertFalse((ep.sessions[s].tokens == FACT).any())
            self.assertEqual(int(ep.sessions[s].loss_mask.sum()), C.QUESTIONS_PER_LATE_SESSION)

    def test_early_sessions_have_facts_and_questions(self):
        ep = make_episode(C.TRAIN_GEN_SEED, 1, ref=False)
        self.assertEqual(C.N_FACTS, C.N_EARLY_SESSIONS * C.FACTS_PER_EARLY_SESSION)
        self.assertEqual(len(ep.facts), C.N_FACTS)
        self.assertEqual(len(ep.presented), C.N_FACTS)
        self.assertEqual(len({e for e, _ in ep.facts}), C.N_FACTS)
        for s in range(4):
            n_fact = int((ep.sessions[s].tokens == FACT).sum())
            n_q = int((ep.sessions[s].tokens == QUERY).sum())
            self.assertEqual(n_fact, C.FACTS_PER_EARLY_SESSION)
            self.assertEqual(n_q, C.QUESTIONS_PER_EARLY_SESSION)
            self.assertTrue((ep.sessions[s].tokens == ANSWER).any())

    def test_pair_repeats_at_chance(self):
        stats = assert_no_pair_repeats_above_chance(n_episodes=60, split_seed=C.TRAIN_GEN_SEED)
        self.assertLess(stats["max_count"], 8)

    def test_multihop2_aux_1hop_disjoint_chains_and_pure_test(self):
        from collections import Counter

        # Val/Test default (aux_1hop=False) must ask 25 pure 2-hop queries per late session (100 total).
        ep_test = make_episode(C.TEST_GEN_SEED, 5, ref=False, hops=2, aux_1hop=False)
        chain_map = dict(ep_test.facts)
        late_qas_test = []
        for s in range(4, 8):
            toks = ep_test.sessions[s].tokens.tolist()
            sess_qas = [(toks[i + 1], toks[i + 3]) for i, t in enumerate(toks) if t == QUERY]
            self.assertEqual(len(sess_qas), C.QUESTIONS_PER_LATE_SESSION)
            self.assertEqual(len({qe for qe, _ in sess_qas}), C.QUESTIONS_PER_LATE_SESSION)
            late_qas_test.extend(sess_qas)
        self.assertEqual(len(late_qas_test), C.N_LATE_SESSIONS * C.QUESTIONS_PER_LATE_SESSION)
        qa_counts = Counter(late_qas_test)
        self.assertEqual(len(qa_counts), 50)
        self.assertTrue(all(v == 2 for v in qa_counts.values()))
        for q_e, q_y in late_qas_test:
            self.assertIn(q_e, chain_map)
            self.assertEqual(chain_map[q_e], q_y)

        # Training aux_1hop=True must partition 50 disjoint chains into 30 2-hop + 10 H1 + 10 H2
        # (25 distinct questions per late session = 60 2-hop + 20 H1 + 20 H2 across S5..S8)
        # with zero 2-hop chain ever leaking its intermediate entity.
        ep_tr = make_episode(C.TRAIN_GEN_SEED, 5, ref=False, hops=2, aux_1hop=True)
        e_to_mid = {x: y for (x, y) in ep_tr.presented if y < 272}
        mid_to_src = {y: x for x, y in e_to_mid.items()}
        mid_to_attr = {x: y for (x, y) in ep_tr.presented if y >= 272}
        src_to_attr = dict(ep_tr.facts)

        n_2hop = n_h1 = n_h2 = 0
        srcs_2hop = set()
        srcs_1hop = set()
        for s in range(4, 8):
            toks = ep_tr.sessions[s].tokens.tolist()
            sess_qs = [(toks[i + 1], toks[i + 3]) for i, t in enumerate(toks) if t == QUERY]
            self.assertEqual(len(sess_qs), C.QUESTIONS_PER_LATE_SESSION)
            self.assertEqual(len({qx for qx, _ in sess_qs}), C.QUESTIONS_PER_LATE_SESSION)
            for qx, qy in sess_qs:
                if qx in src_to_attr and qy == src_to_attr[qx]:
                    n_2hop += 1
                    srcs_2hop.add(qx)
                elif qx in e_to_mid and qy == e_to_mid[qx]:
                    n_h1 += 1
                    srcs_1hop.add(qx)
                elif qx in mid_to_attr and qy == mid_to_attr[qx]:
                    n_h2 += 1
                    srcs_1hop.add(mid_to_src[qx])
                else:
                    self.fail(f"unexpected late QA pair {(qx, qy)}")
        self.assertEqual((n_2hop, n_h1, n_h2), (60, 20, 20))
        self.assertEqual(len(srcs_2hop), 30)
        self.assertEqual(len(srcs_1hop), 20)
        self.assertTrue(srcs_2hop.isdisjoint(srcs_1hop))

    def test_late_question_slots_do_not_map_to_fixed_presented_index(self):
        from collections import Counter

        n_episodes = 1000
        slot_counts_1hop: dict[tuple[int, int], Counter[int]] = {}
        for eid in range(n_episodes):
            ep = make_episode(C.TEST_GEN_SEED, eid, ref=False, hops=1)
            pres_index = {fa: idx for idx, fa in enumerate(ep.presented)}
            self.assertEqual(len(pres_index), len(ep.presented))
            for s in range(C.N_EARLY_SESSIONS, C.N_SESSIONS):
                toks = ep.sessions[s].tokens.tolist()
                q_positions = [i for i, t in enumerate(toks) if t == QUERY]
                self.assertEqual(len(q_positions), C.QUESTIONS_PER_LATE_SESSION)
                for k, pos in enumerate(q_positions):
                    qa = (toks[pos + 1], toks[pos + 3])
                    p_idx = pres_index[qa]
                    slot_counts_1hop.setdefault((s, k), Counter())[p_idx] += 1

        for (s, k), counts in slot_counts_1hop.items():
            # Fails immediately if slot k maps to a fixed presented index (1 distinct index, max=1000)
            # or even a stride-4 subset of 25 indices.
            self.assertGreater(
                len(counts),
                1,
                f"session {s} slot {k} mapped to a single fixed presented index",
            )
            self.assertGreaterEqual(
                len(counts),
                80,
                f"session {s} slot {k} covered only {len(counts)} presented indices across {n_episodes} episodes",
            )
            self.assertLess(
                max(counts.values()),
                35,
                f"session {s} slot {k} over-concentrated on one presented index ({max(counts.values())}/{n_episodes})",
            )

        slot_counts_2hop: dict[tuple[int, int], Counter[int]] = {}
        for eid in range(n_episodes):
            ep2 = make_episode(C.TEST_GEN_SEED, eid, ref=False, hops=2)
            chain_index = {fa: idx for idx, fa in enumerate(ep2.facts)}
            self.assertEqual(len(chain_index), 50)
            for s in range(C.N_EARLY_SESSIONS, C.N_SESSIONS):
                toks = ep2.sessions[s].tokens.tolist()
                q_positions = [i for i, t in enumerate(toks) if t == QUERY]
                self.assertEqual(len(q_positions), C.QUESTIONS_PER_LATE_SESSION)
                for k, pos in enumerate(q_positions):
                    qa = (toks[pos + 1], toks[pos + 3])
                    c_idx = chain_index[qa]
                    slot_counts_2hop.setdefault((s, k), Counter())[c_idx] += 1

        for (s, k), counts in slot_counts_2hop.items():
            self.assertGreater(len(counts), 1, f"2-hop session {s} slot {k} mapped to fixed chain index")
            self.assertGreaterEqual(len(counts), 40, f"2-hop session {s} slot {k} covered too few chains")
            self.assertLess(max(counts.values()), 55, f"2-hop session {s} slot {k} over-concentrated")


if __name__ == "__main__":
    unittest.main()
