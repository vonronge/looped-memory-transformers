import unittest

import torch

from loopmem import config as C
from loopmem.train import attach_schedule, make_lr_lambda


class TestSchedule(unittest.TestCase):
    def test_extend_lr_at_8k_is_still_alive(self):
        locked = 8000
        long = C.FOLLOWUP_STEP_MULT * locked
        fn8 = make_lr_lambda(locked)
        fn16 = make_lr_lambda(long)
        min_ratio = C.MIN_LR / C.LR
        self.assertAlmostEqual(fn8(locked), min_ratio, places=6)
        self.assertGreater(fn16(locked), 0.4)
        self.assertGreater(fn16(locked), 5 * fn8(locked))

    def test_scratch_16k_midpoint_matches_extend_start(self):
        fn16 = make_lr_lambda(16000)
        self.assertAlmostEqual(fn16(0), 1.0 / C.WARMUP_STEPS)
        self.assertGreater(fn16(8000), fn16(15999))

    def test_lambda_lr_rebuilds_at_step_8000(self):
        fn16 = make_lr_lambda(16000)
        p = torch.zeros(1, requires_grad=True)
        opt = torch.optim.SGD([p], lr=C.LR)
        sched = attach_schedule(opt, 16000, start_step=8000)
        self.assertAlmostEqual(sched.get_last_lr()[0] / C.LR, fn16(8000), places=8)
        self.assertEqual(sched.last_epoch, 8000)

    def test_wsd_fresh_and_rescue_rewarmup(self):
        fn_wsd = make_lr_lambda(12000, schedule="wsd", origin_step=0, base_lr=C.LR)
        self.assertAlmostEqual(fn_wsd(0), 1.0 / C.WARMUP_STEPS, places=6)
        # Flat plateau from warmup through 80% (step 9600)
        self.assertAlmostEqual(fn_wsd(500), 1.0, places=6)
        self.assertAlmostEqual(fn_wsd(9500), 1.0, places=6)
        self.assertAlmostEqual(fn_wsd(12000), C.MIN_LR / C.LR, places=6)

        # Checkpoint rescue from step 8000 -> 14000 must start gently near MIN_LR (no 25x shock)
        fn_res = make_lr_lambda(14000, schedule="wsd", origin_step=8000, base_lr=C.LR)
        min_ratio = C.MIN_LR / C.LR
        self.assertLess(fn_res(8000), min_ratio + 0.01)
        self.assertAlmostEqual(fn_res(8250), C.REWARMUP_PEAK_RATIO, places=6)
        self.assertAlmostEqual(fn_res(12000), C.REWARMUP_PEAK_RATIO, places=6)
        self.assertAlmostEqual(fn_res(14000), min_ratio, places=6)
