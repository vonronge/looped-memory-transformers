import json
import shutil
import unittest

from loopmem import config as C
from loopmem.report import discover_all_run_dirs, write_results


class TestReport(unittest.TestCase):
    def test_report_includes_all_run_folders_and_shuf_entity_in_every_run_table(self):
        extra_dir = C.RUNS / "zz_unlisted_suite_check" / "B_seed9"
        extra_dir.mkdir(parents=True, exist_ok=True)
        try:
            (extra_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "arm": "B",
                        "flavor": "vanilla",
                        "seed": 9,
                        "steps": 100,
                        "recall_14": 0.5,
                        "recall_58": 0.25,
                        "recall_58_shuf": 0.01,
                        "recall_58_bound": 0.24,
                        "train_minutes": 1.0,
                    }
                )
                + "\n"
            )
            txt = write_results(write_files=False)
            self.assertNotIn("\u2014", txt)

            all_dirs = discover_all_run_dirs()
            self.assertGreaterEqual(len(all_dirs), 69)
            for d in all_dirs:
                rel = str(d.relative_to(C.ROOT))
                self.assertIn(rel, txt, f"run folder {rel} missing from RESULTS.md output")

            # Every Markdown table that has a recall column (sessions 5-8 or held-out 5-8) must show shuf-entity 5-8.
            for line in txt.splitlines():
                if line.startswith("|") and ("sessions 5-8" in line or "held-out 5-8" in line):
                    self.assertIn("shuf-entity 5-8", line, f"table header missing shuf-entity 5-8: {line}")
        finally:
            shutil.rmtree(C.RUNS / "zz_unlisted_suite_check", ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
