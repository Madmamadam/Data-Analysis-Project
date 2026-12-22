import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from merge_part import SPLIT_METADATA, TEST_START_METADATA, VALIDATION_START_METADATA
from phase3_data import TARGET, _trimmed_groups, _utc, prepare_dataset
from phase3_models import fit_comparison, make_features
from phase3_results import evaluate


class Phase3DataTest(unittest.TestCase):
    def test_fractional_trim_keeps_groups_separate(self):
        keys, counts, means = _trimmed_groups(
            np.array([4, 3, 3, 3, 3]), np.array([42.0, 100.0, 20.0, 10.0, 0.0]), 0.125,
        )
        np.testing.assert_array_equal(keys, [3, 4])
        np.testing.assert_array_equal(counts, [4, 1])
        np.testing.assert_allclose(means, [80 / 3, 42])

    def test_local_clock_ambiguity_is_explicit(self):
        times = pd.Series(pd.to_datetime(["2025-11-02 01:15", "2025-03-09 02:15", "2025-11-02 02:15"]))
        self.assertEqual(_utc(times, "America/New_York").isna().tolist(), [True, True, False])

    def test_request_boundary_and_hour_maturity(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            raw, waits, earnings = root / "raw.parquet", root / "wait.parquet", root / "hour.parquet"
            rows = pa.table({
                "request_datetime": ["2026-05-31 23:59:58", "2026-06-01 10:00:00", "2026-07-31 22:00:00"],
                "pickup_datetime": ["2026-06-01 00:01:00", "2026-06-01 10:05:00", "2026-07-31 22:05:00"],
                "dropoff_datetime": ["2026-06-01 00:11:00", "2026-06-01 10:15:00", "2026-07-31 22:15:00"],
                "PULocationID": ["1", "1", "1"], "hvfhs_license_num": ["HV0003"] * 3,
                "driver_pay": ["15"] * 3, "trip_time": ["600"] * 3,
            }).replace_schema_metadata({
                SPLIT_METADATA: b"validation", VALIDATION_START_METADATA: b"2026-06-01",
                TEST_START_METADATA: b"2026-08-01",
            })
            pq.write_table(rows, raw)
            self.assertEqual(prepare_dataset(raw, waits, "pickup_wait"), waits)
            self.assertEqual(prepare_dataset(raw, earnings, "earnings"), earnings)
            examples = pq.read_table(waits).to_pandas()
            np.testing.assert_allclose(examples[TARGET], [5, 5])
            self.assertNotIn(TARGET, make_features(examples))
            np.testing.assert_allclose(pq.read_table(earnings)[TARGET].to_numpy(), [60, 60])
            with self.assertRaisesRegex(ValueError, "Training and validation paths"):
                fit_comparison(waits, waits, "pickup_wait")
            with self.assertRaisesRegex(ValueError, "Expected a test dataset"):
                evaluate({}, {"task": "pickup_wait"}, waits, root, "test")


if __name__ == "__main__":
    unittest.main()
