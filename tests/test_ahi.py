import unittest

import numpy as np

from report.sleep_indices import compute_ahi


class TestRemAhi(unittest.TestCase):
    def test_rem_only_matches_total_ahi(self):
        # Two complete events in an hour of REM sleep.
        stage = np.full(3600, 4)
        resp = np.zeros_like(stage)
        resp[60:80] = 4
        resp[300:325] = 4

        ahi, *_, ahi_nrem, ahi_rem = compute_ahi(resp, stage=stage, fs=1)

        self.assertEqual(ahi, 2)
        self.assertEqual(ahi_rem, ahi)
        self.assertTrue(np.isnan(ahi_nrem))

    def test_stage_specific_onsets(self):
        # Half an hour in each stage. RERAs (5) do not contribute to AHI.
        stage = np.repeat([2, 4], 1800)
        resp = np.zeros_like(stage)
        resp[120:140] = 1
        resp[1900:1920] = 2
        resp[2100:2130] = 3
        resp[2300:2320] = 5

        ahi, *_, ahi_nrem, ahi_rem = compute_ahi(resp, stage=stage, fs=1)

        self.assertEqual(ahi, 3)
        self.assertEqual(ahi_nrem, 2)
        self.assertEqual(ahi_rem, 4)
