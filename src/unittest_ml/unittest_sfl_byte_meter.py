import unittest

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_utils.communication import ByteMeter


class TestByteMeter(unittest.TestCase):
    def setUp(self):
        self.meter = ByteMeter()
        self.meter.add("client.1", "up", "sample", 100, epoch=0)
        self.meter.add("client.1", "up", "sample", 40, epoch=1)
        self.meter.add("client.1", "down", "grad", 40, epoch=1)
        self.meter.add("client.2", "up", "sample", 100, epoch=0)
        self.meter.add("client.2", "up", "sync", 10, epoch=2)

    def test_totals_by_filter(self):
        self.assertEqual(self.meter.total(), 290)
        self.assertEqual(self.meter.total("client.1"), 180)
        self.assertEqual(self.meter.total(direction="down"), 40)
        self.assertEqual(self.meter.total(kind="sample"), 240)
        self.assertEqual(self.meter.total(upto_epoch=0), 200)
        self.assertEqual(self.meter.total("client.2", upto_epoch=1), 100)

    def test_summary_mean_and_max(self):
        summary = self.meter.summary(upto_epoch=1)
        self.assertEqual(summary["total"], dict(mean=140.0, max=180))
        self.assertEqual(summary["down"], dict(mean=20.0, max=40))

    def test_roundtrip_and_validation(self):
        copy = ByteMeter.from_dict(self.meter.to_dict())
        self.assertEqual(copy.to_dict(), self.meter.to_dict())
        with self.assertRaises(ValueError):
            self.meter.add("client.1", "sideways", "sample", 1)
        with self.assertRaises(ValueError):
            self.meter.add("client.1", "up", "sample", -1)


if __name__ == "__main__":
    unittest.main()
