"""RAM and CPU readings without psutil: on Windows they come from the system calls, not /proc (which is not there)."""
import sys
import time
import unittest

from serve.util import telemetry


@unittest.skipIf(sys.platform != "win32", "the Windows fallback")
class WindowsFallback(unittest.TestCase):
    def test_ram(self):
        used, total = telemetry._CpuRamFallback.ram()
        self.assertIsNotNone(total)
        self.assertGreater(total, 0)
        self.assertTrue(0 <= used <= total)

    def test_cpu(self):
        fb = telemetry._CpuRamFallback()
        time.sleep(0.2)
        load = fb.cpu()
        self.assertTrue(load is None or 0.0 <= load <= 100.0)


if __name__ == "__main__":
    unittest.main()
