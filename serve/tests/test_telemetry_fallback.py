"""RAM and CPU readings without psutil: on Windows they come from the system calls, not /proc (which is not there)."""
import sys
import time

import pytest

from util import telemetry


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows fallback")
def test_windows_ram_without_psutil():
    used, total = telemetry._CpuRamFallback.ram()
    assert total is not None and total > 0
    assert 0 <= used <= total


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows fallback")
def test_windows_cpu_without_psutil():
    fb = telemetry._CpuRamFallback()
    time.sleep(0.2)
    load = fb.cpu()
    assert load is None or 0.0 <= load <= 100.0
