"""The Hardware tab's SSD cache figures: the conversation cache's disk tier, read from its folder."""
import tempfile
import unittest
from pathlib import Path

from serve.engine import console


class DiskCacheView(unittest.TestCase):
    def setUp(self):
        console._DISK_SEEN.clear()

    def test_off_without_a_budget_or_a_folder(self):
        self.assertIsNone(console.disk_cache_view([]))
        self.assertIsNone(console.disk_cache_view(["--conversation-cache-dir", "x"]))
        self.assertIsNone(console.disk_cache_view(["--conversation-cache-dir", "x", "--conversation-cache-disk-mib", "0"]))

    def test_counts_the_files_below_the_folder(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.bin").write_bytes(b"x" * 1000)
            (Path(d) / "sub").mkdir()
            (Path(d) / "sub" / "b.bin").write_bytes(b"x" * 24)
            v = console.disk_cache_view(["--conversation-cache-dir", d, "--conversation-cache-disk-mib", "20"])
            self.assertEqual((v["used"], v["files"], v["budget"]), (1024, 2, 20 << 20))
            self.assertGreater(v["volume_total"], 0)

    def test_walks_at_most_every_few_seconds(self):
        with tempfile.TemporaryDirectory() as d:
            args = ["--conversation-cache-dir", d, "--conversation-cache-disk-mib", "1"]
            self.assertEqual(console.disk_cache_view(args)["files"], 0)
            (Path(d) / "a.bin").write_bytes(b"x")
            self.assertEqual(console.disk_cache_view(args)["files"], 0)   # the last walk stands
            console._DISK_SEEN.clear()
            self.assertEqual(console.disk_cache_view(args)["files"], 1)


if __name__ == "__main__":
    unittest.main()
