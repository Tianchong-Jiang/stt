from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import stt_vocab


class VocabTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "vocab.txt"
        self.path.write_text("# comment\nExisting Term\n", encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def test_add_dedupes_case_insensitively(self):
        self.assertEqual(stt_vocab.edit(self.path, "add", ["existing term", "New Term"]), "added: New Term")
        self.assertEqual(stt_vocab.list_terms(self.path), ["Existing Term", "New Term"])
        self.assertEqual(stt_vocab.edit(self.path, "add", ["NEW TERM"]), "already present")

    def test_rm_keeps_comments(self):
        stt_vocab.edit(self.path, "rm", ["existing term"])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "# comment\n")

    def test_main_rejects_long_terms_and_uses_file_flag(self):
        self.assertEqual(stt_vocab.main(["--file", str(self.path), "add", "x" * 81]), 2)
        self.assertEqual(stt_vocab.main(["--file", str(self.path), "add", "a  b"]), 0)
        self.assertIn("a b", stt_vocab.list_terms(self.path))

    def test_missing_file_lists_nothing(self):
        self.assertEqual(stt_vocab.list_terms(Path(self.dir.name) / "none.txt"), [])


if __name__ == "__main__":
    unittest.main()
