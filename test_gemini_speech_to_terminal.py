import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gemini_speech_to_terminal import build_prompt, collect_files, load_vocabulary, run


class CollectFilesTest(unittest.TestCase):
    def test_git_listed_skipped_directories_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "core.excludesFile", "/dev/null"], cwd=root, check=True)
            paths = [
                "README.md",
                "notes/untracked.md",
                ".playwright-mcp/session/context.json",
                "node_modules/package/index.js",
                "work/.pytest_cache/v/cache/nodeids",
            ]
            for rel in paths:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rel)
            subprocess.run(["git", "add", "README.md", "node_modules/package/index.js"], cwd=root, check=True)

            listed = run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root)

            self.assertIsNotNone(listed)
            self.assertEqual(set(paths), set(listed.split("\0")) - {""})
            self.assertEqual(["README.md", "notes/untracked.md"], collect_files(root, 100))


class VocabularyTest(unittest.TestCase):
    def test_vocabulary_terms_come_first_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "train_policy.py").write_text("class DiffusionPolicy: pass\n")
            vocab = Path(tmp) / "vocab.txt"
            vocab.write_text("# my terms\nPlücker\n\n  DiffusionPolicy  \nPlücker\n")
            with patch.dict(os.environ, {"STT_VOCAB_FILE": str(vocab)}):
                self.assertEqual(["Plücker", "DiffusionPolicy"], load_vocabulary())
                prompt = build_prompt(root, root, 100, 100, 40_000)
            terms = prompt.split("Relevant identifiers and technical terms:\n", 1)[1].splitlines()
            self.assertEqual(["Plücker", "DiffusionPolicy"], terms[:2])
            self.assertEqual(1, terms.count("DiffusionPolicy"))
            self.assertNotIn("# my terms", prompt)

    def test_unset_or_missing_vocabulary_is_empty(self) -> None:
        with patch.dict(os.environ, {"STT_VOCAB_FILE": ""}):
            self.assertEqual([], load_vocabulary())
        with patch.dict(os.environ, {"STT_VOCAB_FILE": "/nonexistent/vocab.txt"}):
            self.assertEqual([], load_vocabulary())


if __name__ == "__main__":
    unittest.main()
