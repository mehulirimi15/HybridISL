import json
import unittest
from pathlib import Path

class ReleaseTests(unittest.TestCase):
    def test_template_metadata(self):
        p=Path(__file__).parents[1]/"src/hybridisl/data/phrase_templates_dtw.json"
        data=json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(set(data["phrases"]), {"good morning","good night","thank you","how are you"})
        self.assertEqual(data["samples_per_phrase"], 5)

    def test_no_author_absolute_paths(self):
        for p in (Path(__file__).parents[1]/"src").rglob("*.py"):
            text=p.read_text(encoding="utf-8")
            self.assertNotIn("D:\\PHD_DATA", text)
            self.assertNotIn("C:\\Users\\ritwi", text)

if __name__ == "__main__": unittest.main()
