import tempfile
import unittest
from pathlib import Path

from app.transcript_parser import parse_timestamp, parse_transcript


class TranscriptParserTests(unittest.TestCase):
    def test_parse_timestamp_formats(self):
        self.assertEqual(parse_timestamp("01:02"), 62)
        self.assertEqual(parse_timestamp("00:01:02,500"), 62.5)
        self.assertEqual(parse_timestamp("00:01:02.250"), 62.25)

    def test_parse_vtt(self):
        content = """WEBVTT

00:00:01.000 --> 00:00:04.000
Open the application from the dashboard.

00:00:05.000 --> 00:00:08.000
Click Save to confirm the configuration.
"""
        path = self._write("sample.vtt", content)
        segments = parse_transcript(path)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].start, 1)
        self.assertIn("Click Save", segments[1].text)

    def test_parse_srt(self):
        content = """1
00:00:01,000 --> 00:00:03,000
Select the Users tab.

2
00:00:04,000 --> 00:00:06,000
Review the result screen.
"""
        path = self._write("sample.srt", content)
        segments = parse_transcript(path)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[1].end, 6)

    def test_parse_timestamped_txt(self):
        path = self._write(
            "sample.txt",
            "[00:01] Open settings\n[00:05 - 00:08] Choose the policy\n",
        )
        segments = parse_transcript(path)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[1].start, 5)

    def test_plain_text_is_rejected(self):
        path = self._write("plain.txt", "This is not timestamped.")
        with self.assertRaises(ValueError):
            parse_transcript(path)

    def _write(self, name: str, content: str) -> Path:
        directory = Path(tempfile.mkdtemp())
        path = directory / name
        path.write_text(content, encoding="utf-8")
        return path


if __name__ == "__main__":
    unittest.main()

