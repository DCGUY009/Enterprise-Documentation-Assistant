from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.visual_coverage import (
    VisualChange,
    VisualCoverageError,
    assign_stable_capture_timestamps,
    cap_changes_across_timeline,
    detect_visual_changes,
    merge_screenshot_moments,
    parse_ffmpeg_duration,
    parse_scene_metadata,
    select_spaced_changes,
)


_FFMPEG_METADATA = """
Input #0, mov, from 'session.mp4':
  Duration: 00:43:01.89, start: 0.000000, bitrate: 345 kb/s
[Parsed_metadata_3 @ 000001] frame:0    pts:1       pts_time:2
[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.559519
frame=1 fps=0.0 time=00:00:02.00 speed=1x
[Parsed_metadata_3 @ 000001] frame:1    pts:9       pts_time:18.25
[Parsed_metadata_3 @ 000001] lavfi.scene_score=6.44722e-1
[Parsed_metadata_3 @ 000001] frame:2    pts:12      pts_time:24
[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.322314
"""


class VisualCoverageUnitTests(unittest.TestCase):
    def test_parses_metadata_and_duration_without_progress_false_positives(self):
        changes = parse_scene_metadata(_FFMPEG_METADATA)

        self.assertEqual([item.timestamp for item in changes], [2.0, 18.25, 24.0])
        self.assertEqual(changes[1].score, 0.644722)
        self.assertEqual(parse_ffmpeg_duration(_FFMPEG_METADATA), 2581.89)

    def test_spacing_keeps_strongest_nearby_change(self):
        changes = (
            VisualChange(10.0, 0.2),
            VisualChange(13.0, 0.9),
            VisualChange(22.0, 0.5),
        )

        selected = select_spaced_changes(changes, 8.0)

        self.assertEqual(selected, (VisualChange(13.0, 0.9), VisualChange(22.0, 0.5)))

    def test_cap_is_deterministic_and_covers_entire_timeline(self):
        changes = tuple(VisualChange(float(index * 10), 0.5) for index in range(10))

        selected = cap_changes_across_timeline(changes, 4)

        self.assertEqual([item.timestamp for item in selected], [0.0, 30.0, 60.0, 90.0])

    def test_capture_timestamp_settles_after_cut_and_stays_before_next(self):
        changes = (VisualChange(10.0, 0.8), VisualChange(10.5, 0.7), VisualChange(20.0, 0.6))

        stable = assign_stable_capture_timestamps(
            changes,
            duration_seconds=20.4,
            settle_seconds=1.0,
            guard_before_next_seconds=0.25,
        )

        self.assertEqual([item.timestamp for item in stable], [10.0, 10.5, 20.0])
        self.assertEqual([item.capture_timestamp for item in stable], [10.25, 11.5, 20.35])

    def test_merge_uses_stable_capture_timestamp(self):
        merged = merge_screenshot_moments(
            [],
            [VisualChange(10.0, 0.8, capture_timestamp=11.0)],
            minimum_spacing_seconds=1.0,
        )

        self.assertEqual(merged[0].timestamp, 11.0)

    def test_merge_does_not_space_away_close_semantic_proposals(self):
        merged = merge_screenshot_moments(
            [10.0, 11.0, 12.5],
            [VisualChange(11.5, 0.99, capture_timestamp=11.75)],
            minimum_spacing_seconds=8.0,
            max_points=10,
        )

        self.assertEqual([item.timestamp for item in merged], [10.0, 11.0, 12.5])
        self.assertTrue(all(item.source == "transcript" for item in merged))

    def test_merge_prioritizes_transcript_then_fills_visual_gaps(self):
        merged = merge_screenshot_moments(
            [10.0, 40.0],
            [
                VisualChange(12.0, 0.99),
                VisualChange(25.0, 0.70),
                VisualChange(55.0, 0.60),
            ],
            minimum_spacing_seconds=8.0,
            max_points=10,
        )

        self.assertEqual([item.timestamp for item in merged], [10.0, 25.0, 40.0, 55.0])
        self.assertEqual([item.source for item in merged], [
            "transcript", "scene_change", "transcript", "scene_change"
        ])

    def test_detector_uses_null_muxer_and_returns_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "session.mp4"
            video.write_bytes(b"not decoded because subprocess is mocked")
            completed = subprocess.CompletedProcess(
                args=[], returncode=0, stdout=None, stderr=_FFMPEG_METADATA
            )
            with patch("app.visual_coverage.shutil.which", return_value="C:\\Tools\\ffmpeg.exe"), patch(
                "app.visual_coverage.subprocess.run", return_value=completed
            ) as run:
                result = detect_visual_changes(
                    video,
                    minimum_spacing_seconds=8.0,
                    max_points=10,
                )

        command = run.call_args.args[0]
        self.assertEqual(command[-3:], ["-f", "null", "-"])
        self.assertIs(run.call_args.kwargs["stdout"], subprocess.DEVNULL)
        self.assertNotIn(".jpg", " ".join(command).lower())
        self.assertEqual(result.diagnostics.raw_change_count, 3)
        self.assertEqual(result.diagnostics.spaced_change_count, 2)
        self.assertEqual(result.diagnostics.duration_seconds, 2581.89)

    def test_ffmpeg_failure_contains_actionable_bounded_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "session.mp4"
            video.write_bytes(b"video")
            completed = subprocess.CompletedProcess(
                args=[], returncode=1, stdout=None, stderr="decoder failed: invalid data"
            )
            with patch("app.visual_coverage.shutil.which", return_value="ffmpeg"), patch(
                "app.visual_coverage.subprocess.run", return_value=completed
            ):
                with self.assertRaisesRegex(VisualCoverageError, "exit code 1.*invalid data"):
                    detect_visual_changes(video)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not available on this test PATH")
class VisualCoverageFfmpegIntegrationTests(unittest.TestCase):
    def test_detects_synthetic_screen_changes_without_frame_outputs(self):
        ffmpeg = shutil.which("ffmpeg")
        assert ffmpeg is not None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "synthetic.mkv"
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=160x90:r=4:d=2",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x90:r=4:d=2",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=160x90:r=4:d=2",
                "-filter_complex",
                "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "ffv1",
                str(video),
            ]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

            result = detect_visual_changes(
                video,
                sample_interval_seconds=0.5,
                scene_threshold=0.08,
                minimum_spacing_seconds=0.75,
                max_points=10,
            )

            timestamps = [change.timestamp for change in result.changes]
            self.assertTrue(any(abs(timestamp - 2.0) <= 0.6 for timestamp in timestamps))
            self.assertTrue(any(abs(timestamp - 4.0) <= 0.6 for timestamp in timestamps))
            self.assertEqual(list(root.glob("*.jpg")), [])


if __name__ == "__main__":
    unittest.main()
