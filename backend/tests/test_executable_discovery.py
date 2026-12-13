from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

from app.executables import _windows_registry_path, find_ffmpeg
from app.screenshots import extract_frame
from app.visual_coverage import detect_visual_changes


def _normalized(value: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(value)))


class FfmpegDiscoveryContractTests(unittest.TestCase):
    def test_explicit_ffmpeg_path_file_is_preferred(self):
        configured = Path("configured-tools/ffmpeg-custom.exe")

        with patch.dict(
            os.environ,
            {
                "FFMPEG_PATH": f'"{configured}"',
                "LOCALAPPDATA": "",
                "USERPROFILE": "",
                "ProgramData": "unused-program-data",
            },
            clear=False,
        ), patch("app.executables.shutil.which", return_value=None), patch(
            "app.executables._windows_registry_path", return_value=""
        ), patch(
            "app.executables.Path.is_dir", autospec=True, return_value=False
        ), patch(
            "app.executables.Path.is_file",
            autospec=True,
            side_effect=lambda path: _normalized(path) == _normalized(configured),
        ):
            result = find_ffmpeg()

        self.assertIsNotNone(result)
        self.assertEqual(_normalized(result), _normalized(configured))

    def test_explicit_ffmpeg_path_directory_checks_executable_inside_it(self):
        configured_directory = Path("configured-tools/ffmpeg-release")
        expected = configured_directory / "ffmpeg.exe"

        with patch.dict(
            os.environ,
            {
                "FFMPEG_PATH": str(configured_directory),
                "LOCALAPPDATA": "",
                "USERPROFILE": "",
                "ProgramData": "unused-program-data",
            },
            clear=False,
        ), patch("app.executables.shutil.which", return_value=None), patch(
            "app.executables._windows_registry_path", return_value=""
        ), patch(
            "app.executables.Path.is_dir",
            autospec=True,
            side_effect=lambda path: _normalized(path)
            == _normalized(configured_directory),
        ), patch(
            "app.executables.Path.is_file",
            autospec=True,
            side_effect=lambda path: _normalized(path) == _normalized(expected),
        ):
            result = find_ffmpeg()

        self.assertIsNotNone(result)
        self.assertEqual(_normalized(result), _normalized(expected))

    def test_inherited_candidate_is_preferred_over_later_fallbacks(self):
        inherited = Path("service-inherited-path/ffmpeg.exe")
        later = Path("registry-path/ffmpeg.exe")

        with patch.dict(
            os.environ,
            {
                "FFMPEG_PATH": "",
                "LOCALAPPDATA": "",
                "USERPROFILE": "",
                "ProgramData": "unused-program-data",
            },
            clear=False,
        ), patch("app.executables.shutil.which", return_value=str(later)), patch(
            "app.executables._windows_registry_path", return_value="registry-path"
        ), patch(
            "app.executables.Path.is_file",
            autospec=True,
            side_effect=lambda path: _normalized(path)
            in {_normalized(inherited), _normalized(later)},
        ):
            result = find_ffmpeg(str(inherited))

        self.assertIsNotNone(result)
        self.assertEqual(_normalized(result), _normalized(inherited))

    def test_registry_path_is_used_when_inherited_path_has_no_ffmpeg(self):
        registry_path = r"C:\RegistryTools\ffmpeg\bin"
        registry_ffmpeg = Path(registry_path) / "ffmpeg.exe"

        def which(_name: str, path: str | None = None) -> str | None:
            return str(registry_ffmpeg) if path == registry_path else None

        with patch.dict(
            os.environ,
            {
                "FFMPEG_PATH": "",
                "LOCALAPPDATA": "",
                "USERPROFILE": "",
                "ProgramData": "unused-program-data",
            },
            clear=False,
        ), patch("app.executables.shutil.which", side_effect=which) as which_mock, patch(
            "app.executables._windows_registry_path", return_value=registry_path
        ), patch(
            "app.executables.Path.is_file",
            autospec=True,
            side_effect=lambda path: _normalized(path) == _normalized(registry_ffmpeg),
        ):
            result = find_ffmpeg()

        self.assertIsNotNone(result)
        self.assertEqual(_normalized(result), _normalized(registry_ffmpeg))
        self.assertEqual(
            which_mock.call_args_list,
            [call("ffmpeg"), call("ffmpeg", path=registry_path)],
        )

    def test_windows_registry_reader_combines_user_and_machine_path(self):
        class FakeKey:
            def __init__(self, value: str) -> None:
                self.value = value

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        fake_winreg = SimpleNamespace(
            HKEY_CURRENT_USER="HKCU",
            HKEY_LOCAL_MACHINE="HKLM",
        )
        values = {
            "HKCU": r"C:\UserTools\bin",
            "HKLM": r"C:\MachineTools\bin",
        }
        fake_winreg.OpenKey = lambda hive, _key: FakeKey(values[hive])
        fake_winreg.QueryValueEx = lambda key, _name: (key.value, 1)

        with patch.object(os, "name", "nt"), patch.dict(
            sys.modules, {"winreg": fake_winreg}
        ):
            result = _windows_registry_path()

        self.assertEqual(
            result,
            os.pathsep.join([r"C:\UserTools\bin", r"C:\MachineTools\bin"]),
        )


class FfmpegConsumerContractTests(unittest.TestCase):
    def test_screenshot_extraction_uses_shared_ffmpeg_resolver(self):
        inherited = r"C:\Inherited\ffmpeg.exe"
        resolved = r"C:\RegistryTools\ffmpeg.exe"
        completed = subprocess.CompletedProcess([], 0, "", "")

        with patch("app.screenshots.shutil.which", return_value=inherited), patch(
            "app.screenshots.find_ffmpeg", return_value=resolved
        ) as resolver, patch(
            "app.screenshots.Path.mkdir"
        ), patch(
            "app.screenshots.Path.exists", return_value=True
        ), patch(
            "app.screenshots.subprocess.run", return_value=completed
        ) as run:
            output = extract_frame("session.mp4", 12.5, "frame.jpg")

        self.assertEqual(output, Path("frame.jpg"))
        resolver.assert_called_once_with(inherited)
        self.assertEqual(run.call_args.args[0][0], resolved)

    def test_visual_coverage_uses_shared_ffmpeg_resolver(self):
        inherited = r"C:\Inherited\ffmpeg.exe"
        resolved = r"C:\RegistryTools\ffmpeg.exe"
        completed = subprocess.CompletedProcess(
            [],
            0,
            None,
            "Input #0, mov, from 'session.mp4':\n"
            "  Duration: 00:00:10.00, start: 0.000000, bitrate: 100 kb/s\n",
        )

        with patch("app.visual_coverage.Path.exists", return_value=True), patch(
            "app.visual_coverage.Path.is_file", return_value=True
        ), patch(
            "app.visual_coverage.shutil.which", return_value=inherited
        ), patch(
            "app.visual_coverage.find_ffmpeg", return_value=resolved
        ) as resolver, patch(
            "app.visual_coverage.subprocess.run", return_value=completed
        ) as run, patch(
            "app.visual_coverage.time.monotonic", side_effect=[10.0, 10.5]
        ):
            result = detect_visual_changes("session.mp4")

        resolver.assert_called_once_with(inherited)
        self.assertEqual(run.call_args.args[0][0], resolved)
        self.assertEqual(result.diagnostics.ffmpeg_path, resolved)


if __name__ == "__main__":
    unittest.main()
