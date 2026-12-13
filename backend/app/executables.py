from __future__ import annotations

import os
import shutil
from pathlib import Path


def find_ffmpeg(path_candidate: str | None = None) -> str | None:
    """Find FFmpeg even when a Windows service inherited a stale PATH.

    Native Windows launches do not always receive recent machine-level PATH
    changes. Prefer an explicit ``FFMPEG_PATH``, then the inherited PATH, the
    current registry PATH values, and a small set of conventional install paths.
    """

    candidates: list[Path] = []
    if path_candidate:
        candidates.append(Path(path_candidate))

    configured = os.getenv("FFMPEG_PATH", "").strip().strip('"')
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.is_dir():
            candidates.extend(
                [
                    configured_path / "ffmpeg.exe",
                    configured_path / "ffmpeg",
                    configured_path / "bin" / "ffmpeg.exe",
                    configured_path / "bin" / "ffmpeg",
                ]
            )
        else:
            candidates.append(configured_path)

    inherited = shutil.which("ffmpeg")
    if inherited:
        candidates.append(Path(inherited))

    registry_path = _windows_registry_path()
    if registry_path:
        registry_match = shutil.which("ffmpeg", path=registry_path)
        if registry_match:
            candidates.append(Path(registry_match))

    local_app_data = os.getenv("LOCALAPPDATA")
    user_profile = os.getenv("USERPROFILE")
    program_data = os.getenv("ProgramData", r"C:\ProgramData")
    candidates.extend(
        [
            Path(r"C:\Tools\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(program_data) / "chocolatey" / "bin" / "ffmpeg.exe",
        ]
    )
    if local_app_data:
        candidates.append(
            Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        )
    if user_profile:
        candidates.append(
            Path(user_profile) / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe"
        )

    seen: set[str] = set()
    for candidate in candidates:
        normalized = os.path.normcase(os.path.abspath(str(candidate)))
        if normalized in seen:
            continue
        seen.add(normalized)
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def _windows_registry_path() -> str:
    if os.name != "nt":
        return ""
    try:
        import winreg
    except ImportError:
        return ""

    values: list[str] = []
    locations = (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
    )
    for hive, key_name in locations:
        try:
            with winreg.OpenKey(hive, key_name) as key:
                value, _value_type = winreg.QueryValueEx(key, "Path")
        except OSError:
            continue
        if isinstance(value, str) and value.strip():
            values.append(os.path.expandvars(value))
    return os.pathsep.join(values)
