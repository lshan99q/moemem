"""Subprocess helpers for the Strata stop/start scripts.

``env`` mappings use ``None`` values to mean "remove this variable from the
inherited environment" (important so that capture-mode variables never leak
into the normal Strata start).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping

DEFAULT_SCRIPT_TIMEOUT_S = 120.0


class ScriptError(RuntimeError):
    """A lifecycle script failed or could not be executed."""

    def __init__(
        self,
        script: str,
        message: str,
        *,
        returncode: int | None = None,
        stderr_tail: str = "",
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.script = script
        self.returncode = returncode
        self.stderr_tail = stderr_tail
        self.timed_out = timed_out


def build_env(extra: Mapping[str, str | None] | None = None) -> dict[str, str]:
    """Copy ``os.environ`` and apply ``extra`` (``None`` removes a key)."""

    env = os.environ.copy()
    for key, value in (extra or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[str(key)] = str(value)
    return env


def script_command(script: str) -> list[str]:
    """Return the argv used to run a lifecycle script."""

    if script.endswith(".sh"):
        return ["bash", script]
    if script.endswith(".py"):
        return [sys.executable, script]
    return [script]


def _tail(text: str | None, limit: int = 800) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def run_script(
    script: str,
    *,
    env: Mapping[str, str | None] | None = None,
    timeout: float = DEFAULT_SCRIPT_TIMEOUT_S,
    cwd: str | os.PathLike[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a lifecycle script to completion.

    Raises :class:`ScriptError` when the script is missing, times out, or
    exits with a non-zero status.
    """

    command = script_command(str(script))
    try:
        proc = subprocess.run(
            command,
            env=build_env(env),
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            start_new_session=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ScriptError(
            str(script),
            f"script {script!r} timed out after {timeout:g}s",
            stderr_tail=_tail(_decode(exc.stderr)),
            timed_out=True,
        ) from exc
    except OSError as exc:
        raise ScriptError(str(script), f"failed to run script {script!r}: {exc}") from exc
    if proc.returncode != 0:
        tail = _tail(proc.stderr) or _tail(proc.stdout)
        raise ScriptError(
            str(script),
            f"script {script!r} exited with code {proc.returncode}"
            + (f": {tail}" if tail else ""),
            returncode=proc.returncode,
            stderr_tail=tail,
        )
    return proc


def _decode(data: object) -> str | None:
    if data is None:
        return None
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def spawn_detached(
    script: str,
    *,
    env: Mapping[str, str | None] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    log_path: str | os.PathLike[str] | None = None,
) -> int:
    """Spawn a lifecycle script in a new session without waiting for it.

    Used to restore Strata quickly on cancellation.  Returns the child PID.
    """

    command = script_command(str(script))
    out_handle = None
    if log_path is not None:
        try:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            out_handle = open(log_path, "ab")
        except OSError:
            out_handle = None
    try:
        proc = subprocess.Popen(
            command,
            env=build_env(env),
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=out_handle if out_handle is not None else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if out_handle is not None else subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        raise ScriptError(str(script), f"failed to spawn script {script!r}: {exc}") from exc
    finally:
        if out_handle is not None:
            # The child inherited the descriptor; the parent can close it.
            try:
                out_handle.close()
            except OSError:  # pragma: no cover
                pass
    return proc.pid
