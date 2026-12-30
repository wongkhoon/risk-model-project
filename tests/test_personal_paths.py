# Synthetic inputs only.
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from check_personal_paths import hits

win = ("D:" + "/" + "Users/Canary/data").replace("/", "\\")
samples = [win, win.replace("\\", "\\\\"), win.lower().replace("\\", "/")]
samples += ["E:" + "/One" + "Drive - Example/x", "/" + "Users/a/x", "/" + "home/a/x"]
samples += ["/mnt/d/" + "Users/a/x"]


@pytest.mark.parametrize("value", [s.encode() for s in samples] + [win.encode("utf16")])
def test_path(value):
    assert hits(value) == 1


def test_safe():
    assert hits(b"$PSScriptRoot/x\n%USERPROFILE%\\x\n./data\nhttps://api.example/users/a") == 0


def test_staging():
    # In the local rehearsal, use a sibling so the hook resolves the same interpreter.
    root = Path(__file__).resolve().parents[1]
    probe = os.getenv("PMR_TEST_HOOK") == "1"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    with tempfile.TemporaryDirectory(dir=root.parent if probe else None) as folder:
        d = Path(folder)
        env["GIT_CEILING_DIRECTORIES"] = str(d.parent)

        def run(*args):
            return subprocess.run(args, cwd=d, env=env, capture_output=True)

        script = "check_personal_paths.py"
        shutil.copy(root / script, d)
        scan = [sys.executable, "-I", "-B", script]
        assert run(*scan).returncode == 2
        run("git", "init", "-q", "--template=").check_returncode()
        if probe:
            hook = Path(".git/hooks/pre-commit")
            (d / hook.parent).mkdir(exist_ok=True)
            shutil.copy(root / hook, d / hook)
            scan = ["git", "hook", "run", "pre-commit"]
        f = d / "test input.txt"
        for staged, local, code in [(win, "ok", 1), ("ok", win, 0)]:
            f.write_text(staged)
            run("git", "add", f.name).check_returncode()
            f.write_text(local)
            p = run(*scan)
            assert p.returncode == code
            msg = p.stdout + p.stderr
            assert b"Canary" not in msg and f.name.encode() not in msg
            if code:
                assert b"Matching lines 1 | Files 1" in msg
        run("git", "rm", "--cached", "-f", f.name).check_returncode()
        assert run(*scan).returncode == 0
