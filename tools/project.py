"""Test a clean plugin tree, or build an installable release archive."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "astrbot_plugin_dual_brain"
FILES = (
    "main.py", "background.py", "brain.py", "evaluate.py", "gate.py",
    "policy.py", "privacy.py", "router.py", "store.py",
    "metadata.yaml", "_conf_schema.json", "README.md",
)


def build():
    metadata = (ROOT / "metadata.yaml").read_text(encoding="utf8")
    version = re.search(r"^version:\s*(v\d+\.\d+\.\d+)\s*$", metadata, re.M)
    if not version or f"name: {NAME}" not in metadata.splitlines():
        raise ValueError("Check metadata.yaml")
    target = ROOT / "dist" / f"{NAME}-{version[1]}.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in FILES:
            archive.write(ROOT / filename, NAME + "/" + filename)
    print(target)


def test(core):
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        plugin = work / NAME
        plugin.mkdir()
        for filename in FILES:
            shutil.copyfile(ROOT / filename, plugin / filename)
        shutil.copyfile(ROOT / "tools/migrate_task.py", work / "migrate_task.py")
        shutil.copytree(ROOT / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__", "test-data-*"))
        env = dict(os.environ, ASTRBOT_ROOT=str(work), PYTHONUTF8="1")
        env.pop("PYTHONPATH", None)
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                        "-s", "tests", "-p", "test_core.py" if core else "test_*.py"],
                       cwd=work, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["core", "test", "build"])
    action = parser.parse_args().action
    if action == "build":
        build()
    else:
        test(action == "core")
