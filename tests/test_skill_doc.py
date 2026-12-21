"""The fairfetched skill (`~/.claude/skills/fairfetched/SKILL.md`) documents this package's
public surface to coding agents. It lives outside the repo, so a rename here cannot break it
loudly; these tests are the loud part. They skip where the skill is not installed, so CI and
other checkouts stay green.

Checked: every `fairfetched/.../*.py` path the skill names exists, and every `from fairfetched
... import ...` line in its code blocks imports.
"""

import ast
import importlib
import re
from pathlib import Path

import pytest


def skill_path() -> Path:
    """Where coding agents read this package's API from."""
    return Path.home() / ".claude" / "skills" / "fairfetched" / "SKILL.md"


def skill_text() -> str:
    """The skill's source, or a skip where it is not installed."""
    path = skill_path()
    if not path.exists():
        pytest.skip(f"skill not installed at {path}")
    return path.read_text()


def test_documented_module_paths_exist() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    documented = sorted(set(re.findall(r"`(fairfetched/[\w/]+\.py)", skill_text())))
    assert documented, "no module paths found: did the skill's format change?"

    missing = [path for path in documented if not (repo_root / path).exists()]
    assert not missing, (
        f"{skill_path()} names {missing}, which no longer exist. Update the skill in the "
        "same change that moved them, and refer to removed modules in dotted form."
    )


def test_documented_imports_resolve() -> None:
    lines = sorted(
        set(
            re.findall(
                r"^from fairfetched[\w.]* import .+$", skill_text(), re.MULTILINE
            )
        )
    )
    assert lines, "no import lines found: did the skill's format change?"

    missing = {}
    for line in lines:
        node = ast.parse(line).body[0]
        assert isinstance(node, ast.ImportFrom) and node.module
        module = importlib.import_module(node.module)
        if absent := [a.name for a in node.names if not hasattr(module, a.name)]:
            missing[node.module] = absent
    assert not missing, (
        f"{skill_path()} documents names that no longer exist: {missing}. Update the skill "
        "in the same change that renamed them."
    )


def test_skips_rather_than_fails_where_the_skill_is_absent(
    monkeypatch, tmp_path
) -> None:
    """The skip keeps CI and fresh checkouts green, so it is worth a test of its own."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(pytest.skip.Exception):
        skill_text()
