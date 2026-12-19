"""CLI tables honour COLUMNS on dumb terminals (TERM=dumb)."""

from __future__ import annotations

import re
from pathlib import Path

from typer.testing import CliRunner

from evalforge.cli.main import app

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _visible_width(output: str) -> int:
    return max(len(ANSI.sub("", line)) for line in output.splitlines() if line.strip())


def _seeded_db(tmp_path: Path) -> str:
    db_url = f"sqlite:///{tmp_path / 'dumb.db'}"
    res = runner.invoke(app, ["seed", "--db-url", db_url])
    assert res.exit_code == 0, res.output
    return db_url


def test_list_runs_uses_columns_when_term_is_dumb(tmp_path: Path):
    db_url = _seeded_db(tmp_path)

    wide = runner.invoke(app, ["list-runs", "--db-url", db_url], env={"COLUMNS": "160"})
    dumb = runner.invoke(
        app, ["list-runs", "--db-url", db_url], env={"COLUMNS": "160", "TERM": "dumb"}
    )
    assert wide.exit_code == 0 and dumb.exit_code == 0

    assert _visible_width(dumb.stdout) > 80
    assert _visible_width(dumb.stdout) == _visible_width(wide.stdout)


def test_dumb_terminal_without_columns_keeps_default_width(tmp_path: Path):
    db_url = _seeded_db(tmp_path)
    res = runner.invoke(
        app, ["list-runs", "--db-url", db_url], env={"TERM": "dumb", "COLUMNS": ""}
    )
    assert res.exit_code == 0
    assert _visible_width(res.stdout) <= 80
