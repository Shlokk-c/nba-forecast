"""The commands the docs tell you to run. Every `nba ...` in the README and in the automatic
update's walkthrough must be a real command with options it really has, so a renamed command
or option fails here instead of in a reader's terminal. And the README's Start here and Setup
steps must work as copied: each `nba` there has `uv run` in front.

The commands are read from the docs' code: inline `code`, and each line of a fenced block (a
`#` starts a comment there). A command can follow `uv run`, `&&` or other words ("run nba
update before 6:30 PM CST"). Words that aren't options are left alone: arguments such as LAL,
option values such as margin2, and the rest of a sentence. `nba ...` is a placeholder.
"""

import re
from functools import cache
from pathlib import Path

import typer.main

from nbaforecast import cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "docs/walkthroughs/automatic-update.md"]
FENCE = re.compile(r"^```[^\n]*\n(.*?)^```", flags=re.S | re.M)


@cache
def nba():
    """The `nba` command as click sees it: its commands, and theirs (`nba auto ...`), with their options."""
    return typer.main.get_command(cli.app)


def code_in(text: str) -> list[str]:
    """The code in a Markdown text: each line of its fenced blocks, comments cut, then each inline span."""
    lines = [line.split("#")[0] for block in FENCE.findall(text) for line in block.splitlines()]
    return lines + re.findall(r"`([^`\n]+)`", FENCE.sub("", text))


def commands_in(code: str) -> list[tuple[list[str], list[str]]]:
    """Each `nba` command in a piece of code, as (the words before `nba`, the words after it):
    'uv sync && uv run nba update' gives [(['uv', 'run'], ['update'])]."""
    found = []
    for part in re.split(r"&&|;|\|", code):
        words = part.split()
        if "nba" in words:
            at = words.index("nba")
            found.append((words[:at], words[at + 1:]))
    return found


def section(text: str, heading: str) -> str:
    """A '## ' section of a Markdown text, up to the next one."""
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    assert match, f"no '## {heading}' section"
    return match.group(1)


def problem_with(words: list[str]) -> str | None:
    """Why `nba <words>` isn't a real command with those options, or None when it is (or when it's
    the `nba` or `nba ...` placeholder)."""
    if not words or words[0].startswith("..."):
        return None
    command, rest = nba(), list(words)
    while hasattr(command, "commands"):   # `nba`, then `nba auto`: the next word names a command
        if not rest:
            return "no command named"
        if rest[0] == "--help":   # `nba --help`, `nba auto --help`: every level has its help
            return None
        name = rest.pop(0)
        if name not in command.commands:
            return f"no command {name!r}"
        command = command.commands[name]
    options = {"--help"} | {o for p in command.params for o in [*p.opts, *p.secondary_opts]}
    unknown = [w.split("=")[0] for w in rest if w.startswith("--") and w.split("=")[0] not in options]
    return f"no option {', '.join(unknown)}" if unknown else None


def test_the_checker_catches_a_wrong_command_or_option():
    # Otherwise the test below could pass by never finding anything wrong.
    assert problem_with(["games", "LAL"]) is None
    assert problem_with(["auto", "run", "--dry-run", "--at", "2026-12-04T23:00:00Z"]) is None
    assert problem_with(["update", "before", "6:30", "PM", "CST."]) is None   # inside a notice
    assert problem_with(["...", "command"]) is None
    assert problem_with(["updates"]) == "no command 'updates'"
    assert problem_with(["auto", "start"]) == "no command 'start'"
    assert problem_with(["auto"]) == "no command named"
    assert problem_with(["update", "--save-later"]) == "no option --save-later"


def test_every_nba_command_in_the_docs_exists():
    wrong, found = [], set()
    for doc in DOCS:
        for code in code_in((ROOT / doc).read_text()):
            for _, words in commands_in(code):
                found.add(" ".join(words[:2]))
                problem = problem_with(words)
                if problem:
                    wrong.append(f"{doc}: nba {' '.join(words)}: {problem}")
    assert not wrong, "\n".join(wrong)
    # The reading found the commands, so the check above had something to check.
    assert {"update", "today", "dashboard", "log", "auto install", "auto run", "games LAL"} <= found


def test_start_here_and_setup_work_as_copied():
    readme = (ROOT / "README.md").read_text()
    for heading in ("Start here", "Setup"):
        commands = [c for code in code_in(section(readme, heading)) for c in commands_in(code)]
        assert commands, f"no nba command under '## {heading}'"
        bare = [" ".join(words) for before, words in commands if before[-2:] != ["uv", "run"]]
        assert not bare, f"'## {heading}' shows nba without uv run in front: {bare}"
    # Start here's three steps: set up (the download and the injury reports), each day, the dashboard.
    start = {" ".join(words) for code in code_in(section(readme, "Start here")) for _, words in commands_in(code)}
    assert {"update", "injuries --backfill", "dashboard"} <= start
