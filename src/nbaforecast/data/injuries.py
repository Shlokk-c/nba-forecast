"""The NBA's official injury report: who is listed Out, Doubtful, Questionable or Probable.

The league publishes it as a PDF several times a day (every 15 minutes this season) at
https://official.nba.com/nba-injury-report-2026-27-season/. Past reports stay online at
predictable addresses, back to the 2018-19 season:

    older seasons   .../Injury-Report_2023-01-10_05PM.pdf      (the 5:30 PM report)
    2026-27 on      .../Injury-Report_2026-11-28_05_00PM.pdf   (the 5:00 PM report)

Each report states its own publish time in its header, which is what we store. A
forecast may only use a report published at least 30 minutes before tip-off.

Reading the PDF: words are placed in columns by their horizontal position, using the
header row ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status",
"Reason"). A team or matchup is printed once and applies to the rows below it.
"""

import io
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
LISTING_URL = "https://official.nba.com/nba-injury-report-{label}-season/"
USER_AGENT = "nba-forecast (personal research project)"
EASTERN = ZoneInfo("America/New_York")
NEW_FORMAT_FROM = date(2026, 7, 1)   # 15-minute reports with "05_00PM" names start in 2026-27
FIRST_REPORT_DATE = date(2019, 3, 1)
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
MISSING_STATUSES = ("Out", "Doubtful")   # treated as not playing
HEADER_KEYS = {"date": "Game Date", "time": "Game Time", "matchup": "Matchup", "team": "Team",
               "player": "Player Name", "status": "Current Status", "reason": "Reason"}


def report_url(day: date, hour: int) -> str:
    """The report for `hour` o'clock (24-hour) on `day`, in that season's naming."""
    h12 = hour % 12 or 12
    ampm = "AM" if hour < 12 else "PM"
    if day >= NEW_FORMAT_FROM:
        return f"{BASE_URL}{day.isoformat()}_{h12:02d}_00{ampm}.pdf"
    return f"{BASE_URL}{day.isoformat()}_{h12:02d}{ampm}.pdf"


class ReportFetcher:
    """Downloads reports politely (one every `delay` seconds) and saves each one."""

    def __init__(self, cache_dir: Path, delay: float = 1.5, timeout: float = 30, opener=None, sleep=time.sleep,
                 clock=time.monotonic):
        self.cache_dir = cache_dir
        self.delay, self.timeout = delay, timeout
        self._open = opener or self._http_get
        self._sleep, self._clock = sleep, clock
        self._last = None
        self._lock = threading.Lock()
        self.downloads = 0

    def _wait_for_turn(self) -> None:
        """Requests start at least `delay` seconds apart, even with several in flight."""
        with self._lock:
            now = self._clock()
            start = now if self._last is None else max(now, self._last + self.delay)
            self._last = start
        if start > now:
            self._sleep(start - now)

    def _http_get(self, url: str) -> bytes | None:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):  # the NBA answers 403 for a report that doesn't exist
                return None
            raise

    def get(self, url: str, cache: bool = True) -> bytes | None:
        path = self.cache_dir / url.rsplit("/", 1)[-1]
        missing = path.with_suffix(".missing")
        if cache and path.exists():
            return path.read_bytes()
        if cache and missing.exists():
            return None
        self._wait_for_turn()
        body = self._open(url)
        with self._lock:
            self.downloads += 1
        if not cache:  # pages that change (the season's listing) are never saved
            return body
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if body is None:
            missing.touch()
            return None
        path.write_bytes(body)
        return body


@dataclass
class Report:
    published: datetime          # Eastern time, from the report's own header
    rows: pd.DataFrame           # game_date, matchup, team_name, player_name, status


def parse_report(pdf_bytes: bytes) -> Report:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        pages = [page.extract_words(keep_blank_chars=False, x_tolerance=1.5) for page in pdf.pages]
    return parse_pages(pages)


def parse_pages(pages: list[list[dict]]) -> Report:
    """Turn each page's positioned words ({"text", "x0", "top"}) into report rows."""
    rows, published, columns = [], None, None
    current = {"date": None, "matchup": None, "team": None}
    for words in pages:
        text = " ".join(w["text"] for w in words[:12])
        m = re.search(r"Injury Report:\s*(\d\d/\d\d/\d\d)\s+(\d\d:\d\d)\s*(AM|PM)", text)
        if m and published is None:
            published = datetime.strptime(" ".join(m.groups()), "%m/%d/%y %I:%M %p").replace(tzinfo=EASTERN)
        columns = _header_columns(words) or columns
        if columns is None:
            continue
        header_words = [w for w in words if w["text"] in ("Matchup", "Team")]
        header_top = min(w["top"] for w in header_words) if header_words else -1
        for line in _lines(words, header_top):
            joined = " ".join(w["text"] for w in line)
            if "Report:" in joined or re.search(r"Page\s*\d+\s*of\s*\d+", joined):
                continue  # page title or footer, not a row
            cells = {k: " ".join(w["text"] for w in line if _column(w["x0"], columns) == k) for k in columns}
            if cells.get("date") and re.match(r"\d\d/\d\d/\d{4}", cells["date"]):
                current["date"] = datetime.strptime(cells["date"][:10], "%m/%d/%Y").date().isoformat()
            if cells.get("matchup") and "@" in cells["matchup"]:
                current["matchup"] = cells["matchup"].replace(" ", "")
            if cells.get("team"):
                current["team"] = cells["team"]
            status = cells.get("status", "").split(" ")[0] if cells.get("status") else ""
            player = cells.get("player", "")
            if status in STATUSES and player and "NOT YET SUBMITTED" not in player.upper():
                rows.append((current["date"], current["matchup"], current["team"], player, status))
    if published is None:
        raise ValueError("No 'Injury Report: <date> <time>' header found")
    return Report(published, pd.DataFrame(rows, columns=["game_date", "matchup", "team_name", "player_name", "status"]))


def _header_columns(words) -> dict[str, float] | None:
    """Left edge of each column, from the header row's first word of each label."""
    # Early 2019-20 reports also have "Category" and "Previous Status" columns.
    firsts = {"date": ("Game", 0), "time": ("Game", 1), "matchup": ("Matchup", 0), "team": ("Team", 0),
              "player": ("Player", 0), "category": ("Category", 0), "status": ("Current", 0),
              "reason": ("Reason", 0), "previous": ("Previous", 0)}
    found: dict[str, float] = {}
    tops = [w["top"] for w in words if w["text"] in ("Matchup", "Reason")]
    if not tops:
        return None
    header = [w for w in words if abs(w["top"] - tops[0]) < 3]
    games = sorted((w for w in header if w["text"].startswith("Game")), key=lambda w: w["x0"])
    for key, (word, nth) in firsts.items():
        if word == "Game":
            if len(games) > nth:
                found[key] = games[nth]["x0"]
            continue
        match = [w for w in header if w["text"].startswith(word)]
        if match:
            found[key] = match[0]["x0"]
    return found if {"team", "player", "status"} <= found.keys() else None


def _column(x: float, columns: dict[str, float]) -> str | None:
    best = None
    for key, left in sorted(columns.items(), key=lambda kv: kv[1]):
        if x >= left - 3:
            best = key
    return best


def _lines(words, header_top: float) -> list[list[dict]]:
    """Group words into printed lines (same height on the page), below the header."""
    lines: list[list[dict]] = []
    for w in sorted((w for w in words if w["top"] > header_top + 3), key=lambda w: (w["top"], w["x0"])):
        if lines and abs(lines[-1][0]["top"] - w["top"]) < 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    return lines


def name_key(name: str) -> str:
    """'Bagley III, Marvin' and 'Marvin Bagley III' both become 'marvinbagleyiii'.

    This season's reports sometimes print a suffix with its own comma ("Udeh, Jr., Ernest").
    """
    if "," in name:  # split at the last comma: "Udeh, Jr., Ernest" -> "Ernest" + "Udeh, Jr."
        last, first = name.rsplit(",", 1)
        name = f"{first} {last}"
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()  # Schröder -> Schroder
    return re.sub(r"[^a-z]", "", plain.lower())


def nickname(team_name: str) -> str:
    """'Philadelphia 76ers' -> '76ers'; 'Portland Trail Blazers' -> 'blazers'."""
    return re.sub(r"[^a-z0-9]", "", team_name.lower().split()[-1]) if team_name else ""


def match_report(rows: pd.DataFrame, team_seasons: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Attach team_id (by nickname) and player_id (by name, within that team's players)."""
    if rows.empty:
        return rows.assign(team_id=pd.Series(dtype="Int64"), player_id=pd.Series(dtype="Int64"))
    season_of = lambda d: int(d[:4]) if int(d[5:7]) >= 7 else int(d[:4]) - 1
    names = {(r.season, nickname(r.team_name)): r.team_id for r in team_seasons.itertuples(index=False)}
    by_key = {(r.team_id, name_key(r.player_name)): r.player_id for r in players.itertuples(index=False)}
    any_team = {}
    for r in players.itertuples(index=False):
        any_team.setdefault(name_key(r.player_name), r.player_id)
    full = [(r.season, re.sub(r"[^a-z0-9]", "", r.team_name.lower()), r.team_id) for r in team_seasons.itertuples(index=False)]
    # team_seasons fills in as teams play, so a team has no row for a season until its first
    # game (on opening night, none do). Such a team is looked up under its latest earlier name.
    # Only teams with no row that season are looked up this way, so a finished season, where
    # every team has one, matches exactly as before.
    listed = {}
    for r in team_seasons.itertuples(index=False):
        listed.setdefault(r.season, set()).add(r.team_id)
    oldest_first = sorted(team_seasons.itertuples(index=False), key=lambda r: r.season)
    unlisted = {}

    def not_listed_yet(season):
        if season not in unlisted:
            latest = {}
            for r in oldest_first:
                if r.season < season and r.team_id not in listed.get(season, ()):
                    latest[r.team_id] = r.team_name
            unlisted[season] = list(latest.items())
        return unlisted[season]

    def team_for(d, t):
        if not d or not t:
            return None
        season = season_of(d)
        found = names.get((season, nickname(t)))
        text = re.sub(r"[^a-z0-9]", "", t.lower())
        if found is None:  # a name that wrapped onto two lines: "Minnesota" for "Minnesota Timberwolves"
            starts = [tid for s_, name, tid in full if s_ == season and text and name.startswith(text)]
            found = starts[0] if len(starts) == 1 else None
        if found is None:  # no game yet this season: the same two ways, by its latest earlier name
            earlier = not_listed_yet(season)
            same = [tid for tid, name in earlier if nickname(name) == nickname(t)]
            starts = [tid for tid, name in earlier if text and re.sub(r"[^a-z0-9]", "", name.lower()).startswith(text)]
            found = same[0] if len(same) == 1 else starts[0] if len(starts) == 1 else None
        return found

    out = rows.copy()
    out["team_id"] = [team_for(d, t) for d, t in zip(out["game_date"], out["team_name"])]
    out["player_id"] = [by_key.get((tid, name_key(p))) or any_team.get(name_key(p))
                        for tid, p in zip(out["team_id"], out["player_name"])]
    return out


EVENING, MIDDAY = 17, 11   # report hours used per game day; midday only when a game tips early
LEAD = timedelta(minutes=30)


def players_table(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT DISTINCT player_id, player_name, team_id FROM player_box", conn)


def store_report(conn, report: Report, team_seasons: pd.DataFrame, players: pd.DataFrame) -> int:
    rows = match_report(report.rows, team_seasons, players)
    published = report.published.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = [(published, r.game_date, None if pd.isna(r.team_id) else int(r.team_id), r.team_name,
             None if pd.isna(r.player_id) else int(r.player_id), r.player_name, r.status)
            for r in rows.itertuples(index=False) if r.game_date]
    with conn:
        conn.executemany("INSERT OR REPLACE INTO injury_reports VALUES (?,?,?,?,?,?,?)", data)
    return len(data)


EARLY_TIP_ET = 18  # a game tipping before 6 PM ET may start before the evening report is 30 minutes old


def backfill_urls(conn, first: date, last: date) -> list[str]:
    """The evening report for every game day, plus the 11 AM one on days with an early game."""
    days = conn.execute("""SELECT game_date, MIN(tip_utc) FROM games WHERE game_date BETWEEN ? AND ?
                           GROUP BY game_date ORDER BY game_date""", (first.isoformat(), last.isoformat())).fetchall()
    urls = []
    for day_text, first_tip in days:
        day = date.fromisoformat(day_text)
        urls.append(report_url(day, EVENING))
        if first_tip:
            tip_et = datetime.fromisoformat(first_tip.replace("Z", "+00:00")).astimezone(EASTERN)
            if tip_et.hour < EARLY_TIP_ET:
                urls.append(report_url(day, MIDDAY))
    return urls


def backfill(conn, fetcher: ReportFetcher, first: date, last: date, workers: int = 3, on_progress=None) -> dict:
    """Download every needed report (several in flight, but started at most one per
    `delay` seconds), then read and store them all. Saved reports are never re-downloaded."""
    urls = backfill_urls(conn, first, last)
    done = [0]

    def fetch(url):
        body = fetcher.get(url)
        done[0] += 1
        if on_progress:
            on_progress(done[0], len(urls))
        return url, body

    with ThreadPoolExecutor(max_workers=workers) as pool:
        bodies = list(pool.map(fetch, urls))
    team_seasons = pd.read_sql_query("SELECT season, team_id, team_name FROM team_seasons", conn)
    players = players_table(conn)
    stats = {"reports_wanted": len(urls), "reports": 0, "missing": 0, "rows": 0, "unreadable": 0}
    for url, body in bodies:
        if body is None:
            stats["missing"] += 1
            continue
        try:
            stats["rows"] += store_report(conn, parse_report(body), team_seasons, players)
            stats["reports"] += 1
        except Exception:
            stats["unreadable"] += 1
    return stats


def fetch_latest(conn, fetcher: ReportFetcher, season_label: str) -> Report | None:
    """Today's newest report, stored like the others. Returns None if none is listed."""
    url = latest_report_url(fetcher, season_label)
    if not url:
        return None
    body = fetcher.get(url)
    if body is None:
        return None
    report = parse_report(body)
    team_seasons = pd.read_sql_query("SELECT season, team_id, team_name FROM team_seasons", conn)
    store_report(conn, report, team_seasons, players_table(conn))
    return report


def latest_report_url(fetcher: ReportFetcher, season_label: str) -> str | None:
    """The newest report listed on this season's official page (one request)."""
    body = fetcher.get(LISTING_URL.format(label=season_label), cache=False)
    if not body:
        return None
    links = re.findall(r"https://ak-static\.cms\.nba\.com/referee/injury/[^\"']+\.pdf", body.decode("utf-8", "ignore"))
    return links[-1] if links else None
