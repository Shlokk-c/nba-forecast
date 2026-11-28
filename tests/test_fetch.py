import pandas as pd
import pytest

from nbaforecast.data.fetch import Fetcher, FetchError


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def __call__(self):
        return self.now


def ok_caller(kind, label, season_type, timeout):
    return pd.DataFrame({"GAME_ID": ["0022400062"], "PTS": [110]})


def test_saved_response_is_reused(tmp_path):
    calls = []
    f = Fetcher(tmp_path, delay_seconds=0, caller=lambda *a: calls.append(a) or ok_caller(*a), sleep=lambda s: None)
    df1, cached1 = f.get("team_log", "2024-25")
    df2, cached2 = f.get("team_log", "2024-25")
    assert (cached1, cached2) == (False, True)
    assert len(calls) == 1
    assert df2["GAME_ID"].iloc[0] == "0022400062", "leading zeros survive the cache"


def test_refresh_downloads_again(tmp_path):
    calls = []
    f = Fetcher(tmp_path, delay_seconds=0, caller=lambda *a: calls.append(a) or ok_caller(*a), sleep=lambda s: None)
    f.get("team_log", "2024-25")
    f.get("team_log", "2024-25", refresh=True)
    assert len(calls) == 2


def test_waits_between_requests(tmp_path):
    clock = Clock()
    f = Fetcher(tmp_path, delay_seconds=1.5, caller=ok_caller, sleep=clock.sleep, clock=clock)
    f.get("team_log", "2023-24")
    f.get("team_log", "2024-25")
    assert clock.sleeps == [1.5]


def test_retries_with_growing_waits_then_succeeds(tmp_path):
    clock = Clock()
    attempts = []

    def flaky(*a):
        attempts.append(1)
        if len(attempts) < 3:
            raise TimeoutError("slow server")
        return ok_caller(*a)

    f = Fetcher(tmp_path, delay_seconds=0, max_retries=4, caller=flaky, sleep=clock.sleep, clock=clock)
    f.get("team_log", "2024-25")
    assert len(attempts) == 3
    assert clock.sleeps == [5, 10]


def test_gives_up_with_a_clear_error(tmp_path):
    def down(*a):
        raise ConnectionError("no route")

    f = Fetcher(tmp_path, delay_seconds=0, max_retries=2, caller=down, sleep=lambda s: None)
    with pytest.raises(FetchError, match="Saved data is safe"):
        f.get("team_log", "2024-25")
