# After the plan: the automatic update

How `nba auto install` decides when to run, what a run does, and what happens on the days that go wrong. The examples use the real 2026-27 schedule as it was stored on Dec 2, 2026.

Times are Eastern (ET), the NBA's clock: a game's date is its Eastern date. The job's own messages also show the Mac's time. On a Mac set to Central time, 6:30 PM ET shows as 5:30 PM CST.

## Try it

```bash
uv run nba auto run --dry-run                           # what a check would decide right now, and why
uv run nba auto run --dry-run --at 2026-12-04T23:00:00Z # ...or at another moment (UTC)
uv run nba auto install --dry-run                       # the launchd plist and the steps, with nothing written
uv run nba auto install                                 # turn it on (after committing on main)
uv run nba auto status                                  # today in full: games, saves, the backup, tries, problems
uv run nba auto notify-test                             # one test notification
uv run nba auto remove                                  # turn it off (data/auto, its record, is kept)
```

A dry run downloads nothing, writes nothing and starts nothing. At 6 PM ET on Dec 4, from a checkout committed on main, it says:

```text
Dry run at 6:00 PM ET on Fri Dec 4 (5:00 PM CST). Nothing is downloaded, written or started.
Today (ET): Fri Dec 4 · 2 game(s) · first tip 7:00 PM ET (6:00 PM CST) · 0 saved by elo and margin
Tries today: none (at most 4)
Backup today: 2 of 2 game(s) saved at 11:00 AM CST
Decision: lock. 2 open; first tip 7:00 PM ET; lock run 1 of 4.
A lock run downloads, runs the data checks, fetches the injury report and saves once an injury report from the last 60 minutes is in (or at its last chance).
Git guard: committed on main.
```

With uncommitted changes, or on another branch, the last line says the run would be skipped instead (see [the git guard](#the-git-guard)). The `Backup today` line is the noon backup save's ([The backup save](#the-backup-save)).

## Why it exists

Each game's regular forecast is saved once, by the first lock run (or `nba update`) before tip-off, and never edited. So when that run happens matters (the [backup save](#the-backup-save) is kept apart):

- **Too early, and it misses the injury report.** On Dec 2, a manual `nba update` started at 11:13 PM CST, which was already 12:13 AM ET on Dec 3. It would have saved Dec 3's forecasts for good, with the previous night's injury report. It saved nothing only because a late Dec 2 game, MIN @ LAC, was still being played.
- **Too late, and the games have started.** A forgotten day leaves no forecasts at all.
- **The right time moves.** Of the 118 game days left after Dec 3, 32 start before 5 PM ET. Christmas tips at noon, and some Sundays start at 12:30 PM or earlier.

The automatic update runs at the right time every day, reading the start time from the stored schedule.

## How a check decides

launchd starts a check every 15 minutes (`launchd.py`). A check reads the database and `data/auto/runs.jsonl`, and `decide()` in `autorun.py` picks one of four things for today's Eastern date, D:

- **Lock run.** A game dated D is still *open*: it tips later than now, and elo or the main model hasn't saved a forecast for it. The challenger doesn't count, so a margin2 failure never keeps a day open. Lock runs may start an hour before the first open tip, and never before 8:00 AM ET. A lock run does what `nba update` does (download, data checks, injury report, models) and saves every game of D that hasn't tipped, as a run by hand would.
- **Backup.** An open game has no backup yet from elo or the main model, and the lock window hasn't opened. From 12:00 PM ET (or 4 hours before an earlier first tip), the same download and models save every open game to a table of their own, used only for a game the lock runs miss. See [The backup save](#the-backup-save).
- **Refresh.** No game is open on D. One download from 10 AM ET, if nothing was downloaded since midnight ET and D+1 has no games stored. A refresh never saves forecasts. A refresh cut short (no answer, a busy database, a time limit, sleep) goes again at a later check: the part it downloaded before stopping doesn't count as today's download.
- **Wait.** Anything else, which is almost every check.

**The limits.** At most 4 tries a day, lock runs and refreshes together, at least 10 minutes apart. The backup save has 2 tries of its own: it counts for the 10 minutes, not for the 4, and never ends the day's lock runs. Only these end the day's lock runs early:

- a recent game with no final score (`stale`);
- midnight ET (`day_over`);
- a second run that failed its data checks, found the download wrong, or crashed, in any mix.

A run that saved, refreshed or found nothing open never ends the day. Neither does a failed download: a later check tries again, within the 4 tries.

**The injury report.** A run saves once the database holds a report published in the last 60 minutes, on D, that lists at least one of D's games. Without one, the run holds off (`deferred_no_report`) and a later check tries again. The *last chance* saves anyway. That's the 4th try, or a try after which the next check, 15 minutes later, would come less than 35 minutes before the first tip. A report counts for a game only if it was published at least 30 minutes before tip-off, and a run takes about 5 minutes.

## A normal day: Thu Dec 3

Games at 7:30, 8:00 and 10:00 PM ET.

- **Until noon, every check waits:** `3 open; first tip 7:30 PM ET; runs from 6:30 PM ET (5:30 PM CST); backup from 12:00 PM ET (11:00 AM CST)`.
- **12:00 PM ET, the backup save:** the same download, data checks, injury report and models as a lock run, saving all three games to the backup table, in case the evening save never happens.
- **From 12:15 PM ET, every check waits again:** `3 open; first tip 7:30 PM ET; runs from 6:30 PM ET (5:30 PM CST); backup saved`.
- **6:15 PM ET:** the window opens in 15 minutes. This check keeps the Mac awake (`caffeinate -i`, capped at about 51 minutes) and sleeps until 6:30, so a Mac on battery can't doze through the start. A closed lid still sleeps it: see [Keep the Mac awake](#keep-the-mac-awake).
- **6:30 PM ET, lock run 1 of 4,** started by the 6:15 check when it wakes: download, data checks, the injury report, then the models. The newest report is under an hour old, so all three games are saved by elo, margin and margin2. These regular saves are the ones graded; the backups go unused.
- **6:45 PM ET:** nothing is open, and Dec 4 has games stored, so there's no refresh either: it waits. No notification: a normal day sends none.

`nba auto status` then shows `Saved: elo, margin and margin2 3 of 3 at 5:31 PM CST` and `Backup: 3 of 3 game(s) saved at 11:00 AM CST`, and the dashboard's sidebar row says `saved 6:31 PM ET · 3/3` in green (in Eastern time, like the rest of the page). Models that saved at different times, or saved fewer games, get a part each: `Saved: elo and margin 6 of 6 at 1:55 PM CST · margin2 4 of 6 at 2:37 PM CST` (Dec 13, below).

## A deferral, then the last chance

Same day, but at 6:30 PM ET the newest report with Dec 3's games was published at 5:00 PM ET, 90 minutes earlier.

- **6:30 PM ET:** `deferred_no_report`. Nothing is saved, and a deferral doesn't end the day.
- **6:45 PM ET:** this is the last chance. 6:45 plus 15 minutes is 7:00, past 6:55 PM ET, which is 35 minutes before the 7:30 tip. The run fetches the report again and saves either way:
  - if a newer report is in, it saves normally;
  - if not, it saves with what there is and sends one notice: `Dec 3 saved, but without a current injury report (newest: Dec 3, 5:00 PM ET).`

## A noon tip: Fri Dec 25

Games at 12:00, 2:30, 5:00, 8:00 and 10:30 PM ET.

- **Thu Dec 24 has no games,** but no refresh runs, because Dec 25's games are already stored. A refresh on Christmas Eve would make Christmas's data look fresh overnight, and Christmas's own lock run downloads anyway.
- **From midnight, the checks on Dec 25 wait:** `5 open; first tip 12:00 PM ET; runs from 11:00 AM ET (10:00 AM CST); backup from 8:00 AM ET (7:00 AM CST)`. The 8:00 AM ET check runs the backup save, 4 hours before the noon tip. The 10:45 AM ET check stays awake and sleeps until the window opens.
- **11:00 AM ET, lock run 1:** all five games are saved if a report published since 10:00 AM ET is in.
- **11:15 AM ET:** if that run deferred, this one is the last chance (11:15 plus 15 minutes is past 11:25) and saves all five.

The same rule gives a 9:30 AM ET start for the 10:30 AM ET game on Sun Jan 17, 2027. Tip times are stored in UTC and read on each date's Eastern clock, so the day the clocks go forward (Sun Mar 14, 2027) changes nothing: its noon tip still opens the window at 11:00 AM ET.

## The Mac was asleep

**Woken at 7:40 PM ET on Dec 3.** launchd runs the missed check as soon as the Mac wakes.

- The 7:30 game has tipped, so it can't be saved.
- The 8:00 and 10:00 PM games are open. This is their last chance (7:40 plus 15 minutes is past 7:25), so the run saves both.
- The noon backup has the 7:30 game, so it's graded on that backup. The dashboard row shows `saved 7:41 PM ET · 2/3 · backup 1` in amber, and `nba status` and `nba today` say `Dec 3: 2 of 3 games saved at 6:41 PM CST; 1 tipped before the regular save and is graded on the backup`.
- Had the Mac slept through noon too, there would be no backup: the row would show `missed 1 of 3`, and the line `Dec 3: 2 of 3 games saved; 1 tipped before they could be`.

**Woken at 8:10 PM ET instead.** Only the 10:00 PM game is open. If it has no backup yet (the Mac slept through noon too), this check runs the backup save for it, since its window is still more than 30 minutes away. Then the checks wait until 9:00 PM ET, and save it.

**Asleep during the run: Sun Dec 13, 2026.** Six games, the first at 3:00 PM ET (2:00 PM CST). The lock run started at 1:29 PM CST and ended at 2:37 PM CST, but its own clock, which stops while the Mac sleeps, counted 66 seconds of work: the Mac slept through most of it. elo and margin saved all six games at 1:55 PM CST. margin2, which saves when its own build finishes, saved at 2:37 PM CST, after the 2:00 and 2:30 PM CST games had tipped, so it has 4 of the 6. Those 4 came 42 minutes after margin's, but both saves fall inside the run's start and end, so the head-to-head counts them as one run and compares them. No game went unsaved, so nothing is red, but the day reads amber:

```text
Today, Sun Dec 13 (ET): 6 game(s) · first tip 3:00 PM ET (2:00 PM CST) · 6 saved by elo and margin
  Saved: elo and margin 6 of 6 at 1:55 PM CST · margin2 4 of 6 at 2:37 PM CST
  Backup: not needed (every game saved)
  Tries: 1 of 4 · 1:29 PM CST lock saved (7 requests, 66 s of work over 1 h 8 min: the Mac slept)
```

The dashboard row says `saved 2:55 PM ET · 6/6 · margin2 4/6` in amber, and `nba status` and `nba today` say `Dec 13: 6 of 6 games saved at 1:55 PM CST; margin2 saved 4 of 6 at 2:37 PM CST (2 tipped before it saved)`. When margin2 saves every game but in another run (more than 15 minutes after margin, and not inside one automatic run), the row ends `margin2 late` instead, and the line adds `in another run, more than 15 min after margin, so those 6 are left out of the head-to-head`. The `Last game days` line marks such a day too, and that the Mac slept through it: `Dec 13 6/6 (margin2 4/6, Mac asleep)`. With margin2 turned off in `config.yaml`, its saves are neither shown nor counted.

**Lid opened at 12:20 AM ET on Dec 4.** Dec 3 is over in Eastern time, so D is now Dec 4. Its first tip is 7:00 PM ET, so the checks wait for the noon backup, then for the window at 6:00 PM ET. Nothing is saved with an overnight injury report.

A run still going at midnight ET saves nothing: it's told which day it's for, and the lock step refuses once that day is over.

## Keep the Mac awake

No check runs while the Mac sleeps, and the `caffeinate -i` a check holds only stops idle sleep. So on a game day, keep the Mac plugged in, with the lid open, from when the window opens (an hour before the first game) until the first tip-off. For the [backup save](#the-backup-save) it also needs to be awake for a few minutes at some point between the backup's start (12:00 PM ET, 11:00 AM CST, on most days: the `Backup:` and `Next:` lines of `nba auto status` give the time) and half an hour before the window. No check stays awake waiting for the backup, as the 6:15 check does for the window.

- **A closed lid** sleeps a laptop with no external display, on power or battery, and no `caffeinate` flag stops that.
- **On battery,** the Mac sleeps on its own soon after the screen goes dark (5 minutes after its last use, on this Mac), even with the lid open, unless an app is holding it awake. So it can be asleep before the check that would have held it. On power this Mac never sleeps on its own (`pmset -g custom` shows `sleep 0` under AC Power), so plugged in with the lid open it stays awake, even once the screen goes dark.
- **Dec 12 and Dec 13, 2026** were both on battery, with the lid closed through the lock run (`pmset -g log`). The Mac woke for a few seconds at a time, and each run crept forward in those wakes:
  - **Sat Dec 12:** the lock run started at 3:38 PM CST, 22 minutes before the first tip, and saved at 5:27 and 5:35 PM CST, after Milwaukee at Memphis had tipped, so each model has 7 of the 8 games.
  - **Sun Dec 13:** elo and margin saved at 1:55 PM CST, 5 minutes before the first tip. margin2 saved 42 minutes later, after 2 games had tipped, in the same run, so the head-to-head compares them ([above](#the-mac-was-asleep)).
- **Thu Dec 17, 2026** was the same: lid closed on battery from 3:02 PM CST. The first run waited while the two 7:00 PM ET games tipped, and the second ran the models while the 9:00 PM ET game tipped, so the day has 0 of 3. Such a run is now recorded as `tipped` (`2 games from 7:00 PM ET (6:00 PM CST) tipped before this run could save them; ...`), never as `saved` or a quiet `not_open_yet`, and its end record says how long the Mac slept (`slept`, in minutes: the run's wall-clock time less its own clock's). One `missed` notice goes out that evening. A `tipped` run counts as a try like any other, and the games still open after it get the same tries as before.
- **`nba auto status`** marks a past day that missed games while its runs slept, and says why under the list:

  ```text
  Last game days: Dec 18 12/12 · Dec 17 0/3 (Mac asleep) · Dec 16 13/13 · Dec 15 1/2 (Mac asleep) · ...
    Missed games: Dec 17, Dec 15: the Mac slept through saving. Keep the Mac awake with the lid open, ideally plugged in, from when saving starts until it finishes.
  ```

  A past miss isn't listed under `Problems:`, which is for what needs doing now.

The backup save, next, keeps such games graded when it ran earlier that day.

## The backup save

On a game day the automatic update also saves every open game earlier, as a backup, in case the regular save before tip-off never happens.

- **When.** From 12:00 PM ET (`auto.backup_hour_et`), or 4 hours before the first open tip when that's earlier, and never before 8:00 AM ET. Dec 3's backup runs at noon; a 2:30 PM ET first tip backs up at 10:30 AM. Christmas's noon tip backs up at 8:00 AM ET, three hours before its window opens at 11:00 AM. No backup starts within 30 minutes of the window: the lock run is coming.
- **What it does.** The same download, data checks, injury report and models as a lock run. It saves every open game to a table of its own, `backup_predictions`, insert-only like the prediction log. It doesn't hold off for a newer injury report: the lock run reads the newest one later.
- **Its tries.** 2 of its own, apart from the day's 4, and at least 10 minutes after any other try. A backup never ends the day's lock runs. One that finds a recent game without a final score, fails its data checks or finds the download wrong stops the backups for that day.
- **Which forecast counts.** A game's forecast is the regular save when there is one. The backup is used only for a game and model with no regular save, and only once the game has tipped: until then the regular save may still come, so on a normal day a backup is never shown as a game's forecast or result, only counted: on the `Backup:` line, and in `nba today`'s `Locked for Dec 20: elo 0/10 (backup 10) · ...` until the lock run saves. Which one is graded depends only on which saves exist, never on a result. `nba log` and `nba today` mark such a game `(backup)`, and the dashboard's badge reads `● backup saved before tip-off, 12:01 PM ET`.
- **The switch rule isn't affected.** Only regular saves count toward its 500 shared games. A regular save is never paired with a backup. Two backups are compared only with each other, on a line of their own under the head-to-head in `nba log` and on the dashboard: `Backup saves (not counted toward the switch rule): margin vs margin2 on ...`.
- **What `nba auto status` shows.** A `Backup:` line under the day's saves: `Backup: from 12:00 PM ET (11:00 AM CST)` in the morning, `Backup: running since 10:02 AM CST` while it runs, `Backup: 3 of 3 game(s) saved at 11:00 AM CST` once it ran (the time it saved), `Backup: due now (the git guard skips it: uncommitted changes in src)` when uncommitted code holds it back, `Backup: off (auto.backup: false)` when turned off. The `Next:` line gives the next game day's backup too: `Next: Tue Dec 22 · 3 game(s) · backup from 12:00 PM ET (11:00 AM CST) · runs from 6:00 PM ET (5:00 PM CST)`. The `Tries:` line counts only lock runs and refreshes, and a backup that failed never turns the day to `retrying` or `not saved`. A day graded partly on the backup reads amber (`saved 7:41 PM ET · 2/3 · backup 1`), and when margin2's own backup has a game margin saved and margin2 didn't, its line ends `its backup has the game margin saved and it didn't, so it is still graded`. `Last game days` counts the games the backup filled in, for every model, and a day it filled in completely isn't under `Missed games`: Dec 20, 2026 reads `Dec 20 10/10 (1 from the backup, margin2 2 from the backup, Mac asleep)`.
- **A backup that runs long.** If the Mac sleeps in the middle of a backup, the backup finishes when the Mac wakes, and the same check then decides again: a lock run that is due starts at once, and a window that opens within 17 minutes is waited for, awake, as a check of its own would. launchd starts no check while one is running, so the lock run doesn't wait for the next quarter hour. Meanwhile `nba auto status` reads `Backup: running since 10:02 AM CST` (a lock run still going reads `lock running` on the `Tries:` line), and the dry run `a backup run has been going since 11:02 AM ET`: the check running it holds the run lock, so the status and the dry run never take it for a run cut off, or a backup due again (a check run by hand with `nba auto run` still finds the lock busy and records a skip, as before; a dry run with `--at` reads the records alone). Dec 20 and 21, 2026's backups each took about 95 minutes, the Mac asleep and the run carried forward by Power Nap's few-second wakes.
- **No notice of its own.** The lock runs still save the day, and their notices say when they don't. A backup the git guard skips is recorded, but sends no notice and doesn't turn the day red: the lock run's own skip, if the code is still uncommitted then, sends the day's notice. A notice that names missed games says what the backup has of the ones that tipped, for every model it names, margin2 too: `... The backup saved earlier today has both games that tipped, so they are still graded.` (or `has 1 of the 2 games that tipped, so that one is still graded`), and whose, when it has some models' games and not others': `... has elo's and margin's, so those are still graded, but not margin2's.`

**Dec 17, 2026.** The lid was closed on battery from 3:02 PM CST, and the day ended with 0 of 3 games saved ([above](#keep-the-mac-awake)). A backup at noon ET (11:00 AM CST) would have run before the lid closed, and all 3 games would have been graded. A study of the data found that the 5 games lost since Dec 12 would all have been saved.

**Dec 20, 2026: the first live backup.** The Mac was asleep, with Power Nap's few-second wakes. The 10:02 AM CST check ran in one of them and started the backup, which crept forward the same way and saved all 10 games for every model by 11:35 AM CST. The lock run started at 1:19 PM CST and slept 76 of its 77 minutes: elo and margin saved at 2:16 PM CST, after the 3:00 PM ET game tipped, and margin2 at 2:37, after the 3:30 one too. The notice it sent at 2:37 PM CST ended `The backup saved earlier today has both games that tipped, so they are still graded.` (in the words it uses now). Every game is graded for every model; the head-to-head compares the 8 games both regular saves have, and the backup line the other 2.

A backup can miss injury news from the afternoon, so it's no substitute for the regular save: keep the Mac awake for the window as before. `auto.backup: false` in `config.yaml` turns it off, and `auto.backup_hour_et` (8 to 16) moves its noon hour.

## Days that change: the NBA Cup knockouts

The schedule downloaded on Dec 2 lists two Cup semifinals on Tue Dec 8 without their teams, at a 12:00 AM ET placeholder time. A game without both teams isn't stored, so Dec 8 has no stored games yet.

- **Fri Dec 4 to Mon Dec 7 have games,** and each evening's lock run downloads the schedule. Once the quarterfinals (Dec 4 and 5) decide the semifinal teams, the next download stores both semifinals.
- **If a semifinal is still at the placeholder time on Dec 8,** it counts as tipped, so it isn't open. With nothing open on Dec 8 and no games stored for Dec 9, the 10 AM ET refresh downloads again and picks up the real times, if the NBA has posted them by then.
- **Once the real times are stored,** the semifinals are open, and their lock run starts an hour before the first one. The refresh was try 1 of 4 and the lock run is try 2: a refresh never ends the day.

A real time posted only after that 10 AM refresh isn't picked up automatically: run `nba update` once it's out. It stores the real time, saves at once if the window is already open, and otherwise leaves the save to the job's run an hour before the tip. `--save-now` would save at once, possibly hours early, with an older injury report.

The Cup final (Fri Dec 11, 8:00 PM ET) is stored by the first download after the semifinals, Dec 10's lock run. Dec 9 has no games but no refresh either, because Dec 10's games are stored and that day's run downloads. If Dec 10's run doesn't happen (in 2026 the job was switched on only after Dec 10's games had tipped off), nothing downloads on Dec 11 either, because Dec 12's games are stored: run `nba update` on Dec 11, and the job saves the final from 7:00 PM ET.

In the offseason (no game stored within 7 days), the refresh runs once a week instead, so the new season's schedule arrives on its own.

## When something goes wrong

Every outcome goes into `data/auto/runs.jsonl`, and every run's output into `data/auto/logs/<date>.log`. A notice is sent at most once a day per kind, and only when something needs a look:

| What happened | The notice |
|---|---|
| Two lock runs didn't save (stats.nba.com down at 6:30 and 6:45 PM ET) | `Dec 3 forecasts aren't saved yet: stats.nba.com didn't answer (5:30 PM CST and 5:45 PM CST). Next try 6:00 PM CST. To be sure, run nba update before 6:30 PM CST.` |
| A lock run didn't save, and no automatic try can start 10 minutes or more before a game still to tip | The same notice, ending `No more automatic tries in time today: run nba update before ...` |
| A lock run didn't save, and the next automatic try comes too late for a game (Christmas: the Mac wakes at 11:50 AM ET, that try fails, and the next can start only at 1:30 PM ET, in the 2:30 game's window) | `Dec 25 forecasts aren't saved yet: stats.nba.com didn't answer (10:50 AM CST). Next try 12:30 PM CST, too late for the 11:00 AM CST game: run nba update before 11:00 AM CST.` |
| A recent game has no final score (Dec 2's MIN @ LAC, still being played) | `Nothing saved for Dec 3: MIN @ LAC (Dec 2) still has no final score. If it was postponed, saving stays blocked through Dec 5.` |
| Games tipped during a lock run without a forecast from elo or the main model (the Mac slept through it, most often). Sent at once, the first time it happens that day | `Dec 17: nothing saved: 2 games from 7:00 PM ET (6:00 PM CST) tipped before the run could save them (the Mac slept 18 of the run's 19 minutes). Next try 7:00 PM CST. To be sure, run nba update before 8:00 PM CST.` When some games were saved, every model that missed games is named: `Dec 17 saved, but elo, margin and margin2 missed 2 game(s) (finished after they tipped). The Mac slept 94 of the run's 95 minutes.` When the run saved some games but didn't end as a save, it says so and what comes next: `Dec 3 isn't fully saved (a required model didn't save): elo missed 1 game(s) (finished after they tipped). Next try 8:00 PM CST. To be sure, run nba update before 9:00 PM CST.` |
| Saved, but only the challenger missed games (it was skipped, or a game tipped before it saved), or there was no current report | `Dec 3 saved, but margin2 missed 2 game(s) (finished after they tipped).` |
| The check itself can't run (a broken import, a `config.yaml` that doesn't load, a crash) | `The automatic update can't run: <the error>. Details: data/auto/launchd.log.` |

A deferral, a busy database (`db_locked`), a run that took too long and a run cut off by sleep all count as lock runs that didn't save. Three things are skipped instead, and use no try:

- **Another `nba` command is running** (`busy`). The run lock lets one run go at a time. `nba update` and `nba today` wait for a running try instead, saying `Waiting for the automatic update (pid ..., since ...) to finish...`.
- **No network after a wake** (`network_down`). The check first waits up to 2 minutes for stats.nba.com's name to resolve.
- **Uncommitted code** (`code_not_committed`). See [the git guard](#the-git-guard).

**Safety nets in each run:**

- **The download guard.** A download that would lose stored final scores, or leave out a recent game the schedule calls final, is refused (`suspect_data`), and that season's games stay as they were. `nba update` stores downloads as before.
- **Time limits.** A run that reaches the models after more than 20 minutes saves nothing (`timed_out`). After 30 minutes the check stops it: SIGTERM first, so open transactions roll back, then SIGKILL 30 seconds later.
- **Checking the result.** The run's result file must carry the run's own id and day, or the run counts as `crashed`. After a `saved`, the check reads the prediction log itself. If a required model's forecast is missing, the outcome becomes `required_missing`.

## The git guard

A run starts only when `src`, `config.yaml`, `pyproject.toml` and `uv.lock` are committed and the project is on `main`. A forecast can't be saved by code that is half-edited or from another branch. When the guard stops a due run:

- the run is skipped as `code_not_committed`, which isn't a try;
- the dashboard row says `not saved: code not committed`, in red, and `nba auto status` names the change (`uncommitted changes in src`);
- one notice a day says `Today's forecasts won't be saved automatically: uncommitted changes in src. Commit on main, or run nba update yourself.`

Every start and end record keeps the commit the code was at.

## Manual commands while it's on

While the job is installed, loaded and switched on:

- **`nba today` never saves.** It shows the forecasts and says when the job will save: `Not saved yet: the automatic update saves tonight's forecasts from 5:30 PM CST.`
- **`nba update` saves only inside the window,** the same window a check uses. Before it, `nba update` downloads, runs the checks and fetches the injury report as usual, then stops short of the models: `Not saved yet: ... from 5:30 PM CST. nba update --save-now saves them now.`
- **`nba update --save-now` saves at once,** as `nba update` always did.

The note promises a save only when the job looks able to make it. When the job may not save, the note says why and names the command that saves now:

- no check for 20 minutes (the Mac asleep, or the job stopped): `Not saved: the automatic update may not save tonight's forecasts (no check since 11:00 PM CST). nba update --save-now saves them now.`
- the newest check failed: `(its last check failed)`;
- the git guard would skip the run: `(uncommitted changes in src)`.

A held `nba update` also prints the job's status line when something needs a look, as `nba today` does. Even then, neither command saves by itself: otherwise `nba today` run just after midnight ET would save the new day's forecasts with the night's old injury report.

Once the job has stopped for the day (all tries used, or a second failure), the note names the command that saves. After a stale game no command can save until the score is in, so the note names the game: `Not saved: MIN @ LAC (Dec 2) still has no final score. If it was postponed, saving stays blocked through Dec 5. Once the score is in, nba update saves tonight's forecasts.`

With the job off (`nba auto remove`), both commands save exactly as before.

## Installing it

Nothing is installed by the change itself. To turn it on:

1. Commit on `main`, so the git guard lets runs through.
2. Run `uv run nba auto install --dry-run`. It shows the plist, `~/Library/LaunchAgents/local.nbaforecast.update.plist`, and the launchctl steps, and writes nothing.
3. Run `uv run nba auto install`.
   - It refuses a project in `~/Desktop`, `~/Documents`, `~/Downloads`, iCloud Drive or another cloud folder, which macOS keeps background jobs out of. It also refuses without a database or a `.venv`.
   - It first runs the job's own command the way launchd will: from `/`, with only launchd's PATH and HOME, as a dry run.
   - Then, holding the run lock, it writes the plist, checks it with `plutil`, unloads any old copy and loads the new one.
4. Allow what macOS asks for. A background item (it can show as python3.12) must stay switched on in System Settings > General > Login Items & Extensions. Notifications come from Script Editor; `nba auto notify-test` sends one.

`nba auto status` should then start with `Automatic update: on · checks every 15 min`. Its files are all in `data/auto/`, which git ignores:

- `runs.jsonl`: the record;
- `last-check`: the heartbeat, written as each check starts and again when it ends without an error (a check that stayed up for the window and ran a try can last past the next quarter hour);
- `run.lock`: the run lock;
- `attempt.json`: the last run's result;
- `logs/`: each day's run output, kept 60 days;
- `launchd.log`: the check's own output, trimmed once it passes 1 MB.

Leave `data/auto/` in place while the job is on. launchd opens `launchd.log` there to start each check, so without the folder the checks may not start, and nothing would record why. `nba auto status` would show `no check since ...`. `nba update`, `nba today` and `nba auto install` make the folder again.

**One job per Mac.** The job runs the copy of the project it was installed from, with that copy's database. In any other copy (a second checkout of the project, say), `nba status` and `nba auto status` say `the job runs the copy in ~/Projects/NBA Model, not this one; nothing needs doing here`, and the dashboard row says `in another folder`. Don't run `nba auto install` or `nba auto remove` there: there is only the one job, so installing would move it to that copy and removing would turn it off. If the copy it runs is gone, or has no `.venv`, the row turns red (`not running`) and `nba status` says which command fixes it.

If `launchctl bootstrap` fails, `nba auto install` says so and points to Login Items & Extensions: macOS gives the same error for a job switched off there. The plist stays in `~/Library/LaunchAgents`, so launchd loads it at the next login; `nba auto remove` deletes it. `nba auto remove` deletes the plist only once launchd has let go of the job; if it hasn't, it says so and names the command that does.
