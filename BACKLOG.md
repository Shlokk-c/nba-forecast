# Backlog

Ideas that came up while building, kept here so they didn't change a phase mid-way (PLAN.md section 9: "the project keeps growing"). Each says what it is and why it might help.

## Model
- **Questionable players.** Only Out and Doubtful count as missing. Questionable players sit perhaps a third of the time; counting them at partial weight might help, especially on days with many listed.
- **Players returning from injury.** The injury input only counts regulars who are out. A star returning after a long absence isn't credited until the strength rating catches up.
- **Altitude.** Denver and Utah are often said to gain extra at home; not tested.
- **Home court in the playoffs.** The playoffs use the regular-season home court. A playoff-specific value could be tested with the same high bar as playoff weighting.
- **Trades.** Player values follow the player, but the team strength rating needs games to catch up after a big trade.

## Simulators
- **The full NBA tiebreaker list** for seeding (division leaders, record against playoff teams, and so on) instead of head-to-head, conference record and a draw.
- **Strength uncertainty that shrinks over the season.** One spread (2 points) is used from November to April; it could be larger early and smaller late.
- **Injuries in the season simulator.** Long-term absences (a star out for months) could carry into simulated future games.

## Data
- **Vegas lines going forward.** The Odds API's free tier (you would sign up for a key) could log closing lines from now on, giving a real Vegas benchmark next season.
- **Regulation scores for Cup overtime games.** Line scores by quarter would make the Cup's total-points tiebreaker exact instead of estimated.

## Dashboard
- **A team page:** rating history, schedule, and odds over time.
- **A history of playoff and Cup odds,** for example a chart of title odds through the season.
