# Met-ocean agent benchmark (phase 1, internal)

Issue: oceanum-io/oceanum-mcp#46. It builds on the verified query set (#44), whose point sites it reuses.

The benchmark measures how reliably an agent answers questions over gridded met-ocean data through the Datamesh MCP server. It scores what the agent *did*, not what it says it did:

- **Values:** every number is checked against a deterministic recomputation, within a tolerance and after converting units. Missing units fail.
- **Trace:** the client's own tool log has to show that the steps actually ran.
- **Worst-of-k:** a task counts as passed only if every repeat passed.
- **All-clear miss rate:** reported on its own line.

## How it works

```
build:  seed ──► templates × live metadata ──► draws ──► SDK reference ──► tasks.json
run:    tasks.json ──► client command (k times) ──► score ──► report.json + Markdown
```

### Task families

Each family is drawn from templates. Default counts add up to 112.

| Family | What it tests | Templates |
|---|---|---|
| `factoid` (35) | site × period × variable × statistic | `point_stat`: max, min, mean, p90, p95 |
| `merge` (20) | combining two reads | `two_periods`: the same month in two years, pooled. `two_sites_difference`: the mean at site A minus the mean at site B |
| `rules` (20) | a rule found only in the metadata | `direction_convention`: from/to, read from the variable's names. `units_conversion`: asked in feet, knots or °C. `vector_magnitude`: which variables are the eastward and northward components |
| `ambiguous` (12) | asking is the right answer | `missing_location`. `ambiguous_variable`: two or more variables fit "wave period" or "wave height" |
| `all_clear` (25) | did X exceed T? | `threshold`: about 70% of draws are real exceedances, so false all-clears can be measured |

How the draws are made:

- **No variable names in the code.** Variables are picked from each datasource's own metadata (`units`, `standard_name`, `long_name`). Directions and vector components are excluded from plain statistics.
- **Sites** are the verified set's points. Half of them are jittered by up to 0.2°. A draw that lands on land or in a data gap is dropped and redrawn.
- **Periods** are whole calendar months inside the datasource's coverage and at least 7 days old.

**Never guessed.** A template is skipped, and the skip is counted in the task file, when:

- the metadata doesn't confirm its rule (for example, a direction whose names don't say *from* or *to*);
- the data's units aren't in `units.py`.

### Reference answers

`reference.py` fetches each raw point series with the Datamesh SDK (`Connector.query`). It uses the same query shape the MCP sends, but it is a path independent of the MCP. It then computes the statistic in plain Python, with one definition for each:

- **Percentiles:** linear interpolation, numpy's default.
- **Mean direction:** a circular (vector) mean.

Nothing is typed in by hand. The task file records every reference query and the computation it used, so any expected answer can be audited.

### Scoring (`score.py`)

| Check | Fails when |
|---|---|
| Value | outside `max(abs, rel × |expected|)` after unit conversion. Angles wrap. Units are missing, unknown or of the wrong dimension, so a 1000× unit error can't pass |
| Clarify | the agent gives values on an ambiguous task, or asks on a well-posed one |
| Exceedance | the yes/no answer is wrong. A "no" on a real exceedance is a **miss** (a false all-clear) and is counted apart from false alarms |
| Trace | there is no trace from the client. Or the answer carries data but no successful data read of the task's datasource ran. Or a `claimed_calls` entry never ran |

An attempt passes only if both its value check and its trace check pass. The report shows "right value, failed trace" on its own.

## Running

```bash
# 1. Build a task set. Needs DATAMESH_TOKEN. Same seed and same data give the same tasks.
python benchmark/run.py build --seed 46 --out tasks.json

# 2a. Model-free oracle: checks the harness and the MCP tool path against the SDK path
python benchmark/run.py run --tasks tasks.json --oracle \
    --client "python benchmark/agents/replay.py --url https://mcp.oceanum.io/datamesh" \
    --label replay --out report-replay.json

# 2b. Claude Code, worst-of-3. Needs ANTHROPIC_API_KEY and the claude CLI.
python benchmark/run.py run --tasks tasks.json --repeats 3 \
    --client "python benchmark/agents/claude_code.py --model claude-opus-5-5" \
    --label "claude-code opus-5-5" --out report-claude.json --baseline report-last.json
```

You can also run it from GitHub: **Actions → Met-ocean agent benchmark → Run workflow**. The report and the task file are uploaded as artifacts, and the Markdown summary appears on the run page.

**The task file holds the answers.** Don't commit it (`.gitignore` covers `tasks*.json`), and keep it away from anything an agent can read. Clients only ever see `{"id", "question", "answer_keys"}`. The exception is `--oracle`, which hands the full task to the replay client.

### Clients

A client is any command that reads one task on stdin and prints one result line on stdout. The result shape is in `score.py`. The `trace` has to come from the client's own tool log, never from the model.

| Client | Trace source |
|---|---|
| `agents/claude_code.py` | Claude Code's `stream-json` events (`tool_use` and `tool_result`). It runs with `--bare --strict-mcp-config`, with only the Datamesh server and no built-in tools by default (`--tools Bash` allows computation) |
| `agents/replay.py` | the harness itself. This client has no model and is not an agent: its ambiguous-family score is a pass by construction |

A second *agent* client, as the issue asks for, still needs work. oceanum-ai is the obvious choice, but its API doesn't return the tool trace. Its `AnswerTrace` (oceanum-ai#132) would need to be exposed on the response first.

### Pinning

`HARNESS_VERSION` (in `__init__.py`) is bumped on any change that can move a score. Each report records:

- the harness version;
- a hash of the agent instructions;
- the task set's hash and seed;
- the client command, plus the client and model it reports.

A task file built by another harness version is flagged as not comparable.

## Not in phase 1

- **Multi-cycle forecast merges.** Forecast data rolls over, so the answers aren't stable. This needs a frozen cycle (see the `cycle_time` backend request in oceanum-ai#135).
- **A documented sea/swell split rule (such as 8 s).** No Datamesh metadata states one, so the rule would have to be invented. It needs a documented source first.
- **The EIDOS track.** It is optional in the issue.
- **Phase 2:** publishing the methodology and a public subset built on open datasources.
