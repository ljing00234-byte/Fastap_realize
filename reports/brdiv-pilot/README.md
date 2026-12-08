# BRDiv pilot report

Run from the project root after the measured artifacts have been written:

```bash
source scripts/nest-env.sh
envs/nest/bin/python -B reports/brdiv-pilot/export_report.py outputs/<brdiv-run>
```

The standard-library exporter reads `config.json`, `training.jsonl`,
`evaluation.json`, and `episode_trace.json` and writes a self-contained
`report/standalone.html`. `--output-dir` can select another directory inside
the project's `outputs/`. The HTML works offline and supports Chinese and
English (`?lang=en` selects English initially).

No missing artifact is replaced with invented data. Training curves retain
missing episode-return entries and do not smooth the data. Evaluation returns
are raw sparse task returns. Matrix rows identify the `agent_0` member and
columns identify the `agent_1` member; these are player roles, not hand-written
task assignments. Behavior event counts are means per evaluated episode.

The canvas shows saved simulator frames, not a browser simulation. The trace
must record its episode-selection rule and seed. A fixed, independently seeded
episode can illustrate behavior but is not representative performance evidence
by itself. The report does not certify best responses, NEST generation, or the
motivation hypotheses.

Object IDs and directions follow the pinned original JaxMARL Overcooked
environment: 1 empty, 2 wall/counter, 3 onion, 4 onion source, 5 plate, 6 plate
source, 7 delivery, 8 pot, 9 soup, 10 player; directions are up/down/right/left.
Trace grids are cropped to the environment's actual width and height. Optional
`pot_status` grids use 23 for an empty pot, 22/21/20 for ingredient filling,
19 through 1 for cooking, and 0 for a ready soup.
