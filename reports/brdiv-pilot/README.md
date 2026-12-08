# BRDiv pilot report

Run from the project root after the measured artifacts have been written:

```bash
source scripts/nest-env.sh
envs/nest/bin/python -B reports/brdiv-pilot/export_report.py outputs/<brdiv-run>
```

The standard-library exporter reads `config.json`, `training.jsonl`,
`evaluation.json`, optional `population_manifest.json`, and saved episode traces,
then writes a self-contained
`report/standalone.html`. `--output-dir` can select another directory inside
the project's `outputs/`. The HTML works offline and supports Chinese and
English (`?lang=en` selects English initially). Complete populations use
`episode_traces.json` with a `traces` list; the older single `episode_trace.json`
remains supported. If both are present, the list supplies the replay selector.
Selecting a replay does not change the selected heatmap cell or its statistics.
Use `--pipeline-check` on both exporters for a short implementation or
serialization check. This labels the report and figures prominently without
changing the original measured JSON. Such runs must not be presented as learned
performance or method comparisons.

No missing artifact is replaced with invented data. Training curves retain
missing episode-return entries and do not smooth the data. Evaluation returns
are raw sparse task returns. Matrix rows identify the `agent_0` member and
columns identify the `agent_1` member; these are player roles, not hand-written
task assignments. Behavior event counts are means per evaluated episode. The
8-by-8 matrix scrolls inside its card on narrow screens. Each self-pair's optional
role-stay controls appear next to that pair's measured behavior.

The functionality count uses `evaluation.functional_member_count`, falling back
to the older `functional_members` list. Population status distinguishes all,
some, or no members passing the check. The inventory displays each member's
self-play results, functionality flag, saved role-policy paths, and independent
reload checks when a manifest is available. A generated policy remains a
candidate partner; a passing functionality check does not certify a best
response, convergence, or generalization. A complete single-seed population is
not a multiple-seed verification.

The canvas shows saved simulator frames, not a browser simulation. The trace
must record its episode-selection rule and seed. A fixed, independently seeded
episode for each member can illustrate behavior but is not representative
performance evidence by itself. All saved members remain available regardless
of return. The report does not certify best responses, NEST generation, or the
motivation hypotheses.

For standalone figures, run:

```bash
envs/nest/bin/python -B reports/brdiv-pilot/plot_results.py outputs/<brdiv-run>
```

This produces `figures/pilot_results.png` and `.pdf`. Per-member validation
markers have a compact legend below the learning plot, including for eight
members, so the legend does not cover the measured curves.

Object IDs and directions follow the pinned original JaxMARL Overcooked
environment: 1 empty, 2 wall/counter, 3 onion, 4 onion source, 5 plate, 6 plate
source, 7 delivery, 8 pot, 9 soup, 10 player; directions are up/down/right/left.
Trace grids are cropped to the environment's actual width and height. Optional
`pot_status` grids use 23 for an empty pot, 22/21/20 for ingredient filling,
19 through 1 for cooking, and 0 for a ready soup.
