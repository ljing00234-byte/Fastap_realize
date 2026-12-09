# Frozen BRDiv pool ego report

After an ego run has written its artifacts, run from the project root:

```bash
source scripts/nest-env.sh
envs/nest/bin/python -B reports/brdiv-ego/export_report.py outputs/<ego-run>
```

The exporter writes an offline, purple Chinese/English `report/standalone.html`
and standalone `figures/ego_results.png` and `.pdf`. Add `?lang=en` to the HTML
URL to start in English. `--html-only` skips Matplotlib. `--pipeline-check`
labels a short implementation check explicitly in the HTML and figures.

Inputs are `config.json`, `training.jsonl`, `validation.json`, `evaluation.json`
and `episode_traces.json`. Missing measured artifacts remain missing. The
exporter never imports the training framework or runs an environment. The
canvas only replays saved post-action frames, following the pinned JaxMARL
Overcooked object and direction conventions used by the population report.

One shared feed-forward PPO ego occupies player 0 and trains with frozen BRDiv
player-1 policies. Results cover the training pool, not unseen teammates or
both physical player roles. They do not reproduce the original paper's ad-hoc
learner or establish the NEST motivations. Original matched BRDiv pair returns
are labeled as a reference, not a best response or upper bound. Their evaluation
seeds need not match the ego run.

The per-teammate table preserves standard errors, minimum episode returns,
positive-return fractions and random/stay ego controls. A positive episode
only establishes at least one delivery. Eight independently seeded recorded
episodes illustrate behavior without selecting the best return. The standalone
plot includes raw training returns, all recorded per-teammate validation points,
exploration, shaping and final scores; missing curve points are not zero-filled
or smoothed.
