# Results storage

All completed application runs save their CSV measurements, full
configuration, policy weights and PNG/SVG graphs under `experiments/stage1_*`
for single-destination tasks or `experiments/stage2_*` for ordered routes.
Stopped runs retain the completed records and their stopped status. Training
metrics and deterministic evaluations remain separate.

At the user's request, there is no faculty-review gate for storing results.
Recorded target outcomes remain unchanged; a missed target is retained rather
than discarded or converted into a pass. No additional training or next stage
starts as part of archiving.

Create a new dated snapshot using the existing environment:

```powershell
.\.venv\Scripts\python.exe .\scripts\archive_results.py
```

The utility creates a new `experiments/results_snapshot_<UTC>/` directory with:

- `results_index.csv`: training runs and clearly labeled integration tests.
- `benchmark_index.csv`: the separate historical environment-only benchmark.
- `parameters_and_checks.json`: complete saved parameters, checkpoint metadata,
  consistency-check outcomes and explicit unrecorded fields.
- `PARAMETERS.md`: a readable guide to parameters and measurements.
- `results.zip`: the original results, graphs, policies, historical model results,
  research logs and a current source/configuration/test/documentation snapshot.
- `manifest.json` and `archive.sha256`: integrity hashes for archived entries and
  the archive itself.

The source snapshot represents the current project at capture time; it is not
retroactively presented as the exact code used by an older run. The latest known
test-suite result is labeled as a pre-snapshot verification, not a historical
per-run result. Missing GPU telemetry and older source provenance stay unrecorded.

The utility checks archive contents and confirms that captured files did not
change while it ran. Existing CSVs, JSON summaries, checkpoints and graphs are
read without modification. Each invocation creates a separate snapshot; older
snapshots remain available. Future runs continue to save automatically, while
a dated ZIP snapshot is immutable and must be refreshed by another invocation
to include later runs.

Stage 2 retains ordered route coordinates/count, the task/layout identifier,
policy architecture and route completion metrics in addition to Stage 1 fields.
Complete-route success is distinct from average destinations reached and their
completion fraction. Cumulative and interval training columns stay separate
from deterministic evaluation CSV rows. Route graphs add destinations reached;
single points remain visible, and missing averages remain labeled as missing.
Archive indexes include route count and destination metrics and check their
agreement with route-success/fraction columns. The latest pre-snapshot test
evidence is read from `logs/latest_test_result.json` if present, rather than
reusing a hard-coded test count from an earlier stage.
