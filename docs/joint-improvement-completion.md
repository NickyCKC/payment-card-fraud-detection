# Joint-improvement experiment completion audit

Later application update: [ensemble packaging, serving and local benchmarks](ensemble-serving.md) are now implemented separately from this completed exploratory audit. The original artifacts remain preserved. The new [application checklist](ensemble-implementation-progress.md) reports independent data validation as pending; this historical experiment completion does not mark that broader objective complete.

The requested exploratory objective was to find experiments that increase fraud caught and decrease false alarms. The fixed unanimous seed-blend rule achieves that on the same observed chronological development rows: **209/251 frauds caught and 98/170,635 false alarms**, versus **208 and 101** for the original reference. Recall rises from 82.87% to 83.27%; pooled FPR falls from 0.05919% to 0.05743%. The gain is one additional capture and three fewer false alarms overall.

| Requirement | Authoritative evidence | Outcome |
| --- | --- | --- |
| Explore additional explainable hypotheses | Decisions 030 through 038, fixed configs, executable runners and reviewed result files linked in [progress](joint-improvement-progress.md) | Completed feature, gate, learner, weighting, representation, aggregation and vote experiments; rejected unsuccessful variants explicitly |
| Capture more than the 208 reference frauds | [Independent joint audit](joint-gain-audit-results.json), source report and reconstructed vote decisions | 209 caught, 42 missed; no original caught fraud is lost |
| Reduce the reference's 101 false alarms | Same paired audit on identical rows | 98 total: seven original alarms removed and four new alarms added |
| At most 0.1% genuine payments flagged in every period | Confusion matrices independently recomputed from saved vote vectors | 50/56,842; 15/56,906; 33/56,887, all within the ceiling |
| Use the same dataset/rows and no simulated label delay | Source model/context identities, vector hashes, labels/indices, temporal manifest and fixed config | Same 251 frauds / 170,635 genuine evaluation payments and zero delay |
| Choose thresholds using validation before later replay | Frozen member points reconstructed from validation, fixed vote threshold 3 and replay marker binding the freeze SHA | Nine independently calibrated member cutoffs preserved; no later cutoff search |
| Preserve original frozen assessment, service and retained model | Policy verification, candidate checksum/version loader and repository checks | Both retained policies verify; original final evaluator not invoked |
| Verify implementation and reproducibility | 194 passing local tests, 24 source vectors, nine reconstructed vote vectors, 18 independent operating-point checks, and the additional paired audit | Verified with ignored runtime artifacts retained locally; no hosted CI claim |

The fixed unanimous rule, the majority rule and per-window validation selection are different recipes. Per-window selection yields 209 captures and 103 false alarms; its result is not the fixed unanimous rule's 209 / 98. Period 1 unanimity adds two false alarms, while Period 2 removes five and Period 3 is unchanged. Only the pooled false-alarm improvement is claimed; every period independently passes the ceiling.

This completes the exploratory search for an observed joint improvement. It does not prove statistical significance, a global optimum, independent final-test performance or a future false-alarm guarantee. The two-day dataset has been repeatedly explored and the recipe is chosen after development comparisons. It uses four source models per period; combined serving latency is unmeasured. No production deployment or replacement of the retained single-forest artifact is claimed or required by this experiment objective.

From the repository root, reproduce the read-only outcome audit after restoring ignored experiment artifacts:

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_joint_gain
```

Successful output has all requirements true, baseline counts 208 / 101, unanimous counts 209 / 98 and paired changes of zero lost fraud, one gained fraud, seven removed false alarms and four added false alarms. It verifies existing evidence without retraining or choosing new thresholds. The individual experiment guides document training/freezing/replay commands; consumed one-time replay directories must not be overwritten.
