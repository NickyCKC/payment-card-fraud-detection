# Recommended original-card solution

Status: candidate selection reconciled; separate model retention, scoring consistency, and latency verification in progress. See [Decision 028](decisions/028-retain-the-best-supported-original-card-candidate.md).

The recommended measured recipe is the daily-relative-phase weighted forest with 300 trees, minimum leaf size 5, square-root split feature coverage, and seed 42. On the three chronological development periods it catches 208/251 frauds with 101/170,635 false alarms. The 43 misses remain explicit. All individual periods remain below the user's 0.1% ceiling. Full recall is the aspiration; this is the strongest measured recommendation under that constraint, not a guarantee about future payments or a globally optimal classifier.

The [consolidated selection evidence](solution-selection-results.json) compares 24 policies using the same periods and validation-frozen thresholds. A separate retained model and its detailed scoring instructions will be recorded here after verification. The original synthetic service and frozen final assessment remain preserved.
