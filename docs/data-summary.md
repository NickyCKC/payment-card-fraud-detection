# Initial synthetic data summary

Stage 1 checks completed on October 14, 2026. These are dataset measurements, not model performance results.

## Size and distribution

| Measurement | Result |
| --- | --- |
| Transactions | 113,798 |
| Fraud labels | 2,454 (2.1565%) |
| Genuine labels | 111,344 |
| Observed customers | 999 of 1,000 generated profiles |
| Observed terminals | 4,982 of 5,000 generated profiles |
| Period | January 1 through March 1, 2026 (60 days) |
| Amount: minimum / median | 0.00 / 45.20 |
| Amount: 95th / 99th percentile | 134.24 / 193.01 |
| Maximum amount | 1,779.00 |

Amounts use the simulator's unspecified monetary unit. They should not be described as Singapore dollars.

## Changes over time

Daily counts and labels are recorded in generated `metadata.json`. Fraud patterns develop over time as simulated terminals and customers become compromised. The first day has 3 fraud labels among 1,914 transactions (0.16%); the final day has 57 among 1,886 (3.02%). This makes a chronological evaluation more informative than assuming each day's fraud rate is constant.

The final scenario counts are 56 amount-rule labels, 987 terminal-compromise labels, and 1,411 customer-compromise labels. These are diagnostic labels only. Overlapping scenarios can overwrite their earlier scenario assignment, so these counts differ from intermediate simulator console messages.

## Verification

- Nine validation tests pass, including malformed timestamps, duplicate identifiers, invalid labels, nonfinite amounts, and inconsistent elapsed times.
- Both in-memory and saved CSV records pass schema and consistency checks.
- Two independent generation runs with identical configuration and environment produced identical CSV and metadata files.
- CSV SHA-256: `af58454048662ae1f727c890bc88b81fedceadbb8caacdb3992aceba81109c8a`.

Reproduce the second run with:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data.py --output data\reproducibility
Get-FileHash data\raw\transactions.csv, data\reproducibility\transactions.csv -Algorithm SHA256
```

## Implications for the next stage

Fraud is a small minority of records, so overall accuracy could hide a model that misses every fraud. We compare fraud detection and false positives on later transactions. Synthetic scenarios can be easier than real fraud; these data cannot support claims about real payment performance. This summary records Stage 1 measurements; subsequent chronological rules and model comparisons are documented in the [evaluation protocol](evaluation-protocol.md) and [baseline results](baseline-results.md).
