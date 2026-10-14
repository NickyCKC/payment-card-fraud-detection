# Data card - Initial synthetic transactions

## Source and access

- Source: [Fraud Detection Handbook transaction simulator](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).
- Pinned source commit: `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`.
- Code license: GPL-3.0, preserved in `LICENSE` and `third_party/handbook/LICENSE`.
- Provenance and adaptation details: `third_party/handbook/provenance.json` and simulator source header.
- Data type: synthetic customer, terminal, and payment-card transaction records. No real card numbers or personal payment records.
- Local generated files: `data/raw/transactions.csv` and `data/raw/metadata.json`; neither is committed.

## Initial generation configuration

| Setting | Value |
| --- | --- |
| Customers | 1,000 |
| Terminals | 5,000 |
| Days | 60 |
| Simulated start date | January 1, 2026 |
| Customer-to-terminal radius | 5 simulator distance units |
| Customer profile seed | 0 |
| Terminal profile seed | 1 |
| Transaction seeds | Customer ID |
| Fraud-scenario seeds | Simulation day |

Amounts are in unspecified simulator currency units, not SGD. Timestamps are timezone-free simulated local times; do not infer UTC or Singapore time.

## Fields and use

| Field | Meaning | Intended use |
| --- | --- | --- |
| TRANSACTION_ID | Unique record identifier | Deduplication and traceability; not a predictive feature |
| TX_DATETIME | Simulated transaction timestamp | Time splitting and history lookup |
| CUSTOMER_ID | Synthetic customer identifier | Customer history; not an ordered numeric measurement |
| TERMINAL_ID | Synthetic merchant-terminal identifier | Terminal history; not an ordered numeric measurement |
| TX_AMOUNT | Transaction amount | Decision-time input |
| TX_TIME_SECONDS | Seconds from simulation start | Time bookkeeping; avoid redundant use without a reason |
| TX_TIME_DAYS | Whole days from simulation start | Time bookkeeping |
| TX_FRAUD | 0 genuine, 1 fraudulent | Target label; never an input feature |
| TX_FRAUD_SCENARIO | Hidden simulator scenario | Diagnostic analysis only; never an input feature |

## Fraud scenarios

1. Amount above the simulator's threshold.
2. Transactions at compromised terminals over a time window.
3. Selected transactions from compromised customers, with increased amounts.

Later scenarios can overwrite earlier scenario annotations; the scenario field records the final assigned category, not mutually independent incidents.

## Available summaries

The preparation command records row counts, fraud rate, observed entities, amount quantiles, scenario counts, daily counts, timestamp range, dependency versions, configuration, and SHA-256 hashes in `metadata.json`.

Stage 1 validates data and describes it. Stage 2 adds the fixed chronological splits and delayed-label rules described in [the evaluation protocol](evaluation-protocol.md). Neither stage trains a model.

## Limitations

The generator is a simplified reference simulation. Its fraud prevalence, spending distributions, fixed compromise rates, geographical assumptions, and easy amount rule do not reproduce all real payment-card behaviour. Performance on these records does not demonstrate production fraud detection quality.
