# Decision 001 - Initial transaction dataset

## Problem

We need repeatable payment-card transactions with interpretable fields, customer history, terminal history, timestamps, and rare fraud labels.

## Alternatives considered

- An anonymized real-world public dataset: useful for later external comparison, but hidden feature meanings limit behavioural explanations.
- A simulator written from scratch: gives control but introduces new unreviewed assumptions before we establish a baseline.
- The Fraud Detection Handbook simulator: documented scenarios and inspectable code provide a clear starting point.

## Choice and reason

Use the handbook simulator pinned to commit `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`. Extract only its six data-generation functions; do not execute the notebook. Preserve the upstream GPL-3.0 license and attribution. Project code is distributed under the included GPL-3.0 license.

The adapter replaces `groupby.apply` with iteration over complete customer profiles because current pandas excludes grouping columns; it also passes through the requested start date. The changes are recorded in the source header and provenance manifest.

Start with 1,000 customers, 5,000 terminals, and 60 days, dated from January 1, 2026. These are simulated dates, not actual payment records. This limits local runtime while providing multiple weeks for later chronological splits.

Use the upstream fixed random-seed scheme and pin Python package versions. Store the source commit, notebook hash, adapted source hash, configuration, versions, and generated CSV hash beside the local data.

## Evidence and checks

- Validate both generated and reloaded CSV records.
- Reject duplicate transaction IDs, invalid/missing timestamps, unordered data, invalid labels, negative/nonfinite numerical fields, and inconsistent elapsed times.
- Run focused validation tests.
- Regenerate with identical configuration and versions and compare CSV hashes.

## Limitations

- Fraud rules are synthetic and deliberately simplified. The high-amount scenario is particularly easy to learn; later analysis must separate scenarios.
- Smaller customer/terminal populations change the effect of selecting fixed numbers of compromised entities. The resulting fraud prevalence is not an estimate of real card fraud.
- Label availability is not modeled by this generation step. A delay policy will be specified in Stage 2.
- The upstream fraud loops start incidents before the last simulated day; preserve and document this behaviour rather than silently change the reference generator.
- Exact reproducibility is asserted only in the recorded environment; library changes require revalidation.

## Interview explanation

"I started with an inspectable simulator so I could understand the transaction patterns and build time-safe features. I pinned its source and dependencies, recorded the configuration, validated the data, and checked that regeneration produced the same file. I treat the results as simulated behaviour, not proof of real-world fraud performance."
