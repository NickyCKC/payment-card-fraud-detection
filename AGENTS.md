# Project working instructions

## Purpose

This is a payment-card fraud detection project. Follow the staged roadmap in README.md. Explain decisions clearly so their reasoning can be discussed in interviews.

- Do not include the user's name or personal background in project files.
- Describe this as a payment-card fraud detection project, without labeling it a learning or portfolio project.

## Teaching and implementation

- Work in small sequential steps. Explain what is being built before implementing it.
- Explain technical terms in plain language the first time they appear.
- For meaningful decisions, explain the problem, alternatives, choice, evidence, and limitations. Save concise decision notes in `docs/decisions/`.
- Introduce tools only when the current stage needs them.
- Provide clear Windows PowerShell commands, the directory in which to run them, and what successful output looks like.
- Keep plans, implemented capabilities, and measured results distinct.
- At each milestone, run appropriate checks, summarize results and limitations, and update the progress checklist honestly.

## Evaluation integrity

- Policy v1's final assessment is complete and recorded in `docs/final-assessment.md`. Preserve its frozen model, threshold, ordered features, and results. Do not treat the observed final period as a fresh test for later tuning. API work must match the frozen policy's semantics.

- Synthetic data performance does not establish real-world fraud detection quality.
- Preserve chronological evaluation and explicit label-availability assumptions.
- Fit preprocessing and any resampling only on training data.
- Use validation data for model/threshold selection; reserve final test data for the final frozen assessment.
- Prevent future/current transaction leakage in historical features.
- Do not use hidden simulator labels/scenarios as model inputs.
- Keep evaluation protocols fixed across compared models and document changes.
- Report false positives, missed fraud, sample counts, and measured latency conditions. Do not headline overall accuracy.
- Separate model inference time from full-request latency and simulated costs from actual business outcomes.
- Do not invent performance targets met, customer impact, deployment status, or resume metrics.

## Source control

- Commit coherent verified changes, not every file save. Push at completed milestones or session end when authorized by the active task.
- Review staged changes and avoid credentials, real personal/payment data, large datasets, generated model binaries, and raw logs.
- Inspect external code/data licenses and preserve attribution before reuse.
- Keep the repository private until publication is requested or authorized.
