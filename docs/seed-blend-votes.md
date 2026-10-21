# Votes over independently calibrated seed blends

Status: fixed majority/unanimity rules prepared; validation freeze, later replay and reconciliation pending. See [Decision 038](decisions/038-vote-on-independently-calibrated-seed-blends.md).

Each forest seed receives 75% weight with 25% CatBoost and its own validation-calibrated cutoff under 0.1% FPR. Majority requires at least two member alerts; unanimity requires all three. These fixed vote counts are decision rules, not model probabilities. The unchanged forest is an eligible control; validation selection rejects ceiling breaches and prefers more captures, fewer false alarms and fixed order.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.vote_seed_blends freeze
.\.venv\Scripts\python.exe -m scripts.vote_seed_blends evaluate
.\.venv\Scripts\python.exe -m scripts.vote_seed_blends report
```

Successful stages freeze all nine member cutoffs, nine policy points and three selections, complete one-time replay and independently reconcile saved vote vectors. Do not repeat evaluation after its marker. No new fits, base-model predictions, simulated delay or original final assessment occur. Source models, saved scores, service and retained candidate remain unchanged.
