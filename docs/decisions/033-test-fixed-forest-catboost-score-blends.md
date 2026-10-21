# Decision 033: Test fixed forest/CatBoost score blends

Both the original and protected confirmation rules yield at best 205 captures and 83 false alarms, below the forest reference's 208 captures. A hard forest cutoff may discard useful relative score information. Test smooth arithmetic blends of these same model scores as a distinct hypothesis.

Predeclare forest weights 0.25, 0.5 and 0.75, with the remaining weight on CatBoost. Also include the unchanged forest as a control and eligible validation selection. For every window, choose a threshold separately for each candidate to maximize validation recall within 0.1% genuine payments flagged, then minimize false alarms. Select a candidate by validation recall, false alarms and fixed order (forest first on exact ties). Freeze all 12 thresholds and three candidate selections before later replay. Do not search more weights using later labels.

Use the existing three chronological source model fits and aligned score vectors; perform no new training, label delay, model prediction or original final assessment. The source context checks frozen identities, source hashes and checkpoint/vector hashes. Report every blend and the validation-selected recipe on the identical 251 frauds / 170,635 genuine later rows. Independently reconstruct combined scores, validation decisions and evaluation counts.

Neither model's raw scores are demonstrated to be calibrated probabilities, so an arithmetic mean is a fixed ranking hypothesis rather than a probability calibration claim. Better validation selection may still transfer poorly. Data has already been repeatedly explored; this is development evidence and cannot establish future or production performance. See [the blend experiment](../forest-catboost-blend.md).
