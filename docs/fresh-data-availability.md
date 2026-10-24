# Independent data availability

Checked on October 24, 2026. Independent validation of the frozen ensemble requires labelled transactions not already explored, using the same original PCA representation and clock origin. Matching feature names alone is insufficient. The original transformation from raw payment details is not supplied by the dataset publisher.

I retrieved the original Kaggle source through its current public DatasetApiService and downloaded its CSV again. Its SHA-256 is **76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89**, exactly matching the existing explored file. The current listing has one `creditcard.csv`, 150,828,752 bytes. Redownloading or reshuffling it provides no fresh observations. The [original publisher](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) describes the same two-day 2013 collection.

| Source checked | Finding for this frozen model |
| --- | --- |
| [Original Worldline/ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Current download is byte-identical to already explored data; no additional unseen file |
| [2023 release](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) | Publisher lists id, V1–V28, Amount and Class, without the required original Time; compatible original PCA mapping is not documented |
| [Republished credit-card dataset](https://www.kaggle.com/datasets/joebeachcapital/credit-card-fraud) | Publisher describes the same 2013 collection and row/fraud counts, not a separate collection |
| [Distance/payment-method dataset](https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud) | Different inputs such as distance, purchase ratios and payment method |
| [Sparkov transaction dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | Publisher describes simulated raw transactions, not compatible original-PCA observations |

The [reviewed availability record](fresh-data-availability-results.json) contains source links, metadata hashes, declared licenses and the actual original-file hash comparison. Raw metadata/downloads remain ignored under reports/fresh-data-research. This establishes a limitation of the checked sources, not proof that no compatible dataset exists anywhere. No result is labelled fresh or independent from these checks.

## Assessment workflow ready for compatible data

```powershell
.\.venv\Scripts\python.exe -m scripts.assess_fresh_ensemble_data --csv data/external/independent.csv --provenance data/external/independent-provenance.json --output reports/fresh-ensemble-assessment.json
```

Use [the provenance template](../examples/fresh_data_provenance.json) only after obtaining and manually reviewing provider evidence for independent collection, the original PCA mapping, compatible Time origin and dataset license. Its defaults deliberately do not assert compatibility. The program cannot certify external provenance claims simply because an operator sets a flag or supplies a URL.

The workflow requires both classes, exact input/label columns, finite values and chronological observations later on the original clock. It rejects overlapping PCA/Amount feature patterns against the complete explored data, excluding Time from the overlap fingerprint so changing old timestamps cannot create an apparently fresh dataset. This conservative check can also reject genuinely repeated feature patterns; it is not a substitute for collection provenance or entity identifiers. Scoring uses frozen models and cutoffs, without retraining or threshold selection, and reports confusion counts, precision/recall/FPR and Wilson intervals.

Tests use artificial fixtures solely to verify rejection and input-contract behavior; they are not independent detection evidence. The actual fresh-data evaluation milestone is **pending**, while its assessment implementation is ready. A separately scoped dataset/model study could test a new representation, but would not validate these frozen weights on compatible unseen payments.
