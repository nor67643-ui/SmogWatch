# SmogWatch | revised model card

## Task and data

The RF assigns a score to the event that observed PM2.5 exceeds 150 µg/m³ at the same station exactly six hours later. This threshold is a study definition. It is not a regulatory AQI classification. The historical sample includes twelve Beijing sites from March 2013 through February 2017. Times follow the original Beijing clock labels. The implementation uses a UTC session internally to preserve these labels without offsets.

## Training and model choice

March 2013 through February 2015 supplies training data. The next year supplies hyperparameter and threshold calibration. The final year supplies evaluation. Training and validation drop their final six hours. An observation missing at the target time is never labelled. The set of 35 inputs includes the station's recent history and contemporaneous other sites. The RF has 100 trees of maximum depth 12. The revised validation PR-AUC is 0.79516 for RF and 0.79567 for GBT. RF was the designated warning family in the original submission. This revision retains that family and re-estimates its thresholds. GBT narrowly leads both validation PR-AUC and test F1.

| RF policy | Score threshold (rounded) | F1 | Recall | Precision |
|---|---:|---:|---:|---:|
| Validation maximum F1 | 0.3922 | 0.7413 | 0.7569 | 0.7264 |
| Early warning | 0.2460 | 0.7184 | 0.8535 | 0.6202 |

Use the full precision thresholds in results/evaluation.json. The historical warning policy detected 489 of 593 station episodes with a median of 4 hours of advance notice among hits. Its false-positive rate was 8.76% of known negative target hours. Its false discovery fraction was 37.98% of alerts with known outcomes. These denominators answer different questions.

## Boundaries and failure modes

This is a course prototype. Seasonal shifts, missing measurements, changes in station coverage and unusual weather can reduce performance. The 32-tree station study uses different models from the primary RF. Held-out sites require recent observations and access to the network. Final replay parity tests corrected records after late arrivals. They do not certify each first-issued warning. The holdout year was previously examined in the original project. An independent deployment study would require newer data.

Intended uses include teaching, reproducing the comparison and investigating historical events. Excluded uses include clinical decisions, public emergency alerts and direct application in another city. Refit and validate on local measurements before any pilot.
