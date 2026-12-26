# What changed

1. The PM10 inconsistency rule preserves valid measurements when PM2.5 is missing. It still rejects pairs above the 10% tolerance.
2. A separate test grid is scored for every station-hour. Only the computation of hourly metrics requires a known measurement six hours later. Events are counted before that filter, including the last possible nine-hour window.
3. Spatial validation starts from raw records and excludes the three test sites when fitting medians, caps, neighbouring summaries, trees and thresholds. The 32-tree transfer comparison is a separate experiment with a matched control. At inference the operational network is present.
4. Primary model fitting retains the original eight candidates. The revised grid favours GBT by a narrow margin. The previously selected RF family remains the subject of the alert experiment. Both decision thresholds were recalibrated using only validation scores.
5. The dashboard is an offline forecast explorer. A separate Structured Streaming experiment replays a historical week. No real-time public service or physical sensor network is claimed.
6. The plan separates a reconstructed prototype schedule from a future pilot. No calendar dates, end-user adoption or field trial results were inferred.
7. The code, model pipelines, Parquet forecasts, dashboard, paper sources and reproducibility checks travel together. The earlier scalability and ablation scripts are optional. Previous scores are excluded from this revision.
