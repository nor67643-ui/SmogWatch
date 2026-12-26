# Data dictionary
Source: S. Chen, Beijing Multi-Site Air Quality, UCI ML Repository, 2017, doi:10.24432/C5RK5G, CC BY 4.0. 12 stations, 1 Mar 2013 to 28 Feb 2017, hourly, 420,768 rows. File checksums are in `docs/CHECKSUMS.md5`.

| Column | Unit | Meaning |
|---|---|---|
| No | - | row number within the file |
| year, month, day, hour | - | time of the reading |
| PM2.5, PM10, SO2, NO2, CO, O3 | ug/m3 | pollutant concentrations |
| TEMP, DEWP | deg C | temperature, dew point |
| PRES | hPa | pressure |
| RAIN | mm | precipitation |
| wd | 16 points | wind direction |
| WSPM | m/s | wind speed |
| station | - | station name |

`NA` marks a missing value.

## Evaluation files

The included raw files are unchanged. The dataset is credited to S. Chen, Beijing Multi-Site Air Quality, UCI Machine Learning Repository (2017), https://doi.org/10.24432/C5RK5G. Terms are available at https://creativecommons.org/licenses/by/4.0/. Derived tables apply the cleaning, feature engineering and splits described in the paper.

- results/episodes.csv contains the station and start timestamp of every event with six observed clean hours before three observed heavy hours. lead_hours is the earliest alert's lead in hours, or zero for a missed event.
- lake/pred contains Parquet rows with station, issue time, label y, filled current PM25, original current and future PM2.5, and score p. A missing outcome has a null y. Test scores include these rows for episode detection.
- results/transfer.json records held-out site groups and thresholds. Keys 0–3 refer to the four folds and key 4 to the matched full model.
