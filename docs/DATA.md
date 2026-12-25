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
