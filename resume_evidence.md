# Verified resume evidence

Use “supplied sales files” to describe the input provenance. Benchmark results were measured locally on the supplied data; chatbot browser and integration fixtures were synthetic.

## Five ATS-friendly resume bullets

- Built a Python and Flask retail forecasting pipeline that audited 8,869 input rows across three sales files and prepared 8,856 dated transactions for analysis.
- Benchmarked Random Forest and exponential smoothing against naive and seasonal naive baselines with walk-forward validation, achieving lower 30-day holdout RMSE than both baselines on all three datasets.
- Implemented RFM customer segmentation with scikit-learn K-Means and evaluated 5,833 and 1,000 customer profiles, measuring Silhouette Scores of 0.745 and 0.493 respectively.
- Profiled preprocessing, model training, 90-day inference and peak process memory across three datasets, measuring preprocessing at 51–181 ms and memory at 195–270 MiB.
- Added 16 passing automated tests with 90% Python statement coverage for forecast leakage, data quality, Flask validation, stock planning and chatbot fallbacks.

## Evidence map

| Claim | Reproducible evidence |
| --- | --- |
| Input and accepted rows | `retail_data.py`, `benchmark.py`, [data quality report](data_quality_report.md). Sum raw and accepted rows across the three listed files. |
| Baseline comparison | `forecasting.py`, [model evaluation](model_evaluation.csv), [holdout forecasts](holdout_forecasts.png). Filter `split=test`, compare selected methods' RMSE to both baselines. WAPE for the cleaned workbook is slightly higher than the naive baseline. |
| Customer sizes and quality | `logic_customer.py`, [customer segmentation report](customer_segmentation_report.md). The cleaned-workbook score uses the fixed 2,000-profile sample; the CSV uses all 1,000 eligible profiles. |
| Local runtime | `benchmark.py`, [performance benchmark](performance_benchmark.csv). Read `preprocessing_ms`, `final_training_ms`, `final_prediction_ms` and `peak_process_rss_mib`. Measurements use one fresh local process per supplied file. |
| Automated verification | `tests/test_retail.py`, [test results](test_results.md) and [coverage JSON](coverage.json). Run the commands in the test report. |

From the project directory, run `.venv\Scripts\python.exe -m benchmark --data uploads --out reports` to reproduce the analytical evidence. Training, inference and process memory measurements vary by machine. These results do not measure commercial impact.
