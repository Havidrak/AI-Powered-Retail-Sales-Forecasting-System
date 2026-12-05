# Verification results

December 5, 2026. Windows, Python 3.12, pandas 2.3.3, scikit-learn 1.7.2, statsmodels 0.14.6, Flask 3.1.2 and headless Chrome. The initial unittest discovery yielded zero tests. The updated suite passed **16 of 16 tests** in **10.081 seconds**.

| Check | Outcome |
| --- | --- |
| Data normalization | Passed. Explicit totals outrank unit prices, missing totals can be derived, Excel date serials and ambiguous dates are handled, gaps are visible, and mixed workbook schemas are rejected. |
| Forecast evaluation | Passed. Walk-forward scores and the holdout prediction vector stay unchanged when only holdout actuals are perturbed. Checked zero-denominator metrics, weekly baseline repetition and short-history behavior. |
| Customer and stock logic | Passed. K-Means is reproducible, cluster sizes meet the configured rule, absent IDs do not produce fictitious customers, and inventory scenarios share a consistent calendar. |
| Upload and routing | Passed. Tested the dashboard routes, isolation between sessions, cache reuse, CSV/XLSX upload, invalid XLS/XLSX, oversized payloads, missing CSRF and unsupported extensions. |
| Browser smoke | Passed on a synthetic CSV using the local Waitress server. Exercised the 30-day, 90-day and monthly controls, model comparison, holdout chart, customer chart, stock simulation and a grounded chat reply. A separately generated legacy XLS reached the dashboard with the expected recorded revenue and short-history status. |
| Chat request validation | Passed. Covered malformed JSON, missing file, wrong types, oversize questions, backend failure, time budget and the optional generation response label. |
| Benchmark | All three source files completed. The benchmark recorded 24 model/phase rows, 90 paired holdout points and two data-eligible customer segment reports. |

### Source statement coverage

| Module | Coverage |
| --- | ---: |
| Flask entry point | 88% |
| Chat assistant | 83% |
| Forecasting | 88% |
| Business dashboard logic | 92% |
| Customer segmentation | 95% |
| Stock logic | 96% |
| Data loading and normalization | 91% |
| **Total** | **90%** |

The [coverage JSON](coverage.json) records 648 source statements and 66 missed. The denominator covers seven application modules. Browser JavaScript and benchmark code were outside this coverage run.

### TinyLlama and representative questions

Two direct probes used cached TinyLlama 1.1B weights on CPU with offline mode enabled. A supplier question correctly elicited an unavailable-data answer. A summary prompt incorrectly claimed that the supplied aggregate facts were insufficient. The two-probe run, including the initial load, took about 142 seconds under the original test settings. This informed the deterministic summary path and the bounded, optional model path.

An end-to-end Flask test then used a **synthetic** three-row file. The revenue question returned RM 100.00, and the customer question returned two IDs. With real TinyLlama enabled, an unsupported supplier question reached the configured ten-second budget and returned the data fallback in 10.009 seconds. Optional generation labeling and forced failure cases were also tested with mocked model responses. The live run establishes that cached weights executed and that the HTTP fallback worked. It does not establish reliable advice or acceptable live-model latency.

### Benchmark method and limits

The three cases ran serially in separate local processes. Preprocessing includes dataset quality checks, normalization and daily aggregation. Workbook/CSV read time is separate. Training and inference are timed separately for the final selected model; the inference workload is 90 future daily predictions. Peak working-set memory includes the Python runtime, input frame, imports and analytics through model/segmentation work before saving figures. Timings represent one controlled run per file and are hardware-dependent. A production concurrency test and public deployment security assessment were outside this local verification.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.venv\Scripts\python.exe -m coverage run --source=app,assistant_chat,forecasting,retail_data,logic_business,logic_customer,logic_stocks -m unittest discover -v
.venv\Scripts\python.exe -m coverage report -m
.venv\Scripts\python.exe -m benchmark --data uploads --out reports
```
