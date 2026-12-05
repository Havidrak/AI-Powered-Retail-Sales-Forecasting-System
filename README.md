# AI-Powered Retail Sales Forecasting System

A local Flask dashboard for retailers who need sales estimates, customer groups and stock planning from transaction exports. Upload CSV, XLSX or legacy XLS, then use the Business, Customer and Stocks dashboards or ask the sales assistant. Existing dashboard routes and controls are available.

## Install and run

Use Python 3.11 or 3.12. From this folder on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` and upload the [synthetic sales example](examples/synthetic_sales.csv). The development entry point binds to loopback with debug disabled. To use the bundled WSGI server locally, run `.venv\Scripts\python.exe -m waitress --listen=127.0.0.1:5000 app:app`.

Keep deployment sessions stable by setting a random `RETAIL_SECRET_KEY` in the environment. When serving behind HTTPS, set `RETAIL_HTTPS=1`. `RETAIL_UPLOAD_FOLDER` can override the private default `instance/uploads/`. The app has no user-account system, so leave it on loopback or place it behind authentication and rate limits. Delete expired uploads using your own retention process. The audit found a hardcoded Hugging Face token in the original source. If it is still active, revoke it in Hugging Face.

## What the app measures

| Area | Implementation |
| --- | --- |
| Data | `retail_data.py` reads explicit aliases for dates, line totals, prices, units and IDs. It rejects incompatible worksheet schemas and records missing data and duplicate counts. |
| Forecasting | `forecasting.py` compares naive, weekly seasonal naive, recursive Random Forest and damped Holt exponential smoothing. It exposes walk-forward validation and chronological holdout scores. |
| Business | `logic_business.py` exposes measured sales summaries, future point estimates and holdout charts. `templates/` renders these values using locally served Chart.js 4.5.1. |
| Customer | `logic_customer.py` builds RFM profiles, evaluates eligible K-Means candidates with silhouette, and labels inactivity by observed purchase recency. |
| Stocks | `logic_stocks.py` produces per-item 30-day demand baselines. Reorder calculations assume seven days of supplier lead time. Items without an observed stock field start from a clearly labeled, editable scenario. |
| Chat | `assistant_chat.py` answers common questions with recorded aggregates and offers an optional local TinyLlama response for other questions. |

Revenue modeling uses daily calendar totals, a cap of 730 recent observations, and zero recorded revenue on gaps within the observed window. Random Forest uses seven past daily totals and weekday terms. Three expanding validation origins set the lowest-RMSE method. The final untouched period scores candidates separately. Each workbook had a 30-day test horizon. The dashboard refits on available history and projects as far as 90 days. The extrapolation beyond 30 days has no separate holdout evaluation. MAPE excludes zero actuals, sMAPE assigns zero error when both values are zero, and WAPE is unavailable when all holdout actuals are zero. Amounts are presented with the original dashboard's MYR display convention. The supplied files do not verify currency, so benchmark tables retain source-currency units.

| Supplied file | Accepted rows | Validation selection | Holdout RMSE, source currency/day | Holdout WAPE |
| --- | ---: | --- | ---: | ---: |
| Cleaned sales workbook | 7,500 | Damped exponential smoothing | 7,889.02 | 47.83% |
| Retail sales CSV | 1,000 | Damped exponential smoothing | 1,004.77 | 54.86% |
| Purchase history workbook | 356 | Random Forest | 45.45 | 72.89% |

All three validation selections beat both naive methods on holdout **RMSE**. On the cleaned workbook naive had lower WAPE, and the validation winner had higher test RMSE than a competing fitted model on two of the three files. These are short, historical evaluations, and their forecasting errors are material.

## Chatbot

The default chatbot uses exact dataset facts. For optional local generation, install `requirements-chat.txt`, cache [TinyLlama 1.1B Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) or use a locally saved checkpoint, then set `RETAIL_TINYLLAMA_MODEL` to its cache identifier or local directory. The Flask process loads the model only on the first eligible prompt. Model loading is local-only. It receives aggregate statistics and question text. The route bounds requests to 500 characters and waits up to ten seconds for a local generation. An in-flight task may finish in the background. Generated replies are labeled. Recorded revenue and customer counts remain deterministic.

## Verification and reports

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.venv\Scripts\python.exe -m unittest discover -v
.venv\Scripts\python.exe -m benchmark --data 'C:\path\to\authorized-inputs' --out benchmark_results
```

The published reports retain the measured audit results. To reproduce them, supply authorized copies of `cleaned_sales_data.xlsx`, `retail_sales_dataset.csv`, and `Customer-Purchase-History.xlsx` in the local input folder. The bundled synthetic demo exercises the dashboard and is separate from those measurements. GitHub Actions runs the local unit and integration suite without private inputs or model downloads. See [.env.example](.env.example) for environment variable names.

- [Data quality](reports/data_quality_report.md)
- [Model evaluation](reports/model_evaluation.csv) · [Model comparison](reports/model_comparison.png) · [Actual vs. predicted holdouts](reports/holdout_forecasts.png)
- [Customer segmentation](reports/customer_segmentation_report.md)
- [Performance benchmark](reports/performance_benchmark.csv)
- [Test results](reports/test_results.md)
- [Verified resume bullets](reports/resume_evidence.md)

## Audit and remaining limitations

The original app selected fields by substrings, trained Random Forest and smoothing without holdouts, advertised fixed confidence and drew noise-based intervals. Inventory forecasts retrained an ensemble per item, and warnings could be displayed without stock. Customer processing invented IDs for anonymous sales and loaded serialized models trained on different inputs. The chatbot loaded on startup, reparsed files, and could repeat unverified numbers. Uploads reused filenames, accepted arbitrary types and embedded raw dashboard JSON in HTML.

The improved flow uses a single validated transaction frame per upload, bounded process-local caching, fresh customer profiles, measured dashboard errors, session-specific random storage paths, CSRF checks, sanitized errors and offline chart assets. Customer models are fitted to the current input. Uploads accept a 16 MiB request, up to 100,000 data rows and at most 100 columns. Private uploads and illustrative stock scenarios must be managed locally.

Missing dates may represent unavailable exports rather than zero demand. The source shows concentrated or one-purchase customer identifiers, and group assignments are descriptive. Reorder levels have fixed planning assumptions, with no supplier or stockout backtest. Models do not incorporate future promotions or weather. The project has been exercised locally. Public deployment, production concurrency and field impact still require separate validation.

References: [Forecasting: Principles and Practice](https://otexts.com/fpp3/tscv.html), [Flask file uploads](https://flask.palletsprojects.com/en/stable/patterns/fileuploads/), [Hugging Face Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation).
