from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import assistant_chat
from app import business_for, create_app, dataset_for
from forecasting import evaluate_forecast, fit_model, metrics
from logic_customer import generate_dashboard_data, segment_customers
from logic_stocks import inventory_rows
from retail_data import DataError, dates, prepare_sales


def fixture_frame():
    return pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=100),
        "Price per Unit": 10, "Quantity": np.arange(100) % 8 + 1,
        "Total Amount": (np.arange(100) % 8 + 1) * 10,
        "Product": ["Notebook", "Pen"] * 50, "Product Category": "Office",
        "Customer ID": [f"C{i % 26}" for i in range(100)],
        "Transaction ID": [f"Order-{i}" for i in range(100)],
    })


class PreparationTests(TestCase):
    def test_explicit_total_beats_price_and_interoperates_with_gaps(self):
        raw = pd.DataFrame({"Date": ["2025-01-02", "2025-01-04", "invalid", "2025-01-04"],
                            "Unit Price": ["RM 12", "RM 10", 4, "RM 10"], "Quantity": [2, 3, 1, 3],
                            "Total Amount": ["RM 19", "", 10, ""]})
        dataset = prepare_sales({"Sales": raw})
        self.assertEqual(dataset.daily("revenue").tolist(), [19, 0, 30])
        self.assertEqual(dataset.profiles[0]["duplicates"], 1)
        self.assertEqual(dataset.profiles[0]["invalid_dates"], 1)

    def test_iso_ambiguous_text_and_excel_dates(self):
        parsed = dates(pd.Series(["2025-04-03", "03/04/2025", 45658]))
        self.assertEqual(parsed.dt.strftime("%Y-%m-%d").tolist(), ["2025-04-03", "2025-04-03", "2025-01-01"])

    def test_compatible_monthly_sheets_and_rejects_mixed_schema(self):
        raw = fixture_frame()
        result = prepare_sales({"Jan": raw.iloc[:30], "Feb onwards": raw.iloc[30:]})
        self.assertEqual(len(result.rows), 100)
        with self.assertRaisesRegex(DataError, "incompatible"):
            prepare_sales({"Jan": raw, "Different": raw.drop(columns="Customer ID")})


class ForecastTests(TestCase):
    def test_error_definitions_with_zero_actuals(self):
        result = metrics([0, 10], [2, 8])
        self.assertAlmostEqual(result["rmse"], 2)
        self.assertAlmostEqual(result["mae"], 2)
        self.assertAlmostEqual(result["mape"], 20)
        self.assertAlmostEqual(result["smape"], (200 + (200 * 2 / 18)) / 2)
        self.assertAlmostEqual(result["wape"], 40)
        self.assertIsNone(metrics([0, 0], [0, 1])["wape"])

    def test_weekly_naive_and_short_history(self):
        expected = [14, 15, 16, 17, 18, 19, 20, 14]
        self.assertEqual(fit_model("Seasonal naive", np.arange(21), 0)(8).tolist(), expected)
        result = evaluate_forecast(pd.Series([1, 3], index=pd.date_range("2025-01-01", periods=2)))
        self.assertEqual(result.method, "Naive")
        self.assertEqual(result.test_metrics, {})
        self.assertEqual(result.values.tolist(), [3] * 90)

    def test_final_holdout_actuals_cannot_change_validation_or_predictions(self):
        series = pd.Series(np.arange(68, dtype=float), index=pd.date_range("2025-01-01", periods=68))
        altered = series.copy()
        altered.iloc[-10:] += 500
        with patch("forecasting.MODELS", ("Naive", "Seasonal naive")):
            original = evaluate_forecast(series)
            updated = evaluate_forecast(altered)
        self.assertEqual(original.method, updated.method)
        self.assertEqual([r["validation"]["rmse"] for r in original.comparison],
                         [r["validation"]["rmse"] for r in updated.comparison])
        pd.testing.assert_series_equal(original.holdout["predicted"], updated.holdout["predicted"])
        self.assertNotEqual(original.test_metrics["rmse"], updated.test_metrics["rmse"])
        self.assertEqual(original.holdout.index[-1], series.index[-1])
        self.assertEqual(original.values.index[0], series.index[-1] + pd.Timedelta(days=1))


class AnalyticsTests(TestCase):
    def test_stock_without_snapshots_is_a_scenario_and_uses_one_calendar(self):
        dataset = prepare_sales({"Sales": fixture_frame()})
        stocks = inventory_rows(dataset)
        self.assertEqual(len(stocks), 2)
        self.assertTrue(all(row["recorded_stock"] is None and row["stock_source"] == "Scenario input" for row in stocks))
        self.assertEqual(stocks[0]["forecast_dates"], stocks[1]["forecast_dates"])
        self.assertTrue(all(row["target_stock"] >= row["rop"] for row in stocks))

    def test_rfm_is_reproducible_and_reports_quality(self):
        rows = []
        for customer in range(30):
            cohort = customer // 10
            for order in range(1 + cohort * 3):
                rows.append({"Date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=30 * cohort + order),
                             "Customer ID": f"C{customer}", "Transaction ID": f"O{customer}-{order}",
                             "Total Amount": (cohort + 1) * (10 + customer % 10)})
        dataset = prepare_sales({"Sales": pd.DataFrame(rows)})
        segments = segment_customers(dataset)
        again = segment_customers(dataset)
        self.assertEqual(segments.k, max(segments.scores, key=segments.scores.get))
        self.assertEqual(segments.silhouette, again.silhouette)
        self.assertEqual(segments.customers["cluster_name"].tolist(), again.customers["cluster_name"].tolist())
        self.assertEqual(generate_dashboard_data(dataset)["summary"]["total_customers"], 30)
        self.assertTrue(segments.customers["cluster_name"].value_counts().ge(segments.min_size).all())

    def test_no_identifiers_means_no_customer_inference(self):
        dataset = prepare_sales({"Sales": fixture_frame().drop(columns="Customer ID")})
        with self.assertRaisesRegex(DataError, "customer IDs"):
            segment_customers(dataset)


class FlaskTests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.app = create_app({"TESTING": True, "UPLOAD_FOLDER": self.directory.name, "LOCAL_CHAT_MODEL": None})
        self.client = self.app.test_client()
        self.client.get("/upload")
        with self.client.session_transaction() as session:
            self.csrf = session["csrf_token"]

    def upload(self, body=None, name="sales.csv"):
        if body is None:
            body = fixture_frame().to_csv(index=False).encode()
        return self.client.post("/upload", data={"csrf_token": self.csrf, "file": (BytesIO(body), name)})

    def ask(self, question, **kwargs):
        return self.client.post("/ask", json={"question": question}, headers={"X-CSRF-Token": self.csrf}, **kwargs)

    def test_routes_smoke_workflow_and_reuse(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/dashboard/business").status_code, 302)
        self.assertEqual(self.upload().status_code, 303)
        before = business_for.cache_info().hits
        for route in ("business", "customer", "stocks"):
            response = self.client.get(f"/dashboard/{route}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertIn(b"Forecast model comparison", self.client.get("/dashboard/business").data)
        self.assertGreater(business_for.cache_info().hits, before)

    def test_real_xlsx_upload(self):
        workbook = BytesIO()
        fixture_frame().to_excel(workbook, index=False, engine="openpyxl")
        self.assertEqual(self.upload(workbook.getvalue(), "Sales.XLSX").status_code, 303)

    def test_upload_isolated_and_invalid_replacement_keeps_good_session(self):
        self.assertEqual(self.upload().status_code, 303)
        valid = next(Path(self.directory.name).iterdir())
        self.assertNotEqual(valid.name, "sales.csv")
        self.assertEqual(self.upload(b"not a usable file", "same.csv").status_code, 422)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [valid])
        self.assertEqual(self.app.test_client().get("/dashboard/business").status_code, 302)
        self.assertEqual(self.upload(b"invalid", "not-workbook.xlsx").status_code, 422)
        self.assertEqual(self.upload(b"invalid", "not-workbook.xls").status_code, 422)

    def test_bad_extension_csrf_and_size_limits(self):
        self.assertEqual(self.upload(b"no", "file.html").status_code, 400)
        self.assertEqual(self.client.post("/upload", data={}).status_code, 403)
        with patch.dict(self.app.config, MAX_CONTENT_LENGTH=256):
            self.assertEqual(self.upload().status_code, 413)

    def test_chat_grounded_answers_and_metadata(self):
        self.assertEqual(self.ask("total revenue").status_code, 409)
        self.assertEqual(self.upload().status_code, 303)
        expected = fixture_frame()["Total Amount"].sum()
        answers = {"What is total revenue?": f"{expected:,.2f}", "How many customers?": "26",
                   "Top category": "Office", "Summarize the sales": "100 dated sales rows"}
        for question, fragment in answers.items():
            payload = self.ask(question).get_json()
            self.assertEqual(payload["source"], "data")
            self.assertIn(fragment, payload["answer"])
        self.assertEqual(self.ask("Forecast tomorrow").get_json()["source"], "forecast")

    def test_chat_rejects_non_json_malformed_overlong_and_wrong_types(self):
        request_headers = {"X-CSRF-Token": self.csrf}
        self.assertEqual(self.client.post("/ask").status_code, 415)
        self.assertEqual(self.client.post("/ask", json={"question": "Hi"}).status_code, 403)
        self.assertEqual(self.client.post("/ask", data="{", content_type="application/json",
                                          headers=request_headers).status_code, 400)
        for question in (" ", 123, "x" * 501):
            self.assertEqual(self.ask(question).status_code, 400)
        self.assertEqual(self.ask("x" * 9000).status_code, 413)

    def test_tinyllama_optional_route_and_timeout_fallback(self):
        self.upload()
        with patch.dict(self.app.config, LOCAL_CHAT_MODEL="local-model"):
            with patch("assistant_chat.local_pipeline") as load:
                tokenizer, predictor = Mock(), Mock(return_value=[{"generated_text": "This data has no supplier information."}])
                tokenizer.apply_chat_template.return_value = "prompt"
                load.return_value = tokenizer, predictor
                result = self.ask("Which supplier should I choose?").get_json()
                self.assertEqual(result["source"], "tinyllama")
                self.assertIn("supplier", result["answer"])
            with patch("assistant_chat.local_pipeline", side_effect=OSError):
                self.assertEqual(self.ask("Which supplier should I choose?").get_json()["source"], "data")
            with patch("assistant_chat._WORKER.submit") as submit:
                submit.return_value.result.side_effect = TimeoutError
                try:
                    self.assertEqual(self.ask("Which supplier should I choose?").get_json()["source"], "data")
                finally:
                    assistant_chat._MODEL_LOCK.release()
