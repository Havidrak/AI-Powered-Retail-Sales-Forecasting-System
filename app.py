"""Flask entry point for local retail sales analysis."""

from functools import lru_cache
from hmac import compare_digest
import os
from pathlib import Path
import re
from secrets import token_hex, token_urlsafe

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from assistant_chat import answer_question
from logic_business import analyze_sales_data
from logic_customer import generate_dashboard_data
from logic_stocks import process_restock_data
from retail_data import DataError, SUPPORTED, load_sales


@lru_cache(maxsize=8)
def dataset_for(path):
    return load_sales(path)


@lru_cache(maxsize=8)
def business_for(path):
    return analyze_sales_data(dataset_for(path))


@lru_cache(maxsize=8)
def customer_for(path):
    return generate_dashboard_data(dataset_for(path))


@lru_cache(maxsize=8)
def stocks_for(path):
    return process_restock_data(dataset_for(path))[0]


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.getenv("RETAIL_SECRET_KEY") or token_hex(32),
        UPLOAD_FOLDER=os.getenv("RETAIL_UPLOAD_FOLDER") or str(Path(app.instance_path) / "uploads"),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=128 * 1024,
        MAX_FORM_PARTS=8,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("RETAIL_HTTPS") == "1",
        LOCAL_CHAT_MODEL=os.getenv("RETAIL_TINYLLAMA_MODEL"),
    )
    if config:
        app.config.update(config)

    def csrf_token():
        if "csrf_token" not in session:
            session["csrf_token"] = token_urlsafe(24)
        return session["csrf_token"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    def good_csrf(value):
        expected = session.get("csrf_token")
        return isinstance(value, str) and isinstance(expected, str) and compare_digest(value, expected)

    def active_path():
        filename = session.get("current_file")
        if not isinstance(filename, str) or not re.fullmatch(r"[0-9a-f]{32}\.(?:csv|xlsx|xls)", filename):
            return None
        root = Path(app.config["UPLOAD_FOLDER"]).resolve()
        path = root / filename
        if not path.is_file() or path.resolve().parent != root:
            session.pop("current_file", None)
            return None
        return path

    @app.after_request
    def response_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'",
        )
        if request.endpoint != "static":
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def body_too_large(_error):
        if request.path == "/ask":
            return jsonify(answer="This chatbot request is too large."), 413
        flash("The upload exceeds the request size limit.")
        return render_template("upload.html"), 413

    @app.route("/")
    def welcome():
        return render_template("welcome.html")

    @app.route("/upload", methods=["GET", "POST"])
    def upload():
        if request.method == "GET":
            return render_template("upload.html")
        if not good_csrf(request.form.get("csrf_token")):
            flash("This upload form expired. Refresh the page and try again.")
            return render_template("upload.html"), 403
        file = request.files.get("file")
        ext = Path(file.filename).suffix.lower() if file and file.filename else ""
        if ext not in SUPPORTED:
            flash("Choose a CSV, XLSX or XLS file.")
            return render_template("upload.html"), 400
        destination = Path(app.config["UPLOAD_FOLDER"]).resolve() / f"{token_hex(16)}{ext}"
        try:
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            file.save(destination)
            dataset_for(destination)
        except (DataError, OSError) as error:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                app.logger.warning("Failed to remove an invalid upload")
            if isinstance(error, OSError):
                app.logger.exception("Unable to save or open an upload")
            flash(str(error) if isinstance(error, DataError) else "The file could not be stored.")
            return render_template("upload.html"), 422 if isinstance(error, DataError) else 503
        session["current_file"] = destination.name
        return redirect(url_for("business_dashboard"), code=303)

    @app.route("/dashboard/business")
    def business_dashboard():
        path = active_path()
        if path is None:
            return redirect(url_for("upload"))
        return render_template("business.html", analysis=business_for(path))

    @app.route("/dashboard/customer")
    def customer_dashboard():
        path = active_path()
        if path is None:
            return redirect(url_for("upload"))
        try:
            return render_template("customer.html", data=customer_for(path))
        except DataError as error:
            return render_template("unavailable.html", title="Customer dashboard", message=str(error)), 422

    @app.route("/dashboard/stocks")
    def stocks_dashboard():
        path = active_path()
        if path is None:
            return redirect(url_for("upload"))
        try:
            return render_template("stocks.html", data=stocks_for(path))
        except DataError as error:
            return render_template("unavailable.html", title="Stocks dashboard", message=str(error)), 422

    @app.route("/ask", methods=["POST"])
    def chat_ask():
        request.max_content_length = 8192
        if not request.is_json:
            return jsonify(answer="Send a JSON question."), 415
        if not good_csrf(request.headers.get("X-CSRF-Token")):
            return jsonify(answer="Refresh the page to continue chatting."), 403
        try:
            body = request.get_json()
        except BadRequest:
            return jsonify(answer="The question JSON is malformed."), 400
        question = body.get("question") if isinstance(body, dict) else None
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
            return jsonify(answer="Enter a question between 1 and 500 characters."), 400
        path = active_path()
        if path is None:
            return jsonify(answer="Please upload a file first.", source="unavailable"), 409
        answer, source = answer_question(dataset_for(path), question.strip(), lambda: business_for(path),
                                         app.config["LOCAL_CHAT_MODEL"])
        return jsonify(answer=answer, source=source)

    @app.errorhandler(DataError)
    def unavailable(error):
        if request.path == "/ask":
            return jsonify(answer=str(error), source="unavailable"), 422
        return render_template("unavailable.html", title="Analysis unavailable", message=str(error)), 422

    @app.errorhandler(500)
    def server_error(_error):
        if request.path == "/ask":
            return jsonify(answer="The sales assistant is temporarily unavailable."), 500
        return render_template("unavailable.html", title="Something went wrong",
                               message="The dashboard could not be prepared. Please try again."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
