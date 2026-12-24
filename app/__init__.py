import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from flask import Flask, render_template, request, abort, redirect, url_for, jsonify
from dotenv import load_dotenv
from werkzeug.middleware.proxy_fix import ProxyFix

load_dotenv()

# Limits on live analysis. They are kept in memory, so run a single server process.
MAX_PER_VISITOR_HOUR = int(os.environ.get("MAX_ANALYSES_PER_VISITOR_HOUR", 5))
MAX_PER_DAY = int(os.environ.get("MAX_ANALYSES_PER_DAY", 50))
TICKER_PATTERN = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,9}")

_analysis_lock = threading.Lock()
_limit_lock = threading.Lock()
_recent_runs = deque()  # (timestamp, visitor)


def allow_analysis(visitor):
    """Record a run and return True, or return False if a limit has been reached."""
    now = time.time()
    with _limit_lock:
        while _recent_runs and now - _recent_runs[0][0] > 86400:
            _recent_runs.popleft()
        in_last_hour = sum(1 for t, v in _recent_runs if v == visitor and now - t < 3600)
        if len(_recent_runs) >= MAX_PER_DAY or in_last_hour >= MAX_PER_VISITOR_HOUR:
            return False
        _recent_runs.append((now, visitor))
        return True


DATA_PATH = Path(__file__).parent / "testdata" / "reports.json"
MOCK_DATA_PATH = Path(__file__).parent / "testdata" / "mock_reports.json"

LAYOUT_TEMPLATES = {
    "linear": "report_linear.html",
    "compact": "report_compact.html",
    "sidebar": "report_sidebar.html",
}


def load_companies():
    """
    Load real companies reports database, falling back to mock data if not generated yet.
    """
    path = DATA_PATH if DATA_PATH.exists() else MOCK_DATA_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)["companies"]


def save_company(company_data):
    """
    Save or update a company report in the real reports database.
    """
    if DATA_PATH.exists():
        try:
            with open(DATA_PATH, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {"companies": []}
    else:
        # Start by seeding with existing mock reports so they aren't lost
        try:
            with open(MOCK_DATA_PATH, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {"companies": []}

    companies = data.setdefault("companies", [])
    
    # Update if exists, otherwise append
    existing_idx = next((i for i, c in enumerate(companies) if c["id"] == company_data["id"]), None)
    if existing_idx is not None:
        companies[existing_idx] = company_data
    else:
        companies.append(company_data)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)




# What each accounting test asks, in plain words, for the home page
TEST_QUESTIONS = {
    "Piotroski F-Score": "Is the business getting stronger?",
    "Altman Z-Score": "Can it comfortably pay its debts?",
    "DuPont ROE": "Does it earn a good return for shareholders?",
    "ROIC vs WACC": "Does it earn more than its funding costs?",
    "Cash Quality": "Does its profit turn into cash?",
    "Beneish M-Score": "Do the accounts look trustworthy?",
}
EXAMPLE_IDS = ["tsla", "aapl", "nvda", "amc"]


def format_dollars(value):
    if not isinstance(value, (int, float)):
        return "Not reported"
    sign = "\u2212" if value < 0 else ""
    value = abs(value)
    for size, unit in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if value >= size:
            return f"{sign}${value / size:.1f} {unit}"
    return f"{sign}${value:,.0f}"


def statement_figures(company):
    """The latest year's headline figures from a saved report."""
    altman = (company.get("raw_details") or {}).get("altman") or {}
    data = altman.get("data") or {}
    years = data.get("year") or {}
    row = next((k for k, y in years.items() if y == altman.get("year")), None)
    names = ["Total Revenue", "Net Income", "EBITDA", "Total Assets", "Total Liabilities"]
    return [(n.capitalize() if n != "EBITDA" else n, format_dollars(data[n].get(row))) for n in names if row and n in data]


def create_app():
    app = Flask(__name__)
    app.jinja_env.filters["dollars"] = format_dollars
    # The host's proxy passes on the visitor's address
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

    @app.context_processor
    def summary_settings():
        enabled = bool(os.environ.get("MISTRAL_API_KEY"))
        return {
            "ai_enabled": enabled,
            "ai_model": os.environ.get("MISTRAL_MODEL") or "mistral-large-latest",
        }

    @app.route("/")
    def portfolio():
        companies = sorted(load_companies(), key=lambda c: -c["agreement"]["gap_points"])
        by_id = {c["id"]: c for c in companies}
        examples = [by_id[i] for i in EXAMPLE_IDS if i in by_id]
        featured = examples[0] if examples else None
        if featured:
            featured["short_name"] = re.split(r",| Inc| Corp", featured["name"])[0]
        return render_template(
            "portfolio.html",
            companies=companies,
            examples=examples,
            featured=featured,
            figures=statement_figures(featured) if featured else [],
            questions=TEST_QUESTIONS,
        )

    @app.route("/report/<company_id>")
    def report(company_id):
        companies = load_companies()
        company = next((c for c in companies if c["id"] == company_id), None)
        if company is None:
            abort(404)

        layout = request.args.get("layout", "linear")
        template_name = LAYOUT_TEMPLATES.get(layout, "report_linear.html")
        return render_template(
            template_name,
            company=company,
            layout=layout,
            all_companies=companies,
        )

    @app.route("/analyze", methods=["POST"])
    def analyze():
        ticker = request.form.get("ticker", "").strip().upper()
        if not ticker:
            return redirect(url_for("portfolio"))
        return render_template("loading.html", ticker=ticker)

    @app.route("/api/analyze/<ticker>")
    def api_analyze(ticker):
        ticker = ticker.strip().upper()
        if not ticker:
            return jsonify({"status": "error", "message": "Ticker cannot be empty."}), 400
        if not TICKER_PATTERN.fullmatch(ticker):
            return jsonify({"status": "error", "message": "That doesn't look like a stock ticker."}), 400
        if not allow_analysis(request.remote_addr):
            return jsonify({"status": "error", "message": "The live analysis limit has been reached. Please try again later, or browse the saved reports."}), 429

        try:
            from financial_analysis import generate_json_report
            
            # One analysis at a time, to keep memory use down
            with _analysis_lock:
                mapped = generate_json_report(ticker)
                if not mapped:
                    return jsonify({"status": "error", "message": f"Could not generate report for {ticker}."}), 400
                save_company(mapped)
            
            return jsonify({"status": "success", "company_id": mapped["id"]})
        except Exception:
            import traceback
            traceback.print_exc()
            return jsonify({"status": "error", "message": f"Could not analyze {ticker}. Check the ticker, or try again later."}), 500

    @app.route("/methodology")
    def methodology():
        return render_template("methodology.html")

    return app
