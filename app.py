import os
import shutil
import subprocess
import webbrowser
from threading import Timer
from flask import Flask, render_template, redirect, url_for, jsonify, request, session
from werkzeug.security import check_password_hash
import sqlite3
from dotenv import load_dotenv
load_dotenv(override=True)

app = Flask(__name__)

# ==========================================
# EDIP AUTHENTICATION CONFIGURATION
# ==========================================
app.secret_key = os.environ.get(
    "EDIP_SECRET_KEY",
    "local-development-key-change-before-deployment"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

from sql_studio_bp import sql_studio_bp
app.register_blueprint(sql_studio_bp)

from dashboard_intelligence_api import dashboard_intelligence_bp
app.register_blueprint(dashboard_intelligence_bp)

from edip_ai_analyst import analyst_bp
app.register_blueprint(analyst_bp)

# ==========================================
# FUTURE PREDICTOR ENGINE
# ==========================================
from prediction_engine import (
    DEFAULT_DB_PATH,
    PredictionError,
    _load_indicator
)
from future_predictor_insights import (
    generate_forecast_insight,
    InsightError
)
from scenario_engine import generate_scenarios


# ==========================================
# CROSS-DOMAIN INTELLIGENCE ENGINE
# ==========================================
from cross_domain_engine import (
    CrossDomainError,
    list_indicators as list_cross_domain_indicators,
    analyze_pair as analyze_cross_domain_pair,
    discover_relationships,
    list_selectable_indicators,
    analyze_selected_indicators
)

# ==========================================
# EDIP GLOBAL AUTHENTICATION
# ==========================================

# ==========================================
# EDIP GLOBAL AUTHENTICATION
# ==========================================

@app.before_request
def require_login():

    # Allow login page and static files
    allowed_endpoints = ["login", "static"]

    if request.endpoint in allowed_endpoints:
        return

    # Require authentication for everything else
    if not session.get("logged_in"):
        return redirect(url_for("login"))


# ==========================================
# LOGIN PAGE
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if session.get("logged_in"):
        return redirect(url_for("welcome"))

    error = None

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        # Fixed Login Credentials
        EXPECTED_USERNAME = "Ahmed"
        EXPECTED_PASSWORD = "123456"

        if (
            username == EXPECTED_USERNAME
            and password == EXPECTED_PASSWORD
        ):
            session.clear()
            session["logged_in"] = True

            return redirect(url_for("welcome"))

        error = "Invalid username or password. Please try again."

    return render_template("login.html", error=error)


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ==========================================
# EDIP WELCOME SCREEN
# ==========================================

@app.route("/welcome")
def welcome():

    return render_template("welcome.html")

# ==========================================
# EDIP NATIONAL INFOGRAPHIC INTRO
# ==========================================

@app.route("/infographic-intro")
def infographic_intro():
    return render_template("infographic_intro.html")
# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")



# ==========================================
# PROJECT PRESENTATION
# ==========================================
@app.route("/project-presentation")
def project_presentation():
    return render_template("project_presentation.html")


@app.route("/project-overview")
def project_overview():
    return redirect(url_for("project_presentation"))


# ==========================================
# NATIONAL DEVELOPMENT INFOGRAPHIC
# ==========================================
@app.route("/national-infographic")
def national_infographic():
    return render_template("national_infographic.html")


# ==========================================
# DEVELOPMENT DASHBOARD
# ==========================================
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/national-overview")
def national_overview():
    return redirect(url_for("project_presentation"))


# ==========================================
# AI HUB
# ==========================================
@app.route("/ai")
def ai_hub():
    return render_template("ai_hub.html")


@app.route("/sql-studio")
def sql_studio():
    return render_template("sql_studio.html")
# ==========================================
# AI ANALYST
# ==========================================
@app.route("/ai-analyst")
def ai_analyst():
    return render_template("ai_analyst.html")


# ==========================================
# FUTURE PREDICTOR PAGE
# ==========================================
@app.route("/future-predictor")
def future_predictor():
    return render_template("future_predictor.html")


# ==========================================
# API: GET ELIGIBLE INDICATORS
# ==========================================
@app.route("/api/future-predictor/indicators", methods=["GET"])
def future_predictor_indicators():

    domain = request.args.get("domain", "Economy")

    allowed_domains = ["Economy", "Environment", "Social"]

    if domain not in allowed_domains:
        return jsonify({"error": "Invalid development domain."}), 400

    conn = sqlite3.connect(DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
            """
            SELECT indicator_id, indicator_name, domain, unit, frequency
            FROM indicators
            WHERE domain = ?
            ORDER BY indicator_name
            """,
            (domain,)
        ).fetchall()
    finally:
        conn.close()

    eligible = []

    # Keep only indicators that pass the forecasting engine's
    # annual-series, dimension, continuity, and minimum-history checks.
    for row in rows:
        try:
            _load_indicator(row["indicator_id"], DEFAULT_DB_PATH)

            eligible.append({
                "indicator_id": row["indicator_id"],
                "indicator_name": row["indicator_name"],
                "domain": row["domain"],
                "unit": row["unit"],
                "frequency": row["frequency"]
            })

        except PredictionError:
            continue

    return jsonify({
        "domain": domain,
        "count": len(eligible),
        "indicators": eligible
    })


# ==========================================
# API: GENERATE FORECAST + SCENARIOS
# ==========================================
@app.route("/api/future-predictor/predict", methods=["POST"])
def future_predictor_predict():

    data = request.get_json(silent=True) or {}

    try:
        indicator_id = int(data.get("indicator_id"))
        target_year = int(data.get("target_year"))
        adjustment_pct = float(data.get("adjustment_pct", 1.0))

        result = generate_scenarios(
            indicator_id=indicator_id,
            target_year=target_year,
            db_path=DEFAULT_DB_PATH,
            adjustment_pct=adjustment_pct
        )

        return jsonify(result)

    except (TypeError, ValueError):
        return jsonify({
            "error": "Please provide a valid indicator, target year, and scenario intensity."
        }), 400

    except PredictionError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        app.logger.exception("Future Predictor error")
        return jsonify({
            "error": "An unexpected error occurred while generating the forecast."
        }), 500


# ==========================================
# API: AI FORECAST INSIGHTS
# ==========================================
@app.route("/api/future-predictor/insights", methods=["POST"])
def future_predictor_insights():

    data = request.get_json(silent=True) or {}

    try:
        forecast_result = data.get("forecast_result")

        if not forecast_result:
            return jsonify({"error": "Forecast data is required."}), 400

        insight = generate_forecast_insight(
            forecast_result,
            language=data.get("language", "Arabic")
        )

        return jsonify({"insight": insight})

    except InsightError as error:
        return jsonify({"error": str(error)}), 503

    except Exception:
        app.logger.exception("AI Insights error")
        return jsonify({
            "error": "Could not generate AI interpretation."
        }), 500


# ==========================================
# DASHBOARD INTELLIGENCE
# ==========================================
@app.route("/dashboard-intelligence")
def dashboard_intelligence():
    return render_template("dashboard_intelligence.html")


# ==========================================
# CROSS-DOMAIN INTELLIGENCE PAGE
# ==========================================
@app.route("/cross-domain-intelligence")
def cross_domain_intelligence():
    return render_template("cross_domain_intelligence.html")


# ==========================================
# API: CROSS-DOMAIN INDICATORS
# ==========================================
@app.route("/api/cross-domain/indicators", methods=["GET"])
def cross_domain_indicators():

    domain = request.args.get("domain")

    try:
        indicators = list_cross_domain_indicators(
            domain=domain,
            db_path=DEFAULT_DB_PATH
        )

        return jsonify({
            "count": len(indicators),
            "domain": domain or "All",
            "indicators": indicators
        })

    except CrossDomainError as error:
        return jsonify({"error": str(error)}), 400

    except Exception:
        app.logger.exception("Cross-Domain indicators API error")

        return jsonify({
            "error": "Could not load Cross-Domain indicators."
        }), 500


# ==========================================
# API: AUTOMATIC RELATIONSHIP DISCOVERY
# ==========================================
@app.route("/api/cross-domain/discover", methods=["POST"])
def cross_domain_discover():

    data = request.get_json(silent=True) or {}

    try:

        domains = data.get("domains")

        if isinstance(domains, str):
            domains = [
                part.strip()
                for part in domains.split(",")
                if part.strip()
            ]

        elif domains is not None and not isinstance(domains, list):
            return jsonify({
                "error": "Domains must be a list of domain names."
            }), 400

        min_overlap = int(data.get("min_overlap", 8))
        top = int(data.get("top", 20))
        metric = data.get("metric", "detrended")

        result = discover_relationships(
            db_path=DEFAULT_DB_PATH,
            domains=domains,
            min_overlap=min_overlap,
            metric=metric,
            top=top
        )

        return jsonify(result)

    except (TypeError, ValueError):

        return jsonify({
            "error": "Invalid discovery settings. Check minimum overlap and result limit."
        }), 400

    except CrossDomainError as error:

        return jsonify({"error": str(error)}), 400

    except Exception:

        app.logger.exception("Cross-Domain discovery API error")

        return jsonify({
            "error": "An unexpected error occurred during relationship discovery."
        }), 500


# ==========================================
# API: ANALYZE A SELECTED INDICATOR PAIR
# ==========================================
@app.route("/api/cross-domain/analyze", methods=["POST"])
def cross_domain_analyze():

    data = request.get_json(silent=True) or {}

    try:

        indicator_x_id = int(data.get("indicator_x_id"))
        indicator_y_id = int(data.get("indicator_y_id"))

        result = analyze_cross_domain_pair(
            indicator_x_id=indicator_x_id,
            indicator_y_id=indicator_y_id,
            db_path=DEFAULT_DB_PATH
        )

        return jsonify(result)

    except (TypeError, ValueError):

        return jsonify({
            "error": "Please provide two valid indicator IDs."
        }), 400

    except CrossDomainError as error:

        return jsonify({"error": str(error)}), 400

    except Exception:

        app.logger.exception("Cross-Domain pair analysis API error")

        return jsonify({
            "error": "Could not analyze the selected indicator pair."
        }), 500


# ==========================================
# API: LIST MANUALLY SELECTABLE INDICATORS
# ==========================================
@app.route("/api/cross-domain/selectable-indicators", methods=["GET"])
def cross_domain_selectable_indicators():
    domain = request.args.get("domain")

    try:
        indicators = list_selectable_indicators(
            domain=domain,
            db_path=DEFAULT_DB_PATH
        )
        return jsonify({
            "domain": domain or "All",
            "count": len(indicators),
            "indicators": indicators
        })
    except CrossDomainError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Cross-Domain selectable indicators API error")
        return jsonify({
            "error": "Could not load selectable indicators."
        }), 500


# ==========================================
# API: ANALYZE TWO OR THREE SELECTED INDICATORS
# ==========================================
@app.route("/api/cross-domain/analyze-selected", methods=["POST"])
def cross_domain_analyze_selected():
    data = request.get_json(silent=True) or {}

    try:
        indicator_ids = data.get("indicator_ids")
        result = analyze_selected_indicators(
            indicator_ids=indicator_ids,
            db_path=DEFAULT_DB_PATH
        )
        return jsonify(result)
    except CrossDomainError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Cross-Domain selected indicators analysis error")
        return jsonify({
            "error": "Could not analyze the selected indicators."
        }), 500



# ==========================================
# OPEN DASHBOARD INTELLIGENCE IN EXTERNAL BROWSER
# ==========================================
@app.route("/open-dashboard-external")
def open_dashboard_external():

    dashboard_url = url_for(
        "dashboard_intelligence",
        _external=True
    )

    # Chrome installation paths
    chrome_paths = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(
            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
        )
    ]

    # Find Chrome
    chrome = shutil.which("chrome")

    if not chrome:
        chrome = next(
            (path for path in chrome_paths if os.path.exists(path)),
            None
        )

    try:
        if chrome:
            subprocess.Popen([
                chrome,
                "--new-window",
                dashboard_url
            ])

            return jsonify({
                "success": True,
                "browser": "Google Chrome"
            })

        # Try Microsoft Edge if Chrome is unavailable
        edge = shutil.which("msedge")

        if edge:
            subprocess.Popen([
                edge,
                "--new-window",
                dashboard_url
            ])

            return jsonify({
                "success": True,
                "browser": "Microsoft Edge"
            })

        return jsonify({
            "success": False,
            "error": "Chrome or Edge was not found."
        }), 500

    except Exception as error:
        app.logger.exception("External browser launch failed")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# ==========================================
# RUN APPLICATION
# ==========================================
if __name__ == "__main__":

    def open_login():
        webbrowser.open_new("http://127.0.0.1:5000/login")

    Timer(1.5, open_login).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )