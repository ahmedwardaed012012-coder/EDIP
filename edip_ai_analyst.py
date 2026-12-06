"""
EDIP AI Development Analyst
Database-grounded analytical engine with Gemini enhancement.
"""

from flask import Blueprint, request, jsonify
from pathlib import Path
import sqlite3
import os
import re

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:
    pass

# Gemini SDK
try:
    from google import genai
except ImportError:
    genai = None


analyst_bp = Blueprint(
    "edip_analyst",
    __name__,
    url_prefix="/api/analyst"
)

ROOT = Path(__file__).resolve().parent

DEFAULT_DB = ROOT / "database" / "edip_unified_final_candidate.db"

DB_PATH = Path(
    os.getenv("EDIP_DB_PATH", str(DEFAULT_DB))
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

BAD_UNIT_LABELS = {
    "check sheet",
    "specified in indicator names",
    "specified in indicator name",
    "specified in indicator names/source notes",
    "check source/indicator definition",
    "use source unit/metadata",
    "employment-to-population ratio; verify source units"
}


# =====================================================
# GEMINI CONFIGURATION
# =====================================================

def gemini_is_ready():
    return bool(
        GEMINI_API_KEY and genai is not None
    )


def enhance_answer_with_gemini(question, result):

    if not gemini_is_ready() or result.get("status") != "ok":

        result["ai_enhanced"] = False

        result["ai_note"] = (
            "Gemini غير متصل؛ تم عرض التحليل المحسوب مباشرة من قاعدة EDIP."
        )

        return result

    evidence = {
        "question": question,

        "indicator": {
            "name": (result.get("indicator") or {}).get("indicator_name"),
            "domain": (result.get("indicator") or {}).get("domain"),
            "unit": (result.get("indicator") or {}).get("unit"),
            "frequency": (result.get("indicator") or {}).get("frequency"),
        },

        "statistics_calculated_by_EDIP": result.get("statistics"),

        "observations_sample": [
            {
                "date": row.get("observation_date"),
                "value": row.get("value")
            }
            for row in (result.get("series") or [])[:40]
        ],

        "sources": result.get("sources", []),

        "database_answer": result.get("answer", "")
    }

    prompt = f"""
أنت محلل بيانات تنموية ضمن منصة EDIP الخاصة بمصر.

مهمتك تفسير نتائج التحليل والإجابة عن سؤال المستخدم
اعتماداً حصراً على بيانات EDIP المرفقة.

قواعد إلزامية:

1. لا تخترع أي رقم أو سنة أو وحدة أو مصدر.
2. لا تغيّر القيم أو الإحصاءات المحسوبة بواسطة EDIP.
3. إذا كانت الوحدة غير محددة، صرّح بذلك.
4. فرّق بين الارتباط والسببية.
5. لا تدّعِ أن التغير سببه عامل معين دون دليل.
6. لا تتنبأ بالمستقبل؛ هذه الأداة تقدم تحليلاً وصفياً فقط.
7. لا تضف معلومات من خارج البيانات.
8. حافظ على أسماء المؤشرات كما هي عند الحاجة.
9. اشرح النتائج بلغة واضحة ومهنية.
10. إذا كانت البيانات غير كافية، اذكر ذلك بوضوح.

بيانات EDIP:

{evidence}

أعد فقرتين إلى أربع فقرات قصيرة باللغة العربية.
لا تكرر جدول الأرقام كاملاً.
"""

    try:

        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        generated = (
            getattr(response, "text", None) or ""
        ).strip()

        if generated:

            result["database_answer"] = result.get("answer", "")

            result["answer"] = generated

            result["ai_enhanced"] = True

            result["ai_model"] = GEMINI_MODEL

            result["ai_note"] = (
                "Gemini حسّن صياغة التفسير باستخدام نتائج قاعدة EDIP فقط."
            )

        else:

            result["ai_enhanced"] = False

            result["ai_note"] = (
                "Gemini لم يُرجع نصاً؛ عُرض التحليل الأساسي."
            )

    except Exception as error:

        result["ai_enhanced"] = False

        result["ai_note"] = (
            f"تعذر تشغيل Gemini؛ عُرض التحليل الأساسي. "
            f"({type(error).__name__})"
        )

    return result


# =====================================================
# DATABASE CONNECTION
# =====================================================

def connect():

    if not DB_PATH.exists():

        raise FileNotFoundError(
            f"EDIP database not found: {DB_PATH}"
        )

    connection = sqlite3.connect(
        str(DB_PATH)
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA query_only=ON"
    )

    return connection


# =====================================================
# TEXT HELPERS
# =====================================================

def is_numeric_name(name):

    return bool(
        re.fullmatch(
            r"[-+]?\d[\d,]*(\.\d+)?",
            (name or "").strip()
        )
    )


def normalize_text(value):

    value = (value or "").lower()

    value = re.sub(
        r"[^a-z0-9 ]",
        " ",
        value
    )

    return " ".join(value.split())


# =====================================================
# INDICATOR SEARCH ENGINE
# =====================================================

def indicator_search(question, domain=None, limit=8):

    stopwords = {
        "the", "and", "for", "of", "in", "on", "over",
        "analyze", "analysis", "show", "find", "what",
        "is", "are", "egypt", "calculate", "change",
        "percentage", "latest", "value", "data", "time",
        "please", "me", "about", "trend", "historical"
    }

    aliases = {
        "gdp": ["gdp", "gross domestic product"],
        "unemployment": ["unemployment", "unemployment rate"],
        "inflation": ["inflation", "consumer price index", "cpi"],
        "population": ["population"],
        "exports": ["exports", "export"],
        "imports": ["imports", "import"],
        "air quality": ["air quality", "pm2.5", "particulate matter"],
        "water": ["water", "sanitation"],
        "poverty": ["poverty"],
        "health": ["health", "maternal mortality"]
    }

    q = (question or "").lower().strip()

    normalized_q = normalize_text(q)

    terms = [
        term
        for term in re.findall(
            r"[a-z][a-z0-9._-]*",
            q
        )
        if len(term) > 2 and term not in stopwords
    ]

    expanded = set(terms)

    for key, values in aliases.items():

        if key in q:

            expanded.update(values)

    with connect() as connection:

        rows = connection.execute("""
            SELECT
                i.indicator_id,
                i.indicator_name,
                i.domain,
                i.unit,
                i.frequency,
                i.indicator_code,
                COUNT(o.observation_id) AS n

            FROM indicators i

            LEFT JOIN v_observations_unique o
                ON o.indicator_id = i.indicator_id

            WHERE (
                ? IS NULL
                OR LOWER(i.domain) = LOWER(?)
            )

            GROUP BY i.indicator_id

        """, (domain, domain)).fetchall()

    meaningful_terms = [
        term for term in terms
        if term not in stopwords
    ]

    phrase_q = " ".join(meaningful_terms)

    scored = []

    for row in rows:

        name = (
            row["indicator_name"] or ""
        ).lower()

        code = (
            row["indicator_code"] or ""
        ).lower()

        normalized_name = normalize_text(name)

        if is_numeric_name(name):
            continue

        score = 0

        if phrase_q and phrase_q in normalized_name:

            score += 120

        # GDP-specific matching

        if "gdp" in q:

            wants_per_capita = (
                "per capita" in normalized_q
            )

            wants_ppp = (
                "ppp" in normalized_q
            )

            wants_growth = (
                "growth" in normalized_q
                or "growth rate" in normalized_q
            )

            wants_constant = (
                "constant prices" in normalized_q
            )

            is_per_capita = (
                "per capita" in normalized_name
            )

            is_ppp = (
                "ppp" in normalized_name
            )

            is_growth = (
                "growth" in normalized_name
            )

            is_constant = (
                "constant prices" in normalized_name
            )

            if wants_per_capita:

                score += (
                    75 if is_per_capita else -20
                )

            if wants_ppp:

                score += (
                    45 if is_ppp else -10
                )

            if wants_growth:

                score += (
                    65 if is_growth else -15
                )

            if wants_constant:

                score += (
                    65 if is_constant else -15
                )

            if "gross domestic product" in normalized_name:

                score += 15

            if "gdp" in code:

                score += 10

        # Match meaningful words

        for term in expanded:

            normalized_term = normalize_text(term)

            if (
                normalized_term
                and normalized_term in normalized_name
            ):

                score += 5

            elif term in code:

                score += 4

        if score > 0:

            scored.append(
                (score, dict(row))
            )

    scored.sort(
        key=lambda item: (
            -item[0],
            -item[1]["n"],
            item[1]["indicator_name"] or ""
        )
    )

    return [
        item[1]
        for item in scored[:limit]
    ]


# =====================================================
# GET INDICATOR TIME SERIES
# =====================================================

def get_series(indicator_id, start=None, end=None):

    clauses = [
        "o.indicator_id=?"
    ]

    params = [
        int(indicator_id)
    ]

    if start:

        clauses.append(
            "o.observation_date >= ?"
        )

        params.append(str(start))

    if end:

        clauses.append(
            "o.observation_date <= ?"
        )

        params.append(str(end))

    params.append(5000)

    with connect() as connection:

        rows = connection.execute(f"""

            SELECT
                o.observation_date,
                o.value,
                o.dimensions_json,
                s.source_file,
                s.source_sheet

            FROM v_observations_unique o

            JOIN sources s
                ON s.source_id = o.source_id

            WHERE {' AND '.join(clauses)}

            ORDER BY o.observation_date

            LIMIT ?

        """, params).fetchall()

        meta = connection.execute("""

            SELECT *
            FROM indicators
            WHERE indicator_id=?

        """, (int(indicator_id),)).fetchone()

    return (
        dict(meta) if meta else None,
        [dict(row) for row in rows]
    )


# =====================================================
# ANSWER ENGINE
# =====================================================

def answer_question(question, domain=None):

    matches = indicator_search(
        question,
        domain=domain,
        limit=6
    )

    if not matches:

        return {
            "status": "no_match",

            "answer": (
                "لم أجد مؤشرًا مطابقًا بوضوح "
                "في قاعدة بيانات EDIP الحالية. "
                "جرّب اسم المؤشر أو المجال بشكل أكثر تحديدًا."
            ),

            "matches": [],

            "source_note": (
                "لم يتم استخدام أي بيانات خارج قاعدة EDIP."
            )
        }

    best = matches[0]

    qtokens = [
        token.lower()
        for token in re.findall(
            r"[A-Za-z][A-Za-z0-9%._-]*|[\u0600-\u06FF]+",
            question
        )
    ]

    best_name = (
        best["indicator_name"] or ""
    ).lower()

    overlap = sum(
        1
        for token in qtokens
        if len(token) > 2 and token in best_name
    )

    if overlap == 0 and len(matches) > 1:

        return {
            "status": "ambiguous",

            "answer": (
                "وجدت أكثر من مؤشر محتمل. "
                "اختر المؤشر المقصود قبل إجراء التحليل."
            ),

            "matches": matches,

            "source_note": (
                "النتائج مستخرجة من قاعدة EDIP."
            )
        }

    meta, series = get_series(
        best["indicator_id"]
    )

    if not series:

        return {
            "status": "no_observations",

            "answer": (
                "المؤشر موجود، لكن لا توجد له "
                "ملاحظات قابلة للتحليل في قاعدة البيانات."
            ),

            "indicator": meta,

            "matches": matches
        }

    valid = [
        row
        for row in series
        if row["value"] is not None
    ]

    if not valid:

        return {
            "status": "no_values",

            "answer": (
                "لا توجد قيم رقمية متاحة لهذا المؤشر."
            ),

            "indicator": meta,

            "matches": matches
        }

    first = valid[0]

    last = valid[-1]

    values = [
        float(row["value"])
        for row in valid
    ]

    change = None

    if (
        len(valid) > 1
        and float(first["value"]) != 0
    ):

        change = (
            (float(last["value"]) - float(first["value"]))
            / abs(float(first["value"]))
        ) * 100

    latest_text = (
        f"آخر قيمة مسجلة هي {last['value']} "
        f"بتاريخ {last['observation_date']}."
    )

    if len(valid) > 1:

        trend = (
            f"أول قيمة متاحة: {first['value']} "
            f"({first['observation_date']})، "
            f"وآخر قيمة: {last['value']} "
            f"({last['observation_date']})."
        )

        change_text = (
            f"التغير بين أول وآخر قيمة: {change:.2f}%."
            if change is not None
            else ""
        )

    else:

        trend = (
            "توجد نقطة بيانات واحدة فقط؛ "
            "لا يمكن حساب اتجاه زمني."
        )

        change_text = ""

    sources = sorted({
        f"{row['source_file']} / {row['source_sheet']}"
        for row in valid
    })

    unit = meta.get("unit")

    if (
        not unit
        or str(unit).strip().lower() in BAD_UNIT_LABELS
    ):

        unit = "غير محددة في المصدر"

    answer = " ".join([

        latest_text,

        trend,

        change_text,

        f"عدد الملاحظات المستخدمة: {len(valid)}.",

        f"الوحدة: {unit}."

    ])

    return {

        "status": "ok",

        "answer": answer,

        "indicator": meta,

        "statistics": {

            "count": len(valid),

            "min": min(values),

            "max": max(values),

            "mean": sum(values) / len(values),

            "first_date": first["observation_date"],

            "last_date": last["observation_date"],

            "change_percent": change

        },

        "series": valid,

        "sources": sources,

        "matches": matches,

        "disclaimer": (
            "هذا تحليل وصفي للبيانات المتاحة، "
            "ولا يثبت علاقة سببية أو يتنبأ بالمستقبل."
        )
    }


# =====================================================
# MULTI-INDICATOR ANALYSIS (STEP 1: RETRIEVAL + SUMMARY)
# =====================================================

MULTI_INDICATOR_SEARCH_TERMS = {
    "gdp_growth": [
        "GDP growth",
        "Gross Domestic Product growth"
    ],
    "inflation": [
        "inflation",
        "Consumer Price Index"
    ],
    "unemployment": [
        "unemployment rate"
    ],
    "exports": [
        "exports"
    ],
    "imports": [
        "imports"
    ],
    "population": [
        "population"
    ],
    "poverty": [
        "poverty"
    ],
    "energy": [
        "energy consumption"
    ],
    "water": [
        "water"
    ],
    "maternal_mortality": [
        "maternal mortality"
    ]
}


def detect_multi_indicator_topics(question):
    """
    Detect supported indicator topics explicitly mentioned by the user.
    Returns search phrases, not database records.
    """

    q = normalize_text(question)
    detected = []

    topic_patterns = [
        ("gdp_growth", ["gdp growth", "gross domestic product growth"]),
        ("inflation", ["inflation", "consumer price index", "cpi"]),
        ("unemployment", ["unemployment", "joblessness"]),
        ("exports", ["exports", "export"]),
        ("imports", ["imports", "import"]),
        ("population", ["population"]),
        ("poverty", ["poverty"]),
        ("energy", ["energy consumption", "energy use"]),
        ("water", ["water", "sanitation"]),
        ("maternal_mortality", ["maternal mortality"])
    ]

    for topic, phrases in topic_patterns:
        if any(normalize_text(phrase) in q for phrase in phrases):
            detected.append(topic)

    return detected


def analyze_multiple_indicators(question, domain=None):
    """
    Retrieve multiple indicators from EDIP and calculate descriptive
    statistics for each one. Gemini interpretation is applied separately
    after retrieval, while preserving the database-calculated values.
    """

    topics = detect_multi_indicator_topics(question)

    if len(topics) < 2:
        return None

    results = []
    used_indicator_ids = set()

    for topic in topics:
        search_terms = MULTI_INDICATOR_SEARCH_TERMS.get(topic, [])

        topic_matches = []

        for search_term in search_terms:
            matches = indicator_search(
                search_term,
                domain=domain,
                limit=5
            )

            for match in matches:
                if match["indicator_id"] not in {
                    item["indicator_id"] for item in topic_matches
                }:
                    topic_matches.append(match)

        if not topic_matches:
            continue

        # The first result is the best-ranked match returned by EDIP.
        selected = topic_matches[0]
        indicator_id = selected["indicator_id"]

        if indicator_id in used_indicator_ids:
            continue

        meta, series = get_series(indicator_id)

        if not meta or not series:
            continue

        valid = [
            row for row in series
            if row.get("value") is not None
        ]

        if not valid:
            continue

        # Keep only values that can safely be converted to numbers.
        numeric_rows = []

        for row in valid:
            try:
                numeric_value = float(row["value"])
            except (TypeError, ValueError):
                continue

            numeric_rows.append((row, numeric_value))

        if not numeric_rows:
            continue

        numeric_rows.sort(
            key=lambda item: str(item[0].get("observation_date") or "")
        )

        first_row, first_value = numeric_rows[0]
        last_row, last_value = numeric_rows[-1]
        values = [item[1] for item in numeric_rows]

        # A percentage-point delta is more interpretable for rate indicators.
        # Values in this EDIP source are stored as fractions (e.g. 0.167 = 16.7%).
        # Keep the raw values unchanged and expose the display scale explicitly.
        indicator_name = str(meta.get("indicator_name") or "")
        normalized_indicator_name = normalize_text(indicator_name)
        rate_name_markers = (
            "growth rate", "inflation", "unemployment rate",
            "annual percent", "annual percentage", "consumer prices"
        )
        is_rate_indicator = any(
            marker in normalized_indicator_name
            for marker in rate_name_markers
        )

        percentage_points_change = None
        change_percent = None
        change_note = None

        if len(values) > 1:
            if is_rate_indicator:
                percentage_points_change = (last_value - first_value) * 100
            if first_value > 0:
                change_percent = (
                    (last_value - first_value) / first_value
                ) * 100
            else:
                change_note = (
                    "Relative percentage change is omitted because the "
                    "starting value is zero or negative; use percentage-point change."
                )

        unit = meta.get("unit")
        unit_note = None

        if (
            not unit
            or str(unit).strip().lower() in BAD_UNIT_LABELS
        ):
            if is_rate_indicator:
                unit = "Percent (inferred; source metadata is unspecified)"
                unit_note = (
                    "The indicator name and decimal-scale values suggest a rate; "
                    "the source metadata does not explicitly specify the unit."
                )
            else:
                unit = "Not specified in source"

        frequency = meta.get("frequency")
        frequency_note = None
        date_values = [str(row.get("observation_date") or "") for row, _ in numeric_rows]
        if (
            not frequency
            or str(frequency).strip().lower() in {"unknown", "not specified", "none"}
        ):
            if date_values and all(re.fullmatch(r"\d{4}", date_value) for date_value in date_values):
                frequency = "Annual (inferred from year-only dates)"
                frequency_note = (
                    "Inferred from observation dates containing years only; "
                    "the source metadata labels frequency as unknown."
                )
            else:
                frequency = "Unknown"

        sources = sorted({
            f"{row.get('source_file', 'Unknown source')} / "
            f"{row.get('source_sheet', 'Unknown sheet')}"
            for row, _ in numeric_rows
        })

        results.append({
            "topic": topic,
            "indicator_id": indicator_id,
            "indicator_name": meta.get("indicator_name"),
            "domain": meta.get("domain"),
            "unit": unit,
            "unit_note": unit_note,
            "frequency": frequency,
            "frequency_note": frequency_note,
            "observations_count": len(numeric_rows),
            "first_date": first_row.get("observation_date"),
            "last_date": last_row.get("observation_date"),
            "first_value": first_value,
            "last_value": last_value,
            "minimum": min(values),
            "maximum": max(values),
            "average": sum(values) / len(values),
            "change_percent": change_percent,
            "percentage_points_change": percentage_points_change,
            "change_note": change_note,
            "sources": sources,
            "series": [
            {
               "date": row.get("observation_date"),
                "value": value
            }
             for row, value in numeric_rows
                      ]
             })

        used_indicator_ids.add(indicator_id)

    if len(results) < 2:
        return None

    found_topics = [item["topic"] for item in results]
    missing_topics = [
        topic for topic in topics
        if topic not in found_topics
    ]

    return {
        "status": "ok",
        "analysis_type": "multi_indicator",
        "ai_enhanced": False,
        "ai_note": (
            "تم استخراج المؤشرات وحساب إحصاءاتها من قاعدة EDIP. "
            "تفسير Gemini متعدد المؤشرات سيكون في خطوة التطوير التالية."
        ),
        "indicators_count": len(results),
        "requested_topics_count": len(topics),
        "missing_topics": missing_topics,
        "indicators": results,
        "answer": (
            f"تم العثور على {len(results)} مؤشرات قابلة للتحليل "
            "من قاعدة EDIP. يعرض كل مؤشر إحصاءاته وفترته الزمنية "
            "ومصادره بصورة مستقلة. الوحدات والتواتر المستنتجان من شكل البيانات "
            "موسومان بوضوح كاستنتاجات وليسا بيانات وصفية مؤكدة من المصدر. "
            "لم يتم في هذه المرحلة حساب ارتباط إحصائي أو إثبات علاقة سببية بين المؤشرات."
        ),
        "disclaimer": (
            "مقارنة الاتجاهات وحدها لا تثبت وجود علاقة أو تأثير سببي. "
            "قد تختلف الفترات الزمنية والوحدات وتواتر البيانات بين المؤشرات."
        )
    }



# =====================================================
# GEMINI MULTI-INDICATOR INTERPRETATION (STEP 3)
# =====================================================

def enhance_multi_indicator_with_gemini(question, result):
    """
    Add a grounded Gemini interpretation to a multi-indicator result.
    EDIP-calculated values remain unchanged; Gemini only interprets them.
    """

    if not gemini_is_ready() or result.get("status") != "ok":
        result["ai_enhanced"] = False
        result["ai_note"] = (
            "Gemini غير متصل؛ تم عرض التحليل متعدد المؤشرات "
            "المحسوب مباشرة من قاعدة EDIP."
        )
        return result

    # Build human-readable display values without changing EDIP's raw data.
    # Rate values stored as fractions (for example 0.13) are displayed as 13.00%.
    def build_display_values(item):
        unit_text = str(item.get("unit") or "").lower()
        is_percent = "percent" in unit_text or "percentage" in unit_text
        raw_values = [
            item.get("first_value"),
            item.get("last_value"),
            item.get("minimum"),
            item.get("maximum"),
            item.get("average")
        ]
        numeric_values = []
        for value in raw_values:
            try:
                if value is not None:
                    numeric_values.append(float(value))
            except (TypeError, ValueError):
                pass

        # Infer fractional storage only when the unit is percentage-like and
        # all available summary values are within the fraction range.
        scale = 100 if (is_percent and numeric_values and
                        all(abs(value) <= 1 for value in numeric_values)) else 1

        def fmt(value):
            if value is None:
                return None
            try:
                number = float(value) * scale
                return f"{number:.2f}%" if is_percent else f"{number:,.2f}"
            except (TypeError, ValueError):
                return None

        display = {
            "first_value": fmt(item.get("first_value")),
            "last_value": fmt(item.get("last_value")),
            "minimum": fmt(item.get("minimum")),
            "maximum": fmt(item.get("maximum")),
            "average": fmt(item.get("average")),
            "value_scale_applied_for_display_only": scale,
            "unit": item.get("unit")
        }
        if item.get("percentage_points_change") is not None:
            display["percentage_points_change"] = (
                f"{float(item['percentage_points_change']):+.2f} percentage points"
            )
        if item.get("change_percent") is not None:
            display["relative_change_percent"] = (
                f"{float(item['change_percent']):+.2f}%"
            )
        return display

    # Send only the evidence required for interpretation. Raw values remain
    # available for traceability; display_values are the values Gemini must cite.
    evidence = {
        "question": question,
        "analysis_type": result.get("analysis_type"),
        "indicators_count": result.get("indicators_count"),
        "requested_topics_count": result.get("requested_topics_count"),
        "missing_topics": result.get("missing_topics", []),
        "indicators": [
            {
                "topic": item.get("topic"),
                "indicator_id": item.get("indicator_id"),
                "indicator_name": item.get("indicator_name"),
                "domain": item.get("domain"),
                "unit": item.get("unit"),
                "unit_note": item.get("unit_note"),
                "frequency": item.get("frequency"),
                "frequency_note": item.get("frequency_note"),
                "observations_count": item.get("observations_count"),
                "first_date": item.get("first_date"),
                "last_date": item.get("last_date"),
                "first_value": item.get("first_value"),
                "last_value": item.get("last_value"),
                "minimum": item.get("minimum"),
                "maximum": item.get("maximum"),
                "average": item.get("average"),
                "change_percent": item.get("change_percent"),
                "percentage_points_change": item.get("percentage_points_change"),
                "change_note": item.get("change_note"),
                "display_values": build_display_values(item),
                "sources": item.get("sources", [])
            }
            for item in result.get("indicators", [])
        ],
        "existing_edip_summary": result.get("answer", ""),
        "disclaimer": result.get("disclaimer", "")
    }

    prompt = f"""
أنت محلل بيانات تنموية ضمن منصة EDIP الخاصة بمصر.
مهمتك تقديم تفسير تحليلي متعدد المؤشرات للسؤال، اعتماداً حصراً على
الأدلة والإحصاءات المرفقة التي استخرجها نظام EDIP من قاعدة بياناته.

قواعد إلزامية:
1. استخدم البيانات المرفقة فقط. لا تستخدم معلومات خارجية أو معرفة عامة
   لإضافة حقائق عن مصر.
2. لا تخترع أو تعدّل أي قيمة أو سنة أو وحدة أو فترة أو مصدر.
3. عند ذكر قيمة رقمية للمؤشر، استخدم حصراً الحقول الموجودة داخل
   display_values؛ فهي قيم منسقة للعرض. لا تنقل الكسور الخام مثل 0.13
   إذا كان display_values يعرضها 13.00%. لا تضرب القيم مرة أخرى.
   إذا كانت الوحدة موسومة بأنها مستنتجة، فاذكر أنها مستنتجة وليست مؤكدة من المصدر.
4. لا تخلط بين التغير النسبي والتغير بالنقاط المئوية. استخدم
   display_values.percentage_points_change عند توفره، ولا تعِد حساب الإحصاءات.
5. انتبه إلى أن فترات المؤشرات وتواترها قد تختلف؛ لا تقارنها كما لو
   كانت متطابقة. اذكر هذا القيد عندما يكون مهماً.
6. لا تدّعِ وجود ارتباط إحصائي أو علاقة سببية؛ لم يحسب EDIP في هذه
   المرحلة معامل ارتباط أو اختباراً إحصائياً بين المؤشرات.
7. لا تقل إن مؤشراً تسبب في تغير مؤشر آخر، ولا تقدم تنبؤات مستقبلية.
8. إذا كان هناك مؤشر مفقود أو بيانات غير كافية، اذكر ذلك صراحة.
9. ميّز بوضوح بين الملاحظة المباشرة من الأرقام وبين التفسير الحذر.
10. اكتب بالعربية المهنية الواضحة، ولا تكرر كل الأرقام في قائمة طويلة.

بيانات EDIP المعتمدة:
{evidence}

اكتب من 3 إلى 5 فقرات قصيرة تتضمن:
- ملخصاً تنفيذياً لما يظهر في المؤشرات المتاحة.
- ملاحظات منفصلة عن اتجاه كل مؤشر عند الحاجة.
- قراءة مقارنة حذرة، دون ادعاء ارتباط أو سببية.
- حدود البيانات وما لا يمكن استنتاجه منها.
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        generated = (
            getattr(response, "text", None) or ""
        ).strip()

        if generated:
            result["database_answer"] = result.get("answer", "")
            result["answer"] = generated
            result["ai_enhanced"] = True
            result["ai_model"] = GEMINI_MODEL
            result["ai_note"] = (
                "Gemini قدم تفسيراً متعدد المؤشرات اعتماداً على "
                "إحصاءات ومصادر EDIP المرفقة فقط. لم يتم حساب ارتباط "
                "إحصائي أو إثبات علاقة سببية."
            )
        else:
            result["ai_enhanced"] = False
            result["ai_note"] = (
                "Gemini لم يُرجع نصاً؛ عُرض ملخص EDIP الأساسي."
            )

    except Exception as error:
        result["ai_enhanced"] = False
        result["ai_note"] = (
            "تعذر تشغيل تفسير Gemini متعدد المؤشرات؛ عُرض ملخص EDIP الأساسي. "
            f"({type(error).__name__})"
        )

    return result



# =====================================================
# HEALTH API
# =====================================================

@analyst_bp.get("/health")
def analyst_health():

    try:

        with connect() as connection:

            integrity = connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            counts = {

                "indicators": connection.execute(
                    "SELECT COUNT(*) FROM indicators"
                ).fetchone()[0],

                "unique_observations": connection.execute(
                    "SELECT COUNT(*) FROM v_observations_unique"
                ).fetchone()[0],

                "sources": connection.execute(
                    "SELECT COUNT(*) FROM sources"
                ).fetchone()[0]

            }

            domains = [
                dict(row)
                for row in connection.execute("""

                    SELECT
                        domain,
                        COUNT(*) indicator_count

                    FROM indicators

                    GROUP BY domain

                    ORDER BY domain

                """)
            ]

        return jsonify({

            "status": "ok",

            "integrity": integrity,

            "database": str(DB_PATH),

            "gemini": {
                "configured": gemini_is_ready(),
                "model": GEMINI_MODEL if gemini_is_ready() else None
            },

            "counts": counts,

            "domains": domains

        })

    except Exception as error:

        return jsonify({

            "status": "error",

            "error": str(error)

        }), 500


# =====================================================
# INDICATORS API
# =====================================================

@analyst_bp.get("/indicators")
def analyst_indicators():

    q = request.args.get(
        "q",
        ""
    )

    domain = request.args.get(
        "domain"
    )

    return jsonify({

        "results": indicator_search(
            q,
            domain,
            limit=20
        )

    })


# =====================================================
# ASK EDIP API
# =====================================================

@analyst_bp.post("/ask")
def analyst_ask():

    body = request.get_json(
        silent=True
    ) or {}

    question = (
        body.get("question") or ""
    ).strip()

    domain = (
        body.get("domain") or ""
    ).strip() or None

    if not question:

        return jsonify({

            "status": "error",

            "answer": "اكتب سؤالًا أولًا."

        }), 400

    try:

        # First, check whether the question explicitly requests
        # analysis of two or more supported indicators.
        multi_result = analyze_multiple_indicators(
            question,
            domain
        )

        if multi_result is not None:
            multi_result = enhance_multi_indicator_with_gemini(
                question,
                multi_result
            )
            return jsonify(multi_result)

        # Preserve the existing single-indicator workflow.
        result = answer_question(
            question,
            domain
        )

        result = enhance_answer_with_gemini(
            question,
            result
        )

        return jsonify(result)

    except Exception as error:

        return jsonify({

            "status": "error",

            "answer": (
                "حدث خطأ أثناء قراءة قاعدة البيانات."
            ),

            "detail": str(error)

        }), 500