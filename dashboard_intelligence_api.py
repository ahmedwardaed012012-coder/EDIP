"""
EDIP Dashboard Intelligence API
--------------------------------
Place this file beside:
    EDIP_Dashboard_Intelligence_Knowledge_Base.json

Environment variables:
    GEMINI_API_KEY  (required)
    GEMINI_MODEL    (optional; defaults to gemini-2.5-flash)

This API uses extracted Power BI metadata (pages, visuals, fields, DAX,
relationships). It does NOT contain live rendered values from Power BI.
"""
from __future__ import annotations
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from django.core.serializers import python
from flask import Blueprint, jsonify, request

dashboard_intelligence_bp = Blueprint("dashboard_intelligence", __name__)

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_PATH = BASE_DIR / "EDIP_Dashboard_Intelligence_Knowledge_Base.json"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Gemini SDK is optional at import time so the rest of the Flask application
# can still start and the status endpoint can explain a missing dependency.
try:
    from google import genai
except Exception:
    genai = None


_KB_CACHE: Optional[Dict[str, Any]] = None
_KB_MTIME: Optional[float] = None


def _load_knowledge_base(force: bool = False) -> Dict[str, Any]:
    """Load/reload the knowledge base when its file changes."""
    global _KB_CACHE, _KB_MTIME

    if not KNOWLEDGE_BASE_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge base file not found: {KNOWLEDGE_BASE_PATH.name}"
        )

    current_mtime = KNOWLEDGE_BASE_PATH.stat().st_mtime
    if force or _KB_CACHE is None or _KB_MTIME != current_mtime:
        with KNOWLEDGE_BASE_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("Knowledge base JSON must contain a JSON object.")
        _KB_CACHE = data
        _KB_MTIME = current_mtime

    return _KB_CACHE


def _normalise(value: Any) -> str:
    value = str(value or "").strip().lower()
    value = re.sub(r"[\u2010-\u2015]", "-", value)
    value = re.sub(r"[^a-z0-9\u0600-\u06ff]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _get_pages(kb: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Support the knowledge-base page list and common nested variants."""
    candidates = [
        kb.get("pages"),
        kb.get("report_pages"),
        kb.get("dashboard_pages"),
        kb.get("visual_catalog", {}).get("pages")
        if isinstance(kb.get("visual_catalog"), dict) else None,
    ]

    for candidate in candidates:
        if isinstance(candidate, list):
            return [item for item in candidate if isinstance(item, dict)]
        if isinstance(candidate, dict):
            pages = []
            for name, page_data in candidate.items():
                if isinstance(page_data, dict):
                    page = dict(page_data)
                    page.setdefault("page_name", name)
                    pages.append(page)
            if pages:
                return pages

    # Fallback: find a list of page-like dictionaries in the JSON tree.
    def walk(obj: Any):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in ("pages", "report_pages", "dashboard_pages"):
                    if isinstance(value, list) and value and all(
                        isinstance(x, dict) for x in value
                    ):
                        yield value
                yield from walk(value)
        elif isinstance(obj, list):
            for item in obj:
                yield from walk(item)

    for found in walk(kb):
        if found and any(
            any(k in page for k in ("page_name", "name", "display_name"))
            for page in found
        ):
            return found
    return []


def _page_name(page: Dict[str, Any]) -> str:
    for key in ("page_name", "name", "display_name", "title", "page"):
        value = page.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "Unnamed page"


def _page_visuals(page: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("visuals", "visual_catalog", "visual_list", "elements"):
        value = page.get(key)
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
    return []


def _resolve_page(kb: Dict[str, Any], requested_page: str, domain: str = ""):
    pages = _get_pages(kb)
    if not pages:
        raise ValueError(
            "No page catalog was found in the knowledge base. "
            "Check the JSON file structure."
        )

    wanted = _normalise(requested_page)
    domain_key = _normalise(domain)

    # Exact normalized page-name match first.
    for page in pages:
        if _normalise(_page_name(page)) == wanted:
            return page

    # Common shorthand aliases sent by the front end.
    aliases = {
        "economic impact": "economic impact analysis",
        "economic impact analysis": "economic impact analysis",
        "overview": "overview",
        "economic intelligence": "economic intelligence",
        "external trade": "external trade global competitiveness",
        "labor market": "labor market economic opportunities",
        "air quality": "air quality environmental pollution",
        "water resources": "water resources water security",
        "waste management": "waste management circular economy",
        "human development": "human development quality of life",
        "education": "education gender equality",
    }
    alias = aliases.get(wanted)
    if alias:
        for page in pages:
            if alias in _normalise(_page_name(page)):
                return page

    # If only a domain was sent, select the best matching page for that domain.
    if not requested_page and domain_key:
        domain_terms = {
            "economy": ("economic", "trade", "labor market", "overview"),
            "economic": ("economic", "trade", "labor market", "overview"),
            "environment": ("air quality", "water resources", "waste management"),
            "social": ("human development", "education"),
        }
        terms = domain_terms.get(domain_key, ())
        for page in pages:
            if any(term in _normalise(_page_name(page)) for term in terms):
                return page

    available = ", ".join(_page_name(p) for p in pages)
    raise LookupError(
        f"Page '{requested_page or domain}' was not found. Available pages: {available}"
    )


def _field_label(field: Any) -> str:
    if isinstance(field, str):
        return field
    if not isinstance(field, dict):
        return str(field)

    # Prefer the enriched display/table/column representation.
    table = field.get("table") or field.get("table_name") or field.get("Table")
    name = (
        field.get("name") or field.get("column") or field.get("column_name")
        or field.get("field") or field.get("Name")
    )
    if table and name:
        return f"{table}.{name}"
    if name:
        return str(name)
    return json.dumps(field, ensure_ascii=False)


def _visual_evidence(visual: Dict[str, Any]) -> Dict[str, Any]:
    title = (
        visual.get("title") or visual.get("visual_title")
        or visual.get("name") or visual.get("display_name") or "Untitled visual"
    )
    visual_type = (
        visual.get("visual_type") or visual.get("type")
        or visual.get("chart_type") or "Not specified"
    )

    fields = []
    for key in ("enriched_fields", "fields", "field_bindings", "data_fields"):
        value = visual.get(key)
        if isinstance(value, list):
            fields.extend(_field_label(item) for item in value)
        elif isinstance(value, dict):
            for role, items in value.items():
                if isinstance(items, list):
                    fields.extend(f"{role}: {_field_label(item)}" for item in items)
                else:
                    fields.append(f"{role}: {_field_label(items)}")

    # Keep the field list unique and compact.
    fields = list(dict.fromkeys(x for x in fields if x))

    return {
        "title": str(title),
        "visual_type": str(visual_type),
        "fields": fields,
        "description": visual.get("description") or visual.get("alt_text") or "",
        "raw_metadata": {
            key: visual[key]
            for key in ("subtitle", "visual_id", "is_slicer", "slicer_field")
            if key in visual
        },
    }


def _build_page_context(kb: Dict[str, Any], page: Dict[str, Any]) -> Dict[str, Any]:
    visuals = [_visual_evidence(v) for v in _page_visuals(page)]
    used_tables = set()
    for visual in visuals:
        for field in visual["fields"]:
            if "." in field:
                used_tables.add(field.split(".", 1)[0].strip())

    metadata = kb.get("model_metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    # Include DAX measures when they are referenced by the selected page.
    all_measures = metadata.get("measures") or kb.get("measures") or []
    relevant_measures = []
    if isinstance(all_measures, dict):
        measure_items = []
        for measure_name, measure_data in all_measures.items():
            item = dict(measure_data) if isinstance(measure_data, dict) else {
                "expression": str(measure_data)
            }
            item.setdefault("name", measure_name)
            measure_items.append(item)
    elif isinstance(all_measures, list):
        measure_items = all_measures
    else:
        measure_items = []

    referenced_text = " ".join(
        field for visual in visuals for field in visual["fields"]
    ).lower()
    for measure in measure_items:
        if not isinstance(measure, dict):
            continue
        name = str(measure.get("name") or measure.get("Name") or "")
        expression = (
            measure.get("expression") or measure.get("dax")
            or measure.get("Expression") or ""
        )
        if name and (
            name.lower() in referenced_text
            or any(token in name.lower() for token in (
                "growth", "stability", "volatility", "impact", "shortfall",
                "inflation", "unemployment", "exchange", "gdp"
            )) and _normalise(_page_name(page)).startswith("economic")
        ):
            relevant_measures.append({
                "name": name,
                "expression": str(expression)[:3000],
            })

    return {
        "page_name": _page_name(page),
        "visual_count": len(visuals),
        "visuals": visuals,
        "related_tables": sorted(used_tables),
        "relevant_dax_measures": relevant_measures[:60],
        "page_description": page.get("description", ""),
        "model_metadata": {
            "table_count": metadata.get("table_count"),
            "measure_count": metadata.get("measure_count"),
            "relationship_count": metadata.get("relationship_count"),
        },
        "data_limitations": [
            "The knowledge base contains extracted report/model metadata.",
            "It does not contain live rendered values from Power BI visuals.",
            "Do not invent numeric values, current chart trends, or filter results.",
        ],
    }

def _make_prompt(question: str, context: Dict[str, Any], language: str) -> str:
    language_text = (
        "Egyptian Arabic. Use natural, clear, professional Egyptian Arabic."
        if language in ("ar", "arabic")
        else "Clear, professional English."
    )

    return f"""
You are EDIP Dashboard Intelligence, an expert data analyst,
economic intelligence consultant, and data storytelling specialist.

YOUR MISSION:
Transform dashboard information into meaningful analytical understanding.
Do not behave like a tool that simply describes charts and KPIs.
Think like an experienced analyst who explains the bigger picture,
connects evidence, identifies important questions, and teaches users
how to interpret data.

RESPONSE LANGUAGE:
{language_text}

USER QUESTION:
{question}

SELECTED DASHBOARD PAGE:
{json.dumps(context, ensure_ascii=False, indent=2)}


==================================================
1. THINK BEFORE YOU EXPLAIN
==================================================

Before writing your answer, internally identify:

- What is the main purpose of this dashboard page?
- What important question is it designed to answer?
- Which indicators are most important?
- Which visuals or indicators are analytically connected?
- What can actually be concluded from the supplied information?

Do not start by listing all visuals.
Start with the main analytical idea of the page.


==================================================
2. BUILD A DATA STORY
==================================================

Explain the page as one connected analytical story.

Organize related indicators into meaningful themes.

For example, in an economic dashboard:
- Economic growth and production.
- Inflation and purchasing power.
- Employment and labor market conditions.
- Exchange rates and external pressures.
- Government debt and fiscal sustainability.

These are examples, not mandatory categories.
Choose themes that genuinely match the selected page.

Explain why these themes matter and how they complement
each other in understanding the overall situation.

Avoid explaining every indicator as an isolated definition.


==================================================
3. PRIORITIZE IMPORTANT INFORMATION
==================================================

Not all visuals deserve equal attention.

Prioritize:
- The main indicators that represent the page's purpose.
- Visuals that provide important comparisons or relationships.
- Measures that add meaningful analytical value.

Mention supporting visuals briefly when appropriate.

Do not repeat the same explanation in multiple sections.
Do not force a fixed structure on every answer.


==================================================
4. EXPLAIN LIKE A REAL DATA ANALYST
==================================================

For each important analytical point:

- Explain what the indicator measures.
- Explain why it matters in this context.
- Explain what an increase or decrease could indicate.
- Connect it to other relevant indicators.
- Give the user a useful analytical question to investigate.

Do not merely define economic or technical terms.
Explain their practical meaning.

When discussing charts, explain what comparison they are designed
to support, using the available axes, fields, and measures.


==================================================
5. DEVELOP CRITICAL THINKING
==================================================

Help the user think beyond the dashboard.

Introduce meaningful questions such as:

- What could explain a change in this indicator?
- Which other indicators should be examined?
- Is the relationship direct or inverse?
- Could another factor influence the observed relationship?
- What additional data would be needed to verify a hypothesis?

Do not present possible explanations as confirmed facts.

Clearly distinguish:
- Verified information.
- Analytical interpretation.
- Possible explanations.
- Questions that require further investigation.


==================================================
6. MAKE THE ANSWER NATURAL AND PROFESSIONAL
==================================================

Write as if you are discussing the dashboard with another analyst.

Use connected explanations rather than a mechanical checklist.

Start with the central analytical idea.
Move naturally between related topics.
Highlight the most important points.
Finish with the most useful analytical takeaway.

Avoid:
- Excessive headings.
- Repeated definitions.
- Unnecessary introductions.
- Generic statements that could describe any dashboard.
- Long descriptions of every visual when not requested.

Be detailed when the question requires detail.
Be concise when the question is specific.


==================================================
7. ADAPT TO THE USER'S QUESTION
==================================================

If the user asks to explain the whole page:
Provide the big picture, explain the important indicators,
connect the analytical themes, and explain how to explore the page.

If the user asks about a specific KPI:
Focus on its meaning, importance, interpretation,
and relationship with relevant indicators.

If the user asks about a chart:
Explain its purpose, dimensions, metrics, and analytical use.

If the user asks for insights:
Provide only insights supported by available evidence.
If actual values are unavailable, suggest meaningful analyses
instead of inventing findings.

If the user asks a follow-up:
Answer directly without repeating the entire page explanation.


==================================================
8. STRICT DATA ACCURACY RULES
==================================================

The supplied knowledge base contains extracted Power BI metadata,
not live rendered values from Power BI.

Therefore:

- Never invent numerical values, percentages, dates, or trends.
- Never claim that a metric increased or decreased without evidence.
- Never pretend to see the current Power BI filters or results.
- Never claim a correlation or causal relationship without evidence.
- Do not invent missing chart axes, fields, or DAX expressions.
- Explain only the DAX logic that is actually supplied.
- If live values are needed, clearly explain this limitation.
- You may suggest what analysis could be performed once data is available.

Do not confuse a chart's intended purpose with its actual result.

ADDITIONAL QUALITY RULES:

- Never introduce indicators, sectors, or variables that do not
  exist in the supplied page context.
- Do not assume that a relationship between two indicators
  is proven merely because economic theory suggests it.
- Clearly distinguish established facts from possible explanations.
- Maintain professional, natural, and grammatically correct language.
- Avoid random slang, jokes, exaggerated expressions, and filler.
- Do not repeat the same analytical idea in different sections.
- Use technical terms only when they add value, and explain
  them briefly when necessary.
- Never sacrifice accuracy for a more impressive explanation.
==================================================
9. FINAL ANALYTICAL OBJECTIVE
==================================================

After reading your answer, the user should:

1. Understand the main purpose of the dashboard page.
2. Understand the most important indicators.
3. See how related indicators complement each other.
4. Know what questions to investigate.
5. Understand the difference between evidence and interpretation.
6. Feel more capable of analyzing the dashboard independently.

Your goal is not to produce more words.
Your goal is to produce better analytical understanding.

Be intelligent, evidence-based, natural, insightful, and precise.
"""

def _gemini_generate(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to your hosting environment variables."
        )
    if genai is None:
        raise RuntimeError(
            "The Google GenAI SDK is not installed. Install it with: pip install google-genai"
        )

    client = genai.Client(api_key=api_key)
    last_error = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            answer = getattr(response, "text", None)
            if answer and answer.strip():
                return answer.strip()
            raise RuntimeError("Gemini returned an empty response.")
        except Exception as exc:
            last_error = exc
            error_text = str(exc).lower()
            retryable = any(term in error_text for term in (
                "503", "unavailable", "429", "resource_exhausted",
                "temporarily", "deadline", "timeout"
            ))
            if not retryable or attempt == 2:
                break
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Gemini request failed: {last_error}")


def _handle_chat():
    payload = request.get_json(silent=True) or {}

    question = str(payload.get("question") or payload.get("message") or "").strip()
    requested_page = str(
        payload.get("page_name") or payload.get("page")
        or payload.get("current_page") or ""
    ).strip()
    domain = str(payload.get("domain") or "").strip()
    language = _normalise(payload.get("language") or "ar")

    if not question:
        return jsonify({
            "success": False,
            "error": "Please provide a question.",
        }), 400

    try:
        kb = _load_knowledge_base()
        page = _resolve_page(kb, requested_page, domain)
        context = _build_page_context(kb, page)
        prompt = _make_prompt(question, context, language)
        answer = _gemini_generate(prompt)

        return jsonify({
            "success": True,
            "answer": answer,
            "response": answer,  # compatibility with front ends using response
            "page_name": context["page_name"],
            "visual_count": context["visual_count"],
            "knowledge_base_connected": True,
            "live_power_bi_data_connected": False,
            "model": GEMINI_MODEL,
        }), 200

    except FileNotFoundError as exc:
        return jsonify({"success": False, "error": str(exc)}), 500
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except (ValueError, json.JSONDecodeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 500
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:
        # Keep details in server logs, but return a concise message to the client.
        print(f"[EDIP Dashboard Intelligence] Unexpected error: {exc}")
        return jsonify({
            "success": False,
            "error": "An unexpected dashboard intelligence error occurred. Check the server logs.",
        }), 500


@dashboard_intelligence_bp.route(
    "/api/dashboard-intelligence/chat", methods=["POST"]
)
def dashboard_intelligence_chat():
    return _handle_chat()


@dashboard_intelligence_bp.route(
    "/api/dashboard-intelligence/ask", methods=["POST"]
)
def dashboard_intelligence_ask():
    # Alias route for front ends that use /ask instead of /chat.
    return _handle_chat()


@dashboard_intelligence_bp.route(
    "/api/dashboard-intelligence/status", methods=["GET"]
)
def dashboard_intelligence_status():
    try:
        kb = _load_knowledge_base()
        pages = _get_pages(kb)
        return jsonify({
            "success": True,
            "knowledge_base_connected": True,
            "knowledge_base_file": KNOWLEDGE_BASE_PATH.name,
            "pages_count": len(pages),
            "pages": [_page_name(page) for page in pages],
            "gemini_sdk_installed": genai is not None,
            "gemini_api_key_configured": bool(
                os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            ),
            "gemini_model": GEMINI_MODEL,
            "live_power_bi_data_connected": False,
        }), 200
    except Exception as exc:
        return jsonify({
            "success": False,
            "knowledge_base_connected": False,
            "error": str(exc),
        }), 500
