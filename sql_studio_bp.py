from flask import Blueprint, jsonify, request
import sqlite3
import re
from pathlib import Path
from prediction_engine import DEFAULT_DB_PATH

sql_studio_bp = Blueprint('sql_studio', __name__)
DB_PATH = Path(DEFAULT_DB_PATH).resolve()
PAGE_SIZE = 100
VALID_DOMAINS = {'Economy', 'Environment', 'Social'}


def get_db():
    if not DB_PATH.exists():
        raise FileNotFoundError(f'Database not found: {DB_PATH}')
    conn = sqlite3.connect(f'file:{DB_PATH.as_posix()}?mode=ro', uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA query_only = ON')
    return conn


def get_allowed_objects(conn):
    rows = conn.execute("""
        SELECT type, name FROM sqlite_master
        WHERE type IN ('table', 'view')
          AND name NOT LIKE 'sqlite_%'
        ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, name
    """).fetchall()
    return {row['name']: row['type'] for row in rows}



@sql_studio_bp.get('/api/objects')
def objects():
    try:
        with get_db() as conn:
            allowed = get_allowed_objects(conn)
            result = []
            for name, kind in allowed.items():
                quoted = '"' + name.replace('"', '""') + '"'
                count = conn.execute(f'SELECT COUNT(*) FROM {quoted}').fetchone()[0]
                cols = conn.execute(f'PRAGMA table_info({quoted})').fetchall()
                result.append({'name': name, 'type': kind, 'rows': count, 'columns': len(cols)})
        return jsonify({'success': True, 'objects': result})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


@sql_studio_bp.get('/api/object/<path:object_name>')
def object_details(object_name):
    try:
        page = max(1, int(request.args.get('page', 1)))
        limit = min(PAGE_SIZE, max(1, int(request.args.get('limit', PAGE_SIZE))))
        offset = (page - 1) * limit
        with get_db() as conn:
            allowed = get_allowed_objects(conn)
            if object_name not in allowed:
                return jsonify({'success': False, 'error': 'Unknown database object.'}), 404
            quoted = '"' + object_name.replace('"', '""') + '"'
            columns = conn.execute(f'PRAGMA table_info({quoted})').fetchall()
            total = conn.execute(f'SELECT COUNT(*) FROM {quoted}').fetchone()[0]
            rows = conn.execute(f'SELECT * FROM {quoted} LIMIT ? OFFSET ?', (limit, offset)).fetchall()
            return jsonify({
                'success': True, 'name': object_name, 'type': allowed[object_name],
                'total_rows': total, 'page': page, 'page_size': limit,
                'columns': [{'name': c['name'], 'type': c['type'] or 'UNSPECIFIED', 'primary_key': bool(c['pk'])} for c in columns],
                'rows': [dict(row) for row in rows]
            })
    except ValueError:
        return jsonify({'success': False, 'error': 'Page and limit must be numbers.'}), 400
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


@sql_studio_bp.get('/api/domains')
def domains():
    try:
        with get_db() as conn:
            rows = conn.execute("""
                SELECT domain, COUNT(*) AS indicator_count
                FROM indicators
                WHERE domain IS NOT NULL AND TRIM(domain) <> ''
                GROUP BY domain ORDER BY domain
            """).fetchall()
        return jsonify({'success': True, 'domains': [dict(r) for r in rows]})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


@sql_studio_bp.get('/api/indicators')
def indicators():
    domain = request.args.get('domain', '').strip()
    search = request.args.get('search', '').strip()
    if domain and domain not in VALID_DOMAINS:
        return jsonify({'success': False, 'error': 'Unknown domain.'}), 400
    try:
        sql = """
            SELECT i.indicator_id, i.indicator_name, i.domain, i.unit, i.frequency,
                   COUNT(o.observation_id) AS observation_count
            FROM indicators i
            LEFT JOIN observations o ON o.indicator_id = i.indicator_id
            WHERE 1=1
        """
        params = []
        if domain:
            sql += ' AND i.domain = ?'
            params.append(domain)
        if search:
            sql += ' AND (i.indicator_name LIKE ? OR i.indicator_code LIKE ?)'
            params.extend([f'%{search}%', f'%{search}%'])
        sql += ' GROUP BY i.indicator_id ORDER BY i.indicator_name COLLATE NOCASE'
        with get_db() as conn:
            rows = conn.execute(sql, params).fetchall()
        return jsonify({'success': True, 'count': len(rows), 'indicators': [dict(r) for r in rows]})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


@sql_studio_bp.get('/api/indicator/<int:indicator_id>')
def indicator_details(indicator_id):
    try:
        with get_db() as conn:
            indicator = conn.execute("""
                SELECT indicator_id, indicator_code, indicator_name, domain, unit, frequency, description
                FROM indicators WHERE indicator_id = ?
            """, (indicator_id,)).fetchone()
            if not indicator:
                return jsonify({'success': False, 'error': 'Indicator not found.'}), 404
            rows = conn.execute("""
                SELECT o.observation_id, o.observation_date, o.value, o.original_value,
                       s.source_file, s.source_sheet
                FROM observations o
                LEFT JOIN sources s ON s.source_id = o.source_id
                WHERE o.indicator_id = ?
                ORDER BY o.observation_date, o.observation_id
            """, (indicator_id,)).fetchall()
        return jsonify({'success': True, 'indicator': dict(indicator), 'observations': [dict(r) for r in rows]})
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


# SQL Studio: safe, read-only query workspace
MAX_QUERY_ROWS = 1000
MAX_QUERY_LENGTH = 20000
QUERY_TIMEOUT_SECONDS = 3

def _query_library():
    return [{'id': 'Q01', 'category': 'Basic SELECT', 'title': 'List all indicators', 'title_ar': 'عرض كل المؤشرات', 'description': 'Show the original indicator names, domain, unit and frequency.', 'description_ar': 'اعرض أسماء المؤشرات الأصلية والمجال والوحدة والتكرار.', 'sql': "SELECT indicator_name AS indicator, domain, unit, frequency FROM indicators WHERE TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY domain, indicator_name;"}, {'id': 'Q02', 'category': 'Basic SELECT', 'title': 'List economy indicators', 'title_ar': 'عرض مؤشرات الاقتصاد', 'description': 'Filter indicators belonging to the Economy domain.', 'description_ar': 'تصفية المؤشرات التابعة لمجال الاقتصاد.', 'sql': "SELECT indicator_name AS indicator, unit, frequency FROM indicators WHERE domain = 'Economy' AND TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY indicator_name;"}, {'id': 'Q03', 'category': 'Basic SELECT', 'title': 'List environment indicators', 'title_ar': 'عرض مؤشرات البيئة', 'description': 'Filter indicators belonging to the Environment domain.', 'description_ar': 'تصفية المؤشرات التابعة لمجال البيئة.', 'sql': "SELECT indicator_name AS indicator, unit, frequency FROM indicators WHERE domain = 'Environment' AND TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY indicator_name;"}, {'id': 'Q04', 'category': 'Basic SELECT', 'title': 'List social indicators', 'title_ar': 'عرض المؤشرات الاجتماعية', 'description': 'Filter indicators belonging to the Social domain.', 'description_ar': 'تصفية المؤشرات التابعة للمجال الاجتماعي.', 'sql': "SELECT indicator_name AS indicator, unit, frequency FROM indicators WHERE domain = 'Social' AND TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY indicator_name;"}, {'id': 'Q05', 'category': 'Basic SELECT', 'title': 'Show observation history', 'title_ar': 'عرض السجل الزمني للقيم', 'description': 'Join indicator names to their recorded dates and values.', 'description_ar': 'اربط أسماء المؤشرات بالتواريخ والقيم المسجلة.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, o.observation_date AS date, o.value, i.unit FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' ORDER BY i.indicator_name, o.observation_date LIMIT 500;"}, {'id': 'Q06', 'category': 'Filtering', 'title': 'Find indicators by name', 'title_ar': 'البحث عن مؤشر بالاسم', 'description': 'Search real indicator names using LIKE.', 'description_ar': 'ابحث داخل أسماء المؤشرات الفعلية باستخدام LIKE.', 'sql': "SELECT indicator_name AS indicator, domain, unit FROM indicators WHERE indicator_name LIKE '%energy%' AND TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY indicator_name;"}, {'id': 'Q07', 'category': 'Filtering', 'title': 'Values above a threshold', 'title_ar': 'القيم الأكبر من حد معين', 'description': 'Filter observations with numeric values above a threshold.', 'description_ar': 'تصفية القيم التي تتجاوز حدًا رقميًا.', 'sql': "SELECT i.indicator_name AS indicator, o.observation_date AS date, o.value, i.unit FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' AND o.value > 50 ORDER BY o.value DESC LIMIT 300;"}, {'id': 'Q08', 'category': 'Filtering', 'title': 'Indicators with missing units', 'title_ar': 'المؤشرات التي لا تملك وحدة', 'description': 'Find missing or blank unit metadata.', 'description_ar': 'اكتشف الوحدات المفقودة أو الفارغة.', 'sql': "SELECT indicator_name AS indicator, domain FROM indicators WHERE unit IS NULL OR TRIM(unit)='' AND TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY domain, indicator_name;"}, {'id': 'Q09', 'category': 'Sorting', 'title': 'Sort indicators by domain', 'title_ar': 'ترتيب المؤشرات حسب المجال', 'description': 'Sort original indicator names by domain and name.', 'description_ar': 'رتّب أسماء المؤشرات حسب المجال والاسم.', 'sql': "SELECT domain, indicator_name AS indicator, unit FROM indicators WHERE TRIM(indicator_name) NOT GLOB '[0-9]*' ORDER BY domain ASC, indicator_name ASC;"}, {'id': 'Q10', 'category': 'Sorting', 'title': 'Show newest observations first', 'title_ar': 'عرض أحدث القيم أولًا', 'description': 'Sort observations from newest date to oldest.', 'description_ar': 'رتّب الملاحظات من أحدث تاريخ إلى أقدم تاريخ.', 'sql': "SELECT i.indicator_name AS indicator, o.observation_date AS date, o.value FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' ORDER BY o.observation_date DESC LIMIT 200;"}, {'id': 'Q11', 'category': 'LIMIT & DISTINCT', 'title': 'Show unique measurement units', 'title_ar': 'عرض وحدات القياس المختلفة', 'description': 'Use DISTINCT to list unique units in the dataset.', 'description_ar': 'استخدم DISTINCT لعرض وحدات القياس المختلفة في البيانات.', 'sql': 'SELECT DISTINCT domain, unit FROM indicators WHERE unit IS NOT NULL ORDER BY domain, unit;'}, {'id': 'Q12', 'category': 'LIMIT & DISTINCT', 'title': 'Show the 20 most recent records', 'title_ar': 'عرض أحدث 20 سجلًا', 'description': 'Use LIMIT to return a compact recent sample.', 'description_ar': 'استخدم LIMIT لإرجاع عينة مختصرة من أحدث السجلات.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, o.observation_date AS date, o.value FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' ORDER BY o.observation_date DESC LIMIT 20;"}, {'id': 'Q13', 'category': 'Aggregate', 'title': 'Count indicators by domain', 'title_ar': 'عدد المؤشرات في كل مجال', 'description': 'Use COUNT and GROUP BY to count indicators in each domain.', 'description_ar': 'استخدم COUNT وGROUP BY لحساب المؤشرات في كل مجال.', 'sql': 'SELECT domain, COUNT(*) AS indicator_count FROM indicators GROUP BY domain ORDER BY indicator_count DESC;'}, {'id': 'Q14', 'category': 'Aggregate', 'title': 'Count observations by domain', 'title_ar': 'عدد القيم المسجلة لكل مجال', 'description': 'Join observations to indicators, then count records by domain.', 'description_ar': 'اربط القيم بالمؤشرات ثم احسب السجلات لكل مجال.', 'sql': 'SELECT i.domain, COUNT(o.observation_id) AS observation_count FROM indicators i LEFT JOIN observations o ON o.indicator_id=i.indicator_id GROUP BY i.domain ORDER BY observation_count DESC;'}, {'id': 'Q15', 'category': 'Aggregate', 'title': 'Average value by indicator', 'title_ar': 'متوسط قيمة كل مؤشر', 'description': 'Calculate the average recorded value for each original indicator.', 'description_ar': 'احسب متوسط القيم المسجلة لكل مؤشر أصلي.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, ROUND(AVG(o.value),3) AS average_value FROM indicators i JOIN observations o ON o.indicator_id=i.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' AND o.value IS NOT NULL GROUP BY i.indicator_id, i.indicator_name, i.domain ORDER BY i.domain, indicator;"}, {'id': 'Q16', 'category': 'Aggregate', 'title': 'Minimum and maximum by indicator', 'title_ar': 'أقل وأعلى قيمة لكل مؤشر', 'description': 'Calculate minimum and maximum values for each indicator.', 'description_ar': 'احسب أقل وأعلى قيمة لكل مؤشر.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, MIN(o.value) AS minimum_value, MAX(o.value) AS maximum_value FROM indicators i JOIN observations o ON o.indicator_id=i.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' AND o.value IS NOT NULL GROUP BY i.indicator_id, i.indicator_name, i.domain ORDER BY i.domain, indicator;"}, {'id': 'Q17', 'category': 'Aggregate', 'title': 'Indicators with more than ten records', 'title_ar': 'المؤشرات ذات أكثر من عشر قيم', 'description': 'Use HAVING to keep indicators with more than ten observations.', 'description_ar': 'استخدم HAVING لإظهار المؤشرات التي تتجاوز عشر ملاحظات.', 'sql': "SELECT i.indicator_name AS indicator, COUNT(*) AS records_count FROM indicators i JOIN observations o ON o.indicator_id=i.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' GROUP BY i.indicator_id, i.indicator_name HAVING COUNT(*) > 10 ORDER BY records_count DESC;"}, {'id': 'Q18', 'category': 'Aggregate', 'title': 'Average by development domain', 'title_ar': 'متوسط القيم حسب مجال التنمية', 'description': 'Compare average recorded values across Economy, Environment and Social.', 'description_ar': 'قارن متوسط القيم المسجلة بين الاقتصاد والبيئة والمجتمع.', 'sql': 'SELECT i.domain, ROUND(AVG(o.value),3) AS domain_average, COUNT(*) AS records_count FROM indicators i JOIN observations o ON o.indicator_id=i.indicator_id WHERE o.value IS NOT NULL GROUP BY i.domain ORDER BY i.domain;'}, {'id': 'Q19', 'category': 'JOIN', 'title': 'Join indicators with observations', 'title_ar': 'ربط المؤشرات بالقيم المسجلة', 'description': 'Connect each observation to its original indicator name.', 'description_ar': 'اربط كل قيمة مسجلة باسم المؤشر الأصلي.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, o.observation_date AS date, o.value, i.unit FROM indicators i INNER JOIN observations o ON i.indicator_id=o.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' ORDER BY i.indicator_name, date LIMIT 500;"}, {'id': 'Q20', 'category': 'JOIN', 'title': 'Join observations with source files', 'title_ar': 'ربط القيم بملفات المصادر', 'description': 'Connect observation records to source file and worksheet names.', 'description_ar': 'اربط سجلات القيم بأسماء ملفات المصدر وأوراق العمل.', 'sql': "SELECT i.indicator_name AS indicator, o.observation_date AS date, o.value, s.source_file, s.source_sheet FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id LEFT JOIN sources s ON s.source_id=o.source_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' ORDER BY i.indicator_name, date LIMIT 500;"}, {'id': 'Q21', 'category': 'JOIN', 'title': 'Join all three main tables', 'title_ar': 'ربط الجداول الثلاثة الأساسية', 'description': 'Combine indicator, observation and source information in one result.', 'description_ar': 'اجمع بيانات المؤشر والقيمة والمصدر في نتيجة واحدة.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, o.observation_date AS date, o.value, i.unit, s.source_file, s.source_sheet FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id LEFT JOIN sources s ON s.source_id=o.source_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' ORDER BY i.domain, indicator, date LIMIT 500;"}, {'id': 'Q22', 'category': 'JOIN', 'title': 'Show indicators even without values', 'title_ar': 'إظهار المؤشرات حتى دون قيم', 'description': 'Use LEFT JOIN to retain indicators with no observations.', 'description_ar': 'استخدم LEFT JOIN للاحتفاظ بالمؤشرات حتى لو لم تكن لها قيم.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, COUNT(o.observation_id) AS observations_count FROM indicators i LEFT JOIN observations o ON o.indicator_id=i.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' GROUP BY i.indicator_id, i.indicator_name, i.domain ORDER BY observations_count, indicator;"}, {'id': 'Q23', 'category': 'JOIN', 'title': 'Show source file coverage', 'title_ar': 'تغطية ملفات المصادر', 'description': 'Count observations linked to each original source file.', 'description_ar': 'احسب القيم المرتبطة بكل ملف مصدر أصلي.', 'sql': 'SELECT s.source_file, s.source_sheet, COUNT(o.observation_id) AS records_count FROM sources s LEFT JOIN observations o ON o.source_id=s.source_id GROUP BY s.source_id, s.source_file, s.source_sheet ORDER BY records_count DESC;'}, {'id': 'Q24', 'category': 'Subqueries', 'title': 'Indicators above the overall average', 'title_ar': 'مؤشرات قيمها أعلى من المتوسط العام', 'description': 'Use a subquery to find observations above the database-wide average.', 'description_ar': 'استخدم استعلامًا فرعيًا لإيجاد القيم الأعلى من المتوسط العام.', 'sql': "SELECT i.indicator_name AS indicator, i.domain, o.observation_date AS date, o.value FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' AND o.value > (SELECT AVG(value) FROM observations WHERE value IS NOT NULL) ORDER BY o.value DESC LIMIT 200;"}, {'id': 'Q25', 'category': 'CTE', 'title': 'CTE summary of indicator values', 'title_ar': 'ملخص القيم باستخدام CTE', 'description': 'Build a common table expression for counts and averages.', 'description_ar': 'أنشئ CTE لحساب عدد القيم ومتوسطها.', 'sql': "WITH summary AS (\n    SELECT indicator_id, COUNT(*) AS records_count, ROUND(AVG(value),3) AS average_value\n    FROM observations\n    GROUP BY indicator_id\n)\nSELECT i.indicator_name AS indicator, i.domain, summary.records_count, summary.average_value\nFROM summary\nJOIN indicators i ON i.indicator_id=summary.indicator_id\nWHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*'\nORDER BY summary.records_count DESC;"}, {'id': 'Q26', 'category': 'CASE', 'title': 'Classify values into bands', 'title_ar': 'تصنيف القيم إلى فئات', 'description': 'Use CASE to label numeric values as low, medium or high.', 'description_ar': 'استخدم CASE لتصنيف القيم إلى منخفضة ومتوسطة ومرتفعة.', 'sql': "SELECT i.indicator_name AS indicator, o.observation_date AS date, o.value, CASE WHEN o.value IS NULL THEN 'Missing' WHEN o.value < 25 THEN 'Low' WHEN o.value < 75 THEN 'Medium' ELSE 'High' END AS value_band FROM observations o JOIN indicators i ON i.indicator_id=o.indicator_id LIMIT 300;"}, {'id': 'Q27', 'category': 'Window Functions', 'title': 'Rank indicators by record count', 'title_ar': 'ترتيب المؤشرات حسب عدد القيم', 'description': 'Use RANK to rank indicators by their observation counts.', 'description_ar': 'استخدم RANK لترتيب المؤشرات حسب عدد القيم المسجلة.', 'sql': "SELECT indicator, domain, records_count, RANK() OVER (ORDER BY records_count DESC) AS rank_no FROM (SELECT i.indicator_name AS indicator, i.domain, COUNT(o.observation_id) AS records_count FROM indicators i LEFT JOIN observations o ON o.indicator_id=i.indicator_id WHERE TRIM(i.indicator_name) NOT GLOB '[0-9]*' GROUP BY i.indicator_id, i.indicator_name, i.domain) x ORDER BY rank_no, indicator;"}, {'id': 'Q28', 'category': 'Data Quality', 'title': 'Review numeric-looking indicator labels', 'title_ar': 'مراجعة أسماء المؤشرات التي تظهر كأرقام', 'description': 'Identify indicator records whose stored name looks numeric and review their source context.', 'description_ar': 'اعرض السجلات التي يظهر فيها اسم المؤشر كرقم، مع المجال والوحدة، لمراجعة المصدر الأصلي.', 'sql': "SELECT indicator_name AS stored_label, domain, unit, frequency, description\nFROM indicators\nWHERE TRIM(indicator_name) GLOB '[0-9]*'\nORDER BY domain, indicator_name;"}, {'id': 'Q29', 'category': 'Sources', 'title': 'List original source files', 'title_ar': 'عرض ملفات المصادر الأصلية', 'description': 'Show the original file names, worksheets and import dates.', 'description_ar': 'اعرض أسماء الملفات الأصلية وأوراق العمل وتواريخ الاستيراد.', 'sql': 'SELECT source_file, source_sheet, source_path, imported_at FROM sources ORDER BY source_file, source_sheet;'}, {'id': 'Q30', 'category': 'UNION', 'title': 'Combine indicator counts for all domains', 'title_ar': 'دمج أعداد المؤشرات في المجالات', 'description': 'Use UNION ALL to combine three domain count queries.', 'description_ar': 'استخدم UNION ALL لدمج نتائج حساب المجالات الثلاثة.', 'sql': "SELECT 'Economy' AS domain, COUNT(*) AS indicators_count FROM indicators WHERE domain='Economy' UNION ALL SELECT 'Environment', COUNT(*) FROM indicators WHERE domain='Environment' UNION ALL SELECT 'Social', COUNT(*) FROM indicators WHERE domain='Social';"}]

@sql_studio_bp.get('/api/sql-library')
def sql_library():
    return jsonify({'success': True, 'queries': _query_library()})


def build_query_explanation_ar(sql, columns, rows, truncated=False):
    """Explain the actual read query and returned data in clear Arabic."""
    compact = re.sub(r"\s+", " ", sql).strip()
    upper = compact.upper()
    parts = []
    tables = []
    for table, label in (
        ("INDICATORS", "جدول المؤشرات"),
        ("OBSERVATIONS", "جدول القيم المسجلة"),
        ("SOURCES", "جدول مصادر البيانات"),
        ("SHEET_REVIEW", "جدول مراجعة أوراق العمل"),
        ("V_OBSERVATIONS_UNIQUE", "عرض القيم الفريدة"),
        ("V_OBSERVATION_PROVENANCE", "عرض تتبع مصادر القيم"),
    ):
        if re.search(r"\b" + table + r"\b", upper):
            tables.append(label)

    if "WITH " in upper:
        parts.append("فكرة الاستعلام: استخدمنا CTE (عبارة WITH) لإنشاء نتيجة مؤقتة منظمة، ثم اعتمد عليها الاستعلام الرئيسي.")
    elif "UNION" in upper:
        parts.append("فكرة الاستعلام: استخدمنا UNION لدمج نتائج أكثر من استعلام في مجموعة نتائج واحدة.")
    elif "CASE" in upper:
        parts.append("فكرة الاستعلام: استخدمنا CASE لتصنيف كل سجل وفق شروط محددة وإضافة عمود وصفي للنتيجة.")
    elif "GROUP BY" in upper:
        parts.append("نوع العملية: استخدم GROUP BY لتجميع السجلات المتشابهة، ثم حسب دوال التجميع ملخصًا لكل مجموعة.")
    elif "JOIN" in upper:
        parts.append("فكرة الاستعلام: استخدمنا JOIN لربط بيانات مترابطة من الجداول اعتمادًا على مفاتيح الربط، بدل عرض كل جدول منفصلًا.")
    else:
        parts.append("فكرة الاستعلام: استخدمنا SELECT لقراءة البيانات المطلوبة من قاعدة بيانات EDIP دون تعديلها.")

    if tables:
        parts.append("الجداول المستخدمة: " + "، ".join(tables) + ".")
    if re.search(r"\bWHERE\b", upper):
        parts.append("التصفية: شرط WHERE اختار السجلات المطابقة للشرط المكتوب فقط.")
    if "NOT GLOB" in upper and "INDICATOR_NAME" in upper:
        parts.append("ملاحظة جودة بيانات: تم استبعاد السجلات التي يظهر فيها اسم المؤشر كقيمة رقمية من قوائم الأسماء، حتى لا تُعرض القيمة وكأنها اسم مؤشر. يوجد استعلام مستقل لمراجعة هذه السجلات.")
    if re.search(r"\bHAVING\b", upper):
        parts.append("تصفية المجموعات: HAVING استبعد المجموعات التي لا تحقق شرط التجميع.")
    if re.search(r"\bORDER\s+BY\b", upper):
        parts.append("الترتيب: ORDER BY رتّب الصفوف الناتجة حسب الحقول المحددة.")
    if re.search(r"\bDISTINCT\b", upper):
        parts.append("إزالة التكرار: DISTINCT يعرض القيم أو التركيبات المختلفة فقط.")
    aggregate_terms = [term for term in ("COUNT", "SUM", "AVG", "MIN", "MAX") if re.search(r"\b"+term+r"\s*\(", upper)]
    if aggregate_terms:
        ar_terms = {"COUNT":"العد","SUM":"المجموع","AVG":"المتوسط","MIN":"أقل قيمة","MAX":"أعلى قيمة"}
        parts.append("الدوال المستخدمة: " + "، ".join(ar_terms[x] for x in aggregate_terms) + ".")

    if rows:
        parts.append(f"قراءة النتيجة: أعاد الاستعلام {len(rows)} صفًا و{len(columns)} أعمدة فعلية من قاعدة البيانات.")
        # Show actual domain counts if result includes domain and a count-like measure.
        lower_cols = [str(c).lower() for c in columns]
        domain_idx = next((i for i,c in enumerate(lower_cols) if c in ("domain","المجال")), None)
        metric_idx = next((i for i,c in enumerate(lower_cols) if any(k in c for k in ("count","records","observations","average","avg","sum","total","minimum","maximum","highest","lowest"))), None)
        if domain_idx is not None and metric_idx is not None:
            summaries=[]
            for row in rows[:6]:
                label=row.get(columns[domain_idx])
                value=row.get(columns[metric_idx])
                ar={"Economy":"الاقتصاد","Environment":"البيئة","Social":"المجتمع"}.get(str(label),str(label))
                summaries.append(f"{ar}: {value}")
            if summaries:
                parts.append("أبرز الأرقام الظاهرة: " + "؛ ".join(summaries) + ".")
        elif len(rows) <= 5 and len(columns) <= 5:
            # Compactly surface actual returned records for small result sets.
            samples=[]
            for row in rows[:4]:
                vals=[f"{columns[i]}: {row.get(columns[i])}" for i in range(min(len(columns),4))]
                samples.append("، ".join(vals))
            if samples:
                parts.append("عينة من النتائج الفعلية: " + " | ".join(samples) + ".")
    else:
        parts.append("نتيجة التنفيذ: لم يُرجع الاستعلام أي صفوف. قد تكون شروط التصفية لا تطابق بيانات الفترة أو المؤشر المختار.")
    if truncated:
        parts.append("تم عرض أول 1000 صف فقط لحماية أداء المنصة؛ يمكن تضييق شروط الاستعلام لعرض جزء محدد.")
    parts.append("الخلاصة: هذه النتيجة تصف البيانات المسجلة في قاعدة EDIP كما هي، ولا تثبت وحدها وجود علاقة سببية بين المؤشرات.")
    return "\n\n".join(parts)

@sql_studio_bp.post('/api/sql/execute')
def execute_sql():
    payload = request.get_json(silent=True) or {}
    sql = (payload.get('sql') or '').strip()
    if not sql:
        return jsonify({'success': False, 'error': 'Write or select a SQL query first.'}), 400
    if len(sql) > MAX_QUERY_LENGTH:
        return jsonify({'success': False, 'error': f'Query is too long (maximum {MAX_QUERY_LENGTH} characters).'}), 400

    # Permit read-only SELECT/CTE/EXPLAIN statements only. SQLite's authorizer
    # provides the real protection; the prefix check gives a clear early message.
    cleaned = re.sub(r'/\*.*?\*/|--[^\r\n]*', ' ', sql, flags=re.S).strip()
    first = re.match(r'([A-Za-z]+)', cleaned)
    if not first or first.group(1).upper() not in {'SELECT', 'WITH', 'EXPLAIN'}:
        return jsonify({'success': False, 'error': 'Only read-only SELECT, WITH and EXPLAIN queries are allowed on the EDIP database.'}), 403

    denied_actions = {
        getattr(sqlite3, name) for name in (
            'SQLITE_INSERT','SQLITE_UPDATE','SQLITE_DELETE','SQLITE_CREATE_INDEX','SQLITE_CREATE_TABLE',
            'SQLITE_CREATE_TEMP_INDEX','SQLITE_CREATE_TEMP_TABLE','SQLITE_CREATE_TEMP_TRIGGER','SQLITE_CREATE_TEMP_VIEW',
            'SQLITE_CREATE_TRIGGER','SQLITE_CREATE_VIEW','SQLITE_DROP_INDEX','SQLITE_DROP_TABLE',
            'SQLITE_DROP_TEMP_INDEX','SQLITE_DROP_TEMP_TABLE','SQLITE_DROP_TEMP_TRIGGER','SQLITE_DROP_TEMP_VIEW',
            'SQLITE_DROP_TRIGGER','SQLITE_DROP_VIEW','SQLITE_ALTER_TABLE','SQLITE_ATTACH','SQLITE_DETACH',
            'SQLITE_PRAGMA','SQLITE_REINDEX','SQLITE_ANALYZE','SQLITE_TRANSACTION','SQLITE_SAVEPOINT'
        ) if hasattr(sqlite3, name)
    }
    started = __import__('time').perf_counter()
    try:
        with get_db() as conn:
            def authorizer(action, arg1, arg2, db_name, trigger_name):
                if action in denied_actions:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            conn.set_authorizer(authorizer)
            deadline = __import__('time').monotonic() + QUERY_TIMEOUT_SECONDS
            conn.set_progress_handler(lambda: 1 if __import__('time').monotonic() > deadline else 0, 10000)
            cursor = conn.execute(sql)
            if cursor.description is None:
                return jsonify({'success': False, 'error': 'The statement did not return a result set.'}), 400
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchmany(MAX_QUERY_ROWS + 1)
            truncated = len(rows) > MAX_QUERY_ROWS
            rows = rows[:MAX_QUERY_ROWS]
            data = [{columns[i]: row[i] for i in range(len(columns))} for row in rows]
        elapsed = round((__import__('time').perf_counter() - started) * 1000, 2)
        explanation_ar = build_query_explanation_ar(sql, columns, data, truncated)
        return jsonify({'success': True, 'columns': columns, 'rows': data, 'row_count': len(data),
                        'truncated': truncated, 'max_rows': MAX_QUERY_ROWS, 'execution_ms': elapsed,
                        'explanation_ar': explanation_ar})
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if 'not authorized' in msg.lower():
            msg = 'This operation is blocked. The EDIP database is read-only; data-changing commands are disabled.'
        elif 'interrupted' in msg.lower():
            msg = f'Query exceeded the {QUERY_TIMEOUT_SECONDS}-second execution limit.'
        return jsonify({'success': False, 'error': msg}), 400
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


