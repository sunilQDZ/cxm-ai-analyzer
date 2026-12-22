import calendar
import math
from datetime import date
from typing import Optional, List, Dict, Any, Tuple
from scipy.stats import pearsonr
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from quadrant.repository import (
    get_survey,
    get_voc_alerts,
    get_linked_driver_questions,
    get_nps_question,
)
from prompts.quadrant_summary import build_quadrant_summary_prompt, classify_quadrant_rows, short_quadrant_name
from services.ai_service import call_ai_completion
from utils.helpers import normalize_nps_score

EMPTY_STATS: Dict[str, Any] = {
    "correlation": None,
    "r_squared": None,
    "t_stat": None,
    "p_value": None,
    "significant": "No",
}


def resolve_date_range(
    start_date: Optional[date],
    end_date: Optional[date],
    month: Optional[int],
    year: Optional[int],
) -> Tuple[Optional[date], Optional[date]]:
    if start_date or end_date:
        if start_date and not end_date:
            end_date = date.today()
        return start_date, end_date
    if month:
        y = year or date.today().year
        last_day = calendar.monthrange(y, month)[1]
        return date(y, month, 1), date(y, month, last_day)
    if year:
        return date(year, 1, 1), date(year, 12, 31)
    return None, None


def get_strength(r: Optional[float]) -> str:
    if r is None:
        return "N/A"
    abs_r = abs(r)
    if abs_r < 0.10:
        strength = "Negligible"
    elif abs_r < 0.30:
        strength = "Weak"
    elif abs_r < 0.50:
        strength = "Moderate"
    else:
        strength = "Strong"
    if r > 0:
        return f"{strength} (+)"
    if r < 0:
        return f"{strength} (-)"
    return strength


def get_quadrant(mentions: int, total_mentions: int, r: Optional[float], p_value: Optional[float]) -> str:
    if r is None or p_value is None:
        return "Insufficient Data"
    mention_share = (mentions / total_mentions) * 100 if total_mentions else 0
    significant = p_value < 0.05
    if r < 0 and mention_share >= 15:
        return "Major Detractor Driver - Fix First"
    if r < 0 and significant:
        return "Emerging Detractor Risk - Watch"
    if r > 0 and significant:
        return "Niche Promoter Driver - Nurture"
    if r > 0 and mention_share >= 15:
        return "Major Promoter Driver - Protect"
    return "Neutral - No clear NPS link"


def build_response_category_matrix(voc_alerts: List[Any]) -> List[Dict[str, Any]]:
    categories = sorted({voc.category for voc in voc_alerts if voc.category})
    matrix: Dict[Any, Dict[str, Any]] = {}
    for voc in voc_alerts:
        nps_score = normalize_nps_score(voc.score)
        if nps_score is None:
            continue
        response_id = voc.survey_res_id
        if response_id not in matrix:
            matrix[response_id] = {
                "survey_res_id": response_id,
                "nps": nps_score,
            }
            for category in categories:
                matrix[response_id][category] = 0
        if voc.category:
            matrix[response_id][voc.category] = 1
    return list(matrix.values())


def calculate_category_correlation(response_matrix: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not response_matrix:
        return {}
    categories = [
        key for key in response_matrix[0].keys() if key not in {"survey_res_id", "nps"}
    ]
    result: Dict[str, Any] = {}
    rows = [row for row in response_matrix if row.get("nps") is not None]
    y = [row["nps"] for row in rows]
    for category in categories:
        x = [row[category] for row in rows]
        if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
            result[category] = dict(EMPTY_STATS)
            continue
        pearson_res: Any = pearsonr(x, y)
        r = float(pearson_res[0])
        p_value = float(pearson_res[1])
        if not math.isfinite(r) or not math.isfinite(p_value):
            result[category] = dict(EMPTY_STATS)
            continue
        r_squared = r**2
        n = len(x)
        if abs(r) < 1:
            t_stat = r * math.sqrt((n - 2) / (1 - r_squared))
        else:
            t_stat = math.copysign(float("inf"), r)
        result[category] = {
            "correlation": round(float(r), 2),
            "r_squared": round(float(r_squared), 2),
            "t_stat": round(float(t_stat), 2) if math.isfinite(t_stat) else None,
            "p_value": round(float(p_value), 3),
            "significant": "Yes" if p_value < 0.05 else "No",
        }
    return result


def build_quadrant_table(category_data: Dict[str, Any], quadrant_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    table = []
    for category, data in category_data.items():
        quadrant = quadrant_data.get(category, {})
        table.append(
            {
                "theme": category,
                "mentions": data["mentions"],
                "share_of_mentions": data["mention_share"],
                "correlation": quadrant.get("correlation"),
                "r_squared": quadrant.get("r_squared"),
                "strength": quadrant.get("strength"),
                "t_stat": quadrant.get("t_stat"),
                "p_value": quadrant.get("p_value"),
                "significant": quadrant.get("significant"),
                "quadrant": quadrant.get("quadrant"),
            }
        )
    return table


def calculate_driver_quadrant(
    db: Session,
    survey_id: int,
    driver_questions: List[Any],
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    """Compare each configured CSAT/CES rating with NPS from the same response row."""
    bind = db.bind
    if bind is None:
        return None
    inspector = inspect(bind)
    if inspector is None:
        return None
    table_name = None
    for candidate in (
        f"survey_responses_{int(survey_id)}",
        f"survey_responses_nr_{int(survey_id)}",
        f"survey_response_nr_{int(survey_id)}",
    ):
        if inspector.has_table(candidate):
            table_name = candidate
            break
    if not table_name:
        return None
    columns = {column["name"] for column in inspector.get_columns(table_name)}
    nps_question = get_nps_question(db, survey_id)
    nps_slug_raw: Any = getattr(nps_question, "slug", None) if nps_question else None
    nps_slug = str(nps_slug_raw).strip() if nps_slug_raw else ""
    if not nps_slug or nps_slug not in columns:
        return None
    # Include CSAT/CES rating questions that have a configured scale and a response column.
    drivers = []
    for question in driver_questions:
        q_type = str(getattr(question, "type", "") or "").strip().lower()
        scale = getattr(question, "scale", None)
        q_slug_raw: Any = getattr(question, "slug", None)
        q_slug = str(q_slug_raw).strip() if q_slug_raw else ""
        if (
            q_slug
            and q_slug in columns
            and q_slug != nps_slug
            and q_type in {"csat", "ces", "rating"}
            and scale is not None
            and str(scale).strip()
        ):
            drivers.append(question)
    if not drivers:
        return None
    date_column = next(
        (
            name
            for name in ("response_date", "submitted_at", "created_at", "created_on")
            if name in columns
        ),
        None,
    )
    if (start_date or end_date) and not date_column:
        return None
    query = f"SELECT * FROM `{table_name}`"
    params: Dict[str, Any] = {}
    conditions: List[str] = []
    if start_date and date_column:
        conditions.append(f"DATE(`{date_column}`) >= :start_date")
        params["start_date"] = start_date
    if end_date and date_column:
        conditions.append(f"DATE(`{date_column}`) <= :end_date")
        params["end_date"] = end_date
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    rows = db.execute(text(query), params).mappings().all()
    if not rows:
        return None

    def serialize_date(value):
        if value is None:
            return None
        return value.isoformat() if hasattr(value, "isoformat") else str(value)

    def numeric_score(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def get_question_text(question):
        value = getattr(question, "question", None)
        return (
            value.strip() if isinstance(value, str) and value.strip() else question.slug
        )

    response_scores = []
    for row in rows:
        score = normalize_nps_score(row[nps_slug])
        if score is not None:
            response_scores.append(score)
    if not response_scores:
        return None
    driver_results: Dict[str, Dict[str, Any]] = {}
    for question in drivers:
        q_slug = str(getattr(question, "slug", ""))
        paired_scores = []
        for row in rows:
            nps_score = normalize_nps_score(row[nps_slug])
            driver_score = numeric_score(row.get(q_slug))
            if nps_score is None or driver_score is None:
                continue
            paired_scores.append((driver_score, nps_score))
        if not paired_scores:
            continue
        x = [pair[0] for pair in paired_scores]
        y = [pair[1] for pair in paired_scores]
        avg_performance = sum(x) / len(x)
        stats: Dict[str, Any] = {
            "correlation": None,
            "r_squared": None,
            "t_stat": None,
            "p_value": None,
            "significant": "No",
        }
        correlation_status = ""
        # Pearson r is undefined if either variable is constant, even with 3+ rows.
        if len(paired_scores) < 3:
            correlation_status = "Need at least 3 paired responses"
        elif len(set(x)) < 2:
            correlation_status = "Driver ratings have no variation"
        elif len(set(y)) < 2:
            correlation_status = "NPS scores have no variation"
        else:
            try:
                pearson_res: Any = pearsonr(x, y)
                r = float(pearson_res[0])
                p_value = float(pearson_res[1])
                if math.isfinite(r) and math.isfinite(p_value):
                    r_squared = r**2
                    n = len(x)
                    if abs(r) < 1:
                        t_stat = r * math.sqrt((n - 2) / (1 - r_squared))
                    else:
                        t_stat = math.copysign(float("inf"), r)
                    stats = {
                        "correlation": float(r),
                        "r_squared": float(r_squared),
                        "t_stat": float(t_stat),
                        "p_value": float(p_value),
                        "significant": "Yes" if p_value < 0.05 else "No",
                    }
                    correlation_status = "Calculated"
                else:
                    correlation_status = "Correlation returned a non-finite value"
            except (ValueError, FloatingPointError) as exc:
                correlation_status = f"Correlation error: {exc}"
        label = get_question_text(question)
        driver_results[question.slug] = {
            "theme": label,
            "driver": label,
            "question": label,
            "question_id": question.id,
            "question_type": getattr(question, "type", None),
            "scale": getattr(question, "scale", None),
            "responses": len(paired_scores),
            "avg_performance": avg_performance,
            "correlation_status": correlation_status,
            **stats,
        }
    if not driver_results:
        return None
    average_performance = sum(
        item["avg_performance"] for item in driver_results.values()
    ) / len(driver_results)
    valid_correlations = [
        item["correlation"]
        for item in driver_results.values()
        if item["correlation"] is not None
    ]
    average_impact = (
        sum(valid_correlations) / len(valid_correlations)
        if valid_correlations
        else None
    )
    quadrant_data: Dict[str, Any] = {}
    quadrant_table: List[Dict[str, Any]] = []
    for slug, item in driver_results.items():
        performance = float(item["avg_performance"])
        impact: Optional[float] = item["correlation"]
        r_squared_val: Optional[float] = item["r_squared"]
        t_stat_val: Optional[float] = item["t_stat"]
        p_val: Optional[float] = item["p_value"]
        performance_vs_avg = "High" if performance >= average_performance else "Low"
        if impact is None or average_impact is None:
            impact_vs_avg = "N/A"
            quadrant = "Insufficient Data"
        else:
            impact_vs_avg = "High" if impact >= average_impact else "Low"
            if performance_vs_avg == "High" and impact_vs_avg == "High":
                quadrant = "Maintain / Strength"
            elif performance_vs_avg == "Low" and impact_vs_avg == "High":
                quadrant = "Priority Focus"
            elif performance_vs_avg == "High" and impact_vs_avg == "Low":
                quadrant = "Monitor / Possible Overinvest"
            else:
                quadrant = "Low Priority"
        result: Dict[str, Any] = {
            **item,
            "avg_performance": round(performance, 2),
            "correlation": round(impact, 3) if impact is not None else None,
            "r_squared": (
                round(r_squared_val, 3) if r_squared_val is not None else None
            ),
            "t_stat": (
                round(t_stat_val, 3)
                if t_stat_val is not None and math.isfinite(t_stat_val)
                else None
            ),
            "p_value": (
                round(p_val, 4) if p_val is not None else None
            ),
            "strength": get_strength(impact),
            "performance_vs_avg": performance_vs_avg,
            "impact_vs_avg": impact_vs_avg,
            "quadrant": quadrant,
        }
        quadrant_data[slug] = result
        quadrant_table.append(result)
    total_responses = len(response_scores)
    promoters = sum(score >= 9 for score in response_scores)
    passives = sum(7 <= score <= 8 for score in response_scores)
    detractors = sum(score <= 6 for score in response_scores)
    nps = ((promoters - detractors) / total_responses) * 100 if total_responses else 0
    return {
        "analysis_type": "rating_vs_nps",
        "survey_id": survey_id,
        "start_date": serialize_date(start_date),
        "end_date": serialize_date(end_date),
        "nps_data": {
            "total_responses": total_responses,
            "promoters": promoters,
            "passives": passives,
            "detractors": detractors,
            "nps": round(nps, 2),
        },
        "average_performance": round(average_performance, 2),
        "average_impact": (
            round(average_impact, 3) if average_impact is not None else None
        ),
        "quadrant_data": quadrant_data,
        "quadrant_table": quadrant_table,
    }


def _calculate_theme_quadrant(
    db: Session,
    survey_id: int,
    client_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Calculates Theme Quadrant metrics from voc_alerts for the survey and date range."""
    voc_alerts = get_voc_alerts(
        db=db,
        survey_id=survey_id,
        start_date=start_date,
        end_date=end_date,
    )
    category_data: Dict[str, Dict[str, Any]] = {}
    for voc in voc_alerts:
        nps_score = normalize_nps_score(voc.score)
        raw_category: Any = getattr(voc, "category", None)
        if nps_score is None or not raw_category:
            continue
        keywords = [
            keyword.strip()
            for keyword in str(getattr(voc, "keyword", "") or "").split(",")
            if keyword.strip()
        ]
        keyword_hits = len(keywords)
        category = str(raw_category)
        if category not in category_data:
            category_data[category] = {
                "mentions": 0,
                "keyword_hits": 0,
                "responses": [],
            }
        category_data[category]["mentions"] += 1
        category_data[category]["keyword_hits"] += keyword_hits
        category_data[category]["responses"].append(
            {
                "voc_id": voc.id,
                "survey_res_id": voc.survey_res_id,
                "keyword_hits": keyword_hits,
                "keywords": keywords,
                "nps_score": nps_score,
            }
        )
    total_mentions = sum(data["mentions"] for data in category_data.values())
    for data in category_data.values():
        data["mention_share"] = (
            round((data["mentions"] / total_mentions) * 100, 2) if total_mentions else 0
        )
    response_category_matrix = build_response_category_matrix(voc_alerts)
    correlation_data = calculate_category_correlation(response_category_matrix)
    nps_scores = [row["nps"] for row in response_category_matrix]
    total_responses = len(nps_scores)
    promoters = sum(score >= 9 for score in nps_scores)
    passives = sum(7 <= score <= 8 for score in nps_scores)
    detractors = sum(score <= 6 for score in nps_scores)
    nps = ((promoters - detractors) / total_responses) * 100 if total_responses else 0
    quadrant_data: Dict[str, Any] = {}
    for category, data in category_data.items():
        correlation = correlation_data.get(category, {})
        r = correlation.get("correlation")
        p_value = correlation.get("p_value")
        quadrant_data[category] = {
            "mentions": data["mentions"],
            "mention_share": data["mention_share"],
            "correlation": r,
            "r_squared": correlation.get("r_squared"),
            "strength": get_strength(r),
            "t_stat": correlation.get("t_stat"),
            "p_value": p_value,
            "significant": correlation.get("significant", "No"),
            "quadrant": get_quadrant(
                mentions=data["mentions"],
                total_mentions=total_mentions,
                r=r,
                p_value=p_value,
            ),
        }
    quadrant_table = build_quadrant_table(
        category_data,
        quadrant_data,
    )
    average_mentions = total_mentions / len(category_data) if category_data else 0

    valid_correlations = [
        item.get("correlation")
        for item in correlation_data.values()
        if item.get("correlation") is not None
    ]

    average_correlation = (
        sum(valid_correlations) / len(valid_correlations)
        if valid_correlations
        else None
    )

    return {
        "survey_id": survey_id,
        "client_id": client_id,
        "segment": "theme_quadrant",
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "nps_data": {
            "total_responses": total_responses,
            "promoters": promoters,
            "passives": passives,
            "detractors": detractors,
            "nps": round(nps, 2),
        },
        "quadrant_data": quadrant_data,
        "quadrant_table": quadrant_table,
        "average_mentions": average_mentions,
        "valid_correlations": valid_correlations,
        "average_correlation": average_correlation,
    }


def _compute_driver_quadrant_for_survey(
    db: Session,
    survey_id: int,
    client_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    driver_questions = get_linked_driver_questions(db=db, survey_id=survey_id)
    if not driver_questions:
        return None
    driver_result = calculate_driver_quadrant(
        db=db,
        survey_id=survey_id,
        driver_questions=driver_questions,
        start_date=start_date,
        end_date=end_date,
    )
    if not driver_result:
        return None
    driver_result["client_id"] = client_id
    driver_result["segment"] = "driver_quadrant"
    return driver_result


def get_quadrant_data(
    db: Session,
    survey_id: int,
    client_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    month: Optional[int] = None,
    year: Optional[int] = None,
    segment: str = "theme_quadrant",
):
    if segment not in {"theme_quadrant", "driver_quadrant"}:
        raise ValueError("segment must be theme_quadrant or driver_quadrant")
    survey = get_survey(
        db=db,
        survey_id=survey_id,
        client_id=client_id,
    )
    if not survey:
        return None
    start_date, end_date = resolve_date_range(
        start_date,
        end_date,
        month,
        year,
    )

    driver_result = _compute_driver_quadrant_for_survey(
        db=db,
        survey_id=survey_id,
        client_id=client_id,
        start_date=start_date,
        end_date=end_date,
    )
    if segment == "driver_quadrant":
        if not driver_result:
            return None
        theme_result = _calculate_theme_quadrant(
            db=db,
            survey_id=survey_id,
            client_id=client_id,
            start_date=start_date,
            end_date=end_date,
        )
        driver_result["ai_summary_theme"] = generate_quadrant_ai_summary(theme_result)
        driver_result["ai_summary_driver"] = generate_quadrant_ai_summary(driver_result)
        return driver_result

    theme_result = _calculate_theme_quadrant(
        db=db,
        survey_id=survey_id,
        client_id=client_id,
        start_date=start_date,
        end_date=end_date,
    )
    theme_result["ai_summary_theme"] = generate_quadrant_ai_summary(theme_result)
    theme_result["ai_summary_driver"] = generate_quadrant_ai_summary(
        driver_result or {"segment": "driver_quadrant", "nps_data": {"total_responses": 0}, "quadrant_table": []}
    )
    return theme_result


def _raw_row_name(row: Dict[str, Any]) -> str:
    return str(row.get("theme") or row.get("driver") or row.get("question") or "").strip()


def _find_matching_row(title: str, desc: str, rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Finds the best matching row from quadrant_table:
    1) exact normalized name match on title,
    2) longest theme/driver name contained in title (or title contained in long driver question),
    3) longest theme/driver name contained in description,
    4) highest meaningful word overlap for shortened driver question titles.
    """
    if not rows:
        return None
    title_norm = title.strip().rstrip(".").lower()
    desc_norm = desc.strip().lower()
    ranked = sorted(rows, key=lambda item: len(_raw_row_name(item)), reverse=True)
    for row in ranked:
        r_name = _raw_row_name(row).rstrip(".").lower()
        if r_name and r_name == title_norm:
            return row
    for row in ranked:
        r_name = _raw_row_name(row).rstrip(".").lower()
        if r_name and (r_name in title_norm or (len(title_norm) >= 4 and title_norm in r_name)):
            return row
    for row in ranked:
        r_name = _raw_row_name(row).rstrip(".").lower()
        if r_name and r_name in desc_norm:
            return row

    stopwords = {"the", "and", "for", "with", "was", "were", "how", "you", "your", "did", "today", "our", "this", "that"}
    item_tokens = {
        w for w in "".join(ch if ch.isalnum() else " " for ch in title_norm).split()
        if len(w) >= 3 and w not in stopwords
    }
    if item_tokens:
        best_row: Optional[Dict[str, Any]] = None
        best_score = 0
        for row in ranked:
            r_name = _raw_row_name(row).rstrip(".").lower()
            r_tokens = {
                w for w in "".join(ch if ch.isalnum() else " " for ch in r_name).split()
                if len(w) >= 3 and w not in stopwords
            }
            overlap = len(item_tokens & r_tokens)
            if overlap >= 2 or (overlap == 1 and len(item_tokens) == 1):
                if overlap > best_score:
                    best_score = overlap
                    best_row = row
        if best_row is not None:
            return best_row
    return None


def _normalize_quadrant_summary_items(
    items: Any,
    default_prefix: str,
    candidate_rows: List[Dict[str, Any]],
    all_rows: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    if not items or not isinstance(items, list):
        return []
    allowed_quads = {short_quadrant_name(r.get("quadrant", "")) for r in candidate_rows} if candidate_rows else {"Neutral"}
    default_quad = short_quadrant_name(candidate_rows[0].get("quadrant", "")) if candidate_rows else "Neutral"
    normalized: List[Dict[str, str]] = []
    seen_titles: set[str] = set()
    seen_low_signal_quads: set[str] = set()
    for idx, item in enumerate(items, start=1):
        if isinstance(item, dict):
            title = str(item.get("title") or item.get("name") or f"{default_prefix} {idx}").strip()
            desc = str(item.get("description") or item.get("detail") or item.get("text") or "").strip()
            raw_quad = short_quadrant_name(str(item.get("quadrant") or "").strip())
            quad = raw_quad if raw_quad in allowed_quads else default_quad
        elif isinstance(item, str):
            text = item.strip()
            if ":" in text:
                parts = text.split(":", 1)
                title, desc = parts[0].strip(), parts[1].strip()
            else:
                title, desc = f"{default_prefix} {idx}", text
            quad = default_quad
        else:
            continue
        if title.lower() in ("", "n/a", "none") or title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())
        matched_row: Optional[Dict[str, Any]] = None
        matched_candidate = _find_matching_row(title, desc, candidate_rows)
        if matched_candidate is not None:
            matched_row = matched_candidate
            quad = short_quadrant_name(matched_candidate.get("quadrant", ""))
        elif all_rows:
            matched_other = _find_matching_row(title, desc, all_rows)
            if matched_other is not None:
                other_quad = short_quadrant_name(matched_other.get("quadrant", ""))
                if other_quad not in allowed_quads:
                    continue
                matched_row = matched_other
                quad = other_quad
        if matched_row is not None and _row_display_name(matched_row).lower() == "generic":
            desc = (
                "Uncategorized feedback limits visibility into customer problems. "
                "Review and classify feedback more accurately."
            )
        if quad in {"Neutral", "Insufficient Data"}:
            if quad in seen_low_signal_quads:
                continue
            seen_low_signal_quads.add(quad)
        normalized.append({"title": title, "quadrant": quad, "description": desc})
    return normalized


def _row_display_name(row: Dict[str, Any]) -> str:
    return str(row.get("theme") or row.get("driver") or row.get("question") or "Area").strip()


def _build_fallback_summary_item(segment: str, row: Dict[str, Any], kind: str) -> Dict[str, str]:
    name = _row_display_name(row)
    quad = short_quadrant_name(row.get("quadrant", "Neutral"))
    if segment == "driver_quadrant":
        avg_perf = row.get("avg_performance", "N/A")
        if kind == "focus":
            if quad == "Priority Focus":
                desc = f"Low performance ({avg_perf} avg) with high loyalty impact. Prioritize improvements here first."
            elif quad == "Low Priority":
                desc = f"Lower rating ({avg_perf} avg) with modest NPS impact. Plan incremental improvements after top priorities."
            else:
                desc = f"Strong rating ({avg_perf} avg) with lower NPS impact. Monitor performance without over-investing."
        else:
            desc = f"Strong customer rating ({avg_perf} avg). Maintain current standards and protect this experience."
        return {"title": name, "quadrant": quad, "description": desc}

    if name.lower() == "generic":
        return {
            "title": name,
            "quadrant": quad,
            "description": (
                "Uncategorized feedback limits visibility into customer problems. "
                "Review and classify feedback more accurately."
            ),
        }
    if kind == "focus":
        if quad == "Fix First":
            desc = f"Prioritize {name} improvements by identifying recurring complaints and resolving root causes."
        elif quad == "Watch":
            desc = f"Concerns around {name} require attention. Investigate reported issues and monitor recurrence."
        elif quad == "Insufficient Data":
            desc = f"Not enough feedback variety yet to measure impact on {name}. Continue collecting responses to identify clear trends."
        else:
            desc = f"High volume of mixed feedback on {name}. Monitor responses closely for emerging issues."
    elif quad == "Nurture":
        desc = f"{name} shows strong positive sentiment. Build on what works well to grow loyalty further."
    else:
        desc = f"Maintain {name} performance and address any minor concerns to protect this strength."
    return {"title": name, "quadrant": quad, "description": desc}


def _build_fallback_overview(
    nps_data: Dict[str, Any],
    focus_rows: Optional[List[Dict[str, Any]]] = None,
    strength_rows: Optional[List[Dict[str, Any]]] = None,
) -> str:
    total = nps_data.get("total_responses", 0)
    nps = nps_data.get("nps", 0)
    top_focus = _row_display_name(focus_rows[0]) if focus_rows else None
    top_strength = _row_display_name(strength_rows[0]) if strength_rows else None
    focus_quads = [short_quadrant_name(r.get("quadrant", "")) for r in (focus_rows or [])]
    has_actionable_focus = any(q not in {"Neutral", "Insufficient Data"} for q in focus_quads)
    has_insufficient_only = bool(focus_quads) and all(q == "Insufficient Data" for q in focus_quads)

    if top_focus and has_actionable_focus:
        if nps < 0:
            return f"Customer dissatisfaction is high (NPS is {nps}), with {top_focus} requiring immediate attention."
        return f"NPS is {nps} across {total} responses, with {top_focus} needing priority improvement" + (
            f" while maintaining {top_strength}." if top_strength else "."
        )
    if top_strength:
        return f"Overall NPS is {nps} across {total} responses; maintain {top_strength} as a key strength."
    if has_insufficient_only or not top_focus:
        return (
            f"Overall NPS is {nps} across {total} responses, with not enough data variety yet "
            f"to highlight clear priority drivers or strengths."
        )
    return (
        f"Overall NPS is {nps} across {total} responses, while individual themes remain Neutral. "
        f"Monitor key topics for emerging trends."
    )


def _build_concluded_fallback_items(segment: str, rows: List[Dict[str, Any]], kind: str) -> List[Dict[str, str]]:
    """
    Keeps actionable quadrant items individual (matching UI cards), while concluding
    multiple Neutral or Insufficient Data rows into one clean summary item.
    """
    result_items: List[Dict[str, str]] = []
    conclude_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        quad = short_quadrant_name(row.get("quadrant", "Neutral"))
        if quad in {"Neutral", "Insufficient Data"}:
            conclude_buckets.setdefault(quad, []).append(row)
        else:
            result_items.append(_build_fallback_summary_item(segment, row, kind))

    for quad, group_rows in conclude_buckets.items():
        if len(group_rows) == 1:
            result_items.append(_build_fallback_summary_item(segment, group_rows[0], kind))
            continue
        names = [_row_display_name(r) for r in group_rows[:3]]
        title = ", ".join(names)
        if quad == "Insufficient Data":
            desc = f"Not enough feedback variety yet across {title}. Keep collecting responses to identify clear trends."
        else:
            desc = f"Feedback across {title} is mixed with no clear NPS impact yet. Monitor for emerging trends."
        result_items.append({"title": title, "quadrant": quad, "description": desc})
    return result_items[:3]


def generate_quadrant_ai_summary(quadrant_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates a concise 'ai_summary' aligned to the Quadrant flow:
    - With data: {'overview', 'key_focus_areas', 'key_strengths'}
    - Without data: {'message', 'key_focus_areas': [], 'key_strengths': []}
    """
    quadrant_table = quadrant_result.get("quadrant_table") or []
    nps_data = quadrant_result.get("nps_data") or {}
    segment = str(quadrant_result.get("segment") or "theme_quadrant").strip().lower()
    if not quadrant_table or (nps_data.get("total_responses") or 0) == 0:
        segment_label = "driver" if segment == "driver_quadrant" else "theme"
        return {
            "message": f"No {segment_label} quadrant data available for the selected date range.",
            "key_focus_areas": [],
            "key_strengths": [],
        }

    focus_rows, strength_rows, _ = classify_quadrant_rows(segment, quadrant_table)

    prompt = build_quadrant_summary_prompt(quadrant_result)
    try:
        ai_result, _ = call_ai_completion(prompt)
    except Exception:
        ai_result = None

    if isinstance(ai_result, dict):
        overview = (
            str(ai_result.get("overview") or "").strip()
            or _build_fallback_overview(nps_data, focus_rows, strength_rows)
        )
        focus_items = (_normalize_quadrant_summary_items(ai_result.get("key_focus_areas"), "Key Focus Area", focus_rows, quadrant_table) if focus_rows else [])[:3]
        strength_items = (_normalize_quadrant_summary_items(ai_result.get("key_strengths"), "Key Strength", strength_rows, quadrant_table) if strength_rows else [])[:3]
    else:
        overview = _build_fallback_overview(nps_data, focus_rows, strength_rows)
        focus_items = _build_concluded_fallback_items(segment, focus_rows, "focus")
        strength_items = _build_concluded_fallback_items(segment, strength_rows, "strength")[:2]

    summary: Dict[str, Any] = {
        "overview": overview,
        "key_focus_areas": focus_items,
        "key_strengths": strength_items,
    }
    if not strength_items:
        summary["key_strengths_message"] = "No clear key strengths identified for this period."
    return summary
