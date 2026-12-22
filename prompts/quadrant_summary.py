from typing import Any, Dict, List


def short_quadrant_name(quadrant_label: str) -> str:
    """
    Maps full quadrant string to the clean UI badge name shown on the Quadrant chart.
    """
    q_lower = str(quadrant_label or "").lower()
    if "fix first" in q_lower:
        return "Fix First"
    if "watch" in q_lower:
        return "Watch"
    if "protect" in q_lower:
        return "Protect"
    if "nurture" in q_lower:
        return "Nurture"
    if "priority focus" in q_lower:
        return "Priority Focus"
    if "maintain" in q_lower or "strength" in q_lower:
        return "Maintain / Strength"
    if "monitor" in q_lower:
        return "Monitor"
    if "low priority" in q_lower:
        return "Low Priority"
    if "insufficient" in q_lower:
        return "Insufficient Data"
    return "Neutral"


def classify_quadrant_rows(
    segment: str, quadrant_table: List[Dict[str, Any]]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Classifies quadrant_table rows strictly matching the Quadrant chart flow:
    - theme_quadrant:
        * focus_areas: Fix First (major detractor) then Watch (emerging detractor);
                       falls back to top negative-leaning Neutral items only if no Fix First / Watch exist.
        * strengths:   Protect (major promoter) then Nurture (niche promoter) strictly.
    - driver_quadrant:
        * focus_areas: Priority Focus, Monitor / Possible Overinvest, and Low Priority (excluding Insufficient Data).
        * strengths:   Maintain / Strength strictly.
    """
    focus_areas: List[Dict[str, Any]] = []
    strengths: List[Dict[str, Any]] = []
    others: List[Dict[str, Any]] = []

    if segment == "driver_quadrant":
        for row in quadrant_table:
            if not isinstance(row, dict):
                continue
            q_lower = str(row.get("quadrant") or "").lower()

            if "priority focus" in q_lower or "monitor" in q_lower or "low priority" in q_lower:
                focus_areas.append(row)
            elif "maintain" in q_lower or "strength" in q_lower:
                strengths.append(row)
            else:
                others.append(row)

        def _driver_rank(r: Dict[str, Any]) -> tuple[int, float]:
            ql = str(r.get("quadrant", "")).lower()
            if "priority focus" in ql:
                return (0, float(r.get("avg_performance") or 0))
            if "monitor" in ql:
                return (1, float(r.get("avg_performance") or 0))
            return (2, float(r.get("avg_performance") or 0))

        focus_areas.sort(key=_driver_rank)
        strengths.sort(key=lambda r: -(r.get("correlation") or 0))
        return focus_areas, strengths, others

    # Theme Quadrant exact chart classification
    fix_first: List[Dict[str, Any]] = []
    watch: List[Dict[str, Any]] = []
    protect: List[Dict[str, Any]] = []
    nurture: List[Dict[str, Any]] = []
    neutral_neg: List[Dict[str, Any]] = []

    for row in quadrant_table:
        if not isinstance(row, dict):
            continue
        q_lower = str(row.get("quadrant") or "").lower()
        r_val = row.get("correlation")

        if "fix first" in q_lower:
            fix_first.append(row)
        elif "watch" in q_lower:
            watch.append(row)
        elif "protect" in q_lower:
            protect.append(row)
        elif "nurture" in q_lower:
            nurture.append(row)
        else:
            others.append(row)
            if r_val is not None and r_val < 0:
                neutral_neg.append(row)

    fix_first.sort(key=lambda r: -(r.get("share_of_mentions") or 0))
    watch.sort(key=lambda r: (r.get("correlation") or 0))
    protect.sort(key=lambda r: -(r.get("share_of_mentions") or 0))
    nurture.sort(key=lambda r: -(r.get("correlation") or 0))
    neutral_neg.sort(key=lambda r: (-(r.get("mentions") or 0), r.get("correlation") or 0))

    focus_areas = fix_first + watch
    strengths = protect + nurture

    # When a survey has only Neutral items (no Fix First / Watch), surface top-volume / negative-leaning Neutral items under focus_areas only
    if not focus_areas and others:
        fallback_sorted = neutral_neg if neutral_neg else sorted(others, key=lambda r: -(r.get("mentions") or 0))
        focus_areas = fallback_sorted[:3]

    return focus_areas, strengths, others


_classify_quadrant_rows = classify_quadrant_rows


def _impact_phrase(segment: str, row: Dict[str, Any]) -> str:
    r_val = row.get("correlation")
    quad = short_quadrant_name(row.get("quadrant", "Neutral"))
    if segment == "driver_quadrant":
        imp_vs = str(row.get("impact_vs_avg") or "").strip().lower()
        if imp_vs == "high":
            return "High impact on customer loyalty"
        if imp_vs == "low":
            return "Lower impact on customer loyalty"
        return "Impact unclear"

    if r_val is None:
        return "Not enough data to measure impact"
    if quad == "Protect":
        return "Strong strength worth maintaining" if r_val >= 0.3 else "Key strength worth maintaining"
    if quad == "Nurture":
        return "Positive strength worth growing"
    if r_val <= -0.3:
        return "Strongly pulls satisfaction down"
    if r_val < -0.1:
        return "Pulls satisfaction down"
    if r_val < 0:
        return "Slight negative lean"
    if r_val >= 0.3:
        return "Strongly lifts satisfaction"
    if r_val > 0.1:
        return "Lifts satisfaction"
    return "No clear positive or negative impact"


def _format_row_line(segment: str, row: Dict[str, Any]) -> str:
    name = row.get("theme") or row.get("driver") or row.get("question") or "Unknown"
    quadrant = short_quadrant_name(row.get("quadrant", "Neutral"))
    impact = _impact_phrase(segment, row)

    if segment == "driver_quadrant":
        avg_perf = row.get("avg_performance", "N/A")
        perf_vs = str(row.get("performance_vs_avg") or "N/A").lower()
        return f'- "{name}" | Quadrant: {quadrant} | Avg Rating: {avg_perf} ({perf_vs} vs average) | {impact}'

    mentions = row.get("mentions", 0)
    share = row.get("share_of_mentions", 0)
    return f'- "{name}" | Quadrant: {quadrant} | {mentions} mentions ({share}% of feedback) | {impact}'


def build_quadrant_summary_prompt(quadrant_result: Dict[str, Any]) -> str:
    """
    Builds a clear, plain-English Quadrant AI summary prompt aligned with the Quadrant chart flow:
    generates 'overview', 'key_focus_areas', and 'key_strengths'.
    """
    segment = str(quadrant_result.get("segment") or "theme_quadrant").strip().lower()
    nps_data = quadrant_result.get("nps_data") or {}
    quadrant_table = quadrant_result.get("quadrant_table") or []
    start_date = quadrant_result.get("start_date") or "N/A"
    end_date = quadrant_result.get("end_date") or "N/A"

    total_responses = nps_data.get("total_responses", 0)
    promoters = nps_data.get("promoters", 0)
    detractors = nps_data.get("detractors", 0)
    nps_score = nps_data.get("nps", 0)

    focus_rows, strength_rows, _ = classify_quadrant_rows(segment, quadrant_table)
    all_neutral = not strength_rows and bool(focus_rows) and all(
        short_quadrant_name(r.get("quadrant", "")) == "Neutral" for r in focus_rows
    )
    all_insufficient = not strength_rows and bool(focus_rows) and all(
        short_quadrant_name(r.get("quadrant", "")) == "Insufficient Data" for r in focus_rows
    )

    focus_block = "\n".join(_format_row_line(segment, r) for r in focus_rows[:5]) if focus_rows else "- None"
    strength_block = "\n".join(_format_row_line(segment, r) for r in strength_rows[:5]) if strength_rows else "- None"

    date_line = f"\nDATE RANGE: {start_date} to {end_date}" if start_date != "N/A" or end_date != "N/A" else ""

    if all_neutral:
        overview_instr = (
            '3. "overview": 1 short executive sentence (max 22 words) summarizing overall sentiment and clearly noting '
            'that individual themes/drivers currently fall within the Neutral quadrant and should be monitored.'
        )
    elif all_insufficient or (not focus_rows and not strength_rows):
        overview_instr = (
            '3. "overview": 1 short executive sentence (max 22 words) stating overall sentiment and noting that '
            'there is not enough data variety yet to highlight clear priority drivers or strengths.'
        )
    elif not focus_rows and strength_rows:
        overview_instr = (
            '3. "overview": 1 short executive sentence (max 22 words) stating overall sentiment and highlighting '
            'the listed strength area to maintain (do not invent driver issues not listed above).'
        )
    else:
        overview_instr = (
            '3. "overview": 1 short executive sentence (max 22 words) stating overall customer sentiment '
            'and the #1 area requiring attention or protection.'
        )
    focus_instr = (
        '4. "key_focus_areas" (1-3 items): Priority issues and focus areas with concrete corrective suggestions. '
        'If items are "Neutral" or "Insufficient Data", conclude all of them into ONE single summary item.'
        if focus_rows
        else '4. Return "key_focus_areas": [].'
    )
    strength_instr = (
        '5. "key_strengths" (1-2 items, max 3): Strengths worth keeping — state how to maintain Protect / Maintain / Strength areas or grow Nurture areas (never describe them as "mixed feedback").'
        if strength_rows
        else '5. Return "key_strengths": [].'
    )

    mode_label = "DRIVER QUADRANT" if segment == "driver_quadrant" else "THEME QUADRANT"

    return f"""You are a senior Customer Experience Advisor. Write an actionable {mode_label} summary focused on practical suggestions and improvements for business leaders.{date_line}

OVERALL SCORE: NPS {nps_score} from {total_responses} responses ({promoters} promoters, {detractors} detractors)

FOCUS & IMPROVEMENT AREAS:
{focus_block}

STRENGTH AREAS:
{strength_block}

WRITING RULES:
1. Focus on **insights, clear suggestions, and improvement actions** — NOT just repeating mention counts or percentages that are already shown in the table.
2. Use simple, direct business English with zero statistical jargon (NEVER write "r=", "correlation", "p-value", "detractor driver", or "NPS advocacy").
3. Use ONLY the exact topic/driver names and quadrant labels given above. If "Generic" is present, explain that uncategorized feedback limits visibility into customer problems and recommend reviewing and classifying feedback more accurately. For "Neutral" or "Insufficient Data" items, conclude them into one summary item and suggest collecting more feedback and monitoring trends.
{overview_instr}
{focus_instr}
{strength_instr}
6. Each item MUST have:
   - "title": Topic/driver name (or comma-separated names when concluding Neutral/Insufficient Data items).
   - "quadrant": Exact quadrant badge from above ("Fix First", "Watch", "Protect", "Nurture", "Priority Focus", "Maintain / Strength", "Monitor", "Low Priority", "Neutral", or "Insufficient Data").
   - "description": 1-2 short, crisp sentences (max 24 words) giving a clear takeaway and an actionable suggestion or improvement step.

Return ONLY valid JSON with keys: "overview", "key_focus_areas", "key_strengths". NO EXTRA TEXT.
"""
