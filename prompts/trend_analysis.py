import json
from typing import Any, Dict, Optional


def _to_dict(obj: Any) -> Dict[str, Any]:
    if not obj:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return {}


def _has_cat_data(cat: Dict[str, Any]) -> bool:
    if not cat:
        return False
    return any((cat.get(k) or 0) > 0 for k in ("mentions", "positive", "negative"))


def build_trend_analysis_prompt(
    category: str,
    start_date: str = "",
    end_date: str = "",
    month_1_data: Optional[Dict[str, Any]] = None,
    month_2_data: Optional[Dict[str, Any]] = None
) -> str:
    """
    Builds 2-Month Trend Comparison prompt with precomputed math metrics for positive & negative categories.
    """
    m1_dict = _to_dict(month_1_data)
    m2_dict = _to_dict(month_2_data)

    m1_name = m1_dict.get("month", "Month 1")
    m2_name = m2_dict.get("month", "Month 2")

    m1_sub = _to_dict(m1_dict.get("data"))
    m2_sub = _to_dict(m2_dict.get("data"))

    pos1 = _to_dict(m1_sub.get("positive_category"))
    pos2 = _to_dict(m2_sub.get("positive_category"))

    neg1 = _to_dict(m1_sub.get("negative_category"))
    neg2 = _to_dict(m2_sub.get("negative_category"))

    m1_pos_has = _has_cat_data(pos1)
    m2_pos_has = _has_cat_data(pos2)
    m1_neg_has = _has_cat_data(neg1)
    m2_neg_has = _has_cat_data(neg2)

    pos1_name = (pos1.get("name") if m1_pos_has else None) or (pos2.get("name") if m2_pos_has else None) or "Positive Experience"
    pos2_name = (pos2.get("name") if m2_pos_has else None) or (pos1.get("name") if m1_pos_has else None) or "Positive Experience"
    neg1_name = (neg1.get("name") if m1_neg_has else None) or (neg2.get("name") if m2_neg_has else None) or "Negative Experience"
    neg2_name = (neg2.get("name") if m2_neg_has else None) or (neg1.get("name") if m1_neg_has else None) or "Negative Experience"

    pos1_p = pos1.get("positive", 0)
    pos1_m = pos1.get("mentions", pos1_p + (pos1.get("negative") or 0))
    pos2_p = pos2.get("positive", 0)
    pos2_m = pos2.get("mentions", pos2_p + (pos2.get("negative") or 0))

    pos_diff = pos2_p - pos1_p
    pos_pct = ((pos_diff / pos1_p) * 100) if pos1_p > 0 else 0.0

    neg1_n = neg1.get("negative", 0)
    neg1_m = neg1.get("mentions", neg1_n + (neg1.get("positive") or 0))
    neg2_n = neg2.get("negative", 0)
    neg2_m = neg2.get("mentions", neg2_n + (neg2.get("positive") or 0))

    neg_diff = neg2_n - neg1_n
    neg_pct = ((neg_diff / neg1_n) * 100) if neg1_n > 0 else 0.0

    date_range_line = f"\nDATE RANGE: {start_date} to {end_date}" if start_date and end_date else ""

    # Positive metrics & instructions
    if not m1_pos_has and not m2_pos_has:
        pos_header = "None (No positive data)"
        pos_metrics_block = "1. Positive Category: No positive data available (0 mentions in both months)."
        pos_instruction = '3. Since no positive category data is available for either month, return "key_insights": [] (empty array). Do NOT fabricate insights for "N/A".'
        example_insights = []
    else:
        if m1_pos_has and m2_pos_has:
            pos_header = f'"{pos1_name}"' if pos1_name == pos2_name else f'{m1_name}: "{pos1_name}" vs {m2_name}: "{pos2_name}"'
            pos_shift_line = (
                f"   - Net Growth: {pos_diff:+} mentions ({pos_pct:+.1f}% change from {m1_name} to {m2_name})"
                if pos1_p > 0
                else f"   - Net Shift: +{pos2_p} positive mentions in {m2_name} (no prior positive baseline in {m1_name})"
            )
            pos_metrics_block = (
                f'1. Positive Category ({pos_header}):\n'
                f'   - {m1_name} ("{pos1_name}"): {pos1_p} positive mentions (Total Mentions: {pos1_m})\n'
                f'   - {m2_name} ("{pos2_name}"): {pos2_p} positive mentions (Total Mentions: {pos2_m})\n'
                f'{pos_shift_line}'
            )
            pos_instruction = (
                f'3. Generate "key_insights" focusing on the positive category for BOTH {m1_name} ("{pos1_name}") and {m2_name} ("{pos2_name}").'
            )
            example_insights = [
                {
                    "month": m1_name,
                    "title": f"Solid Baseline in {pos1_name}",
                    "description": f"Established a strong initial baseline in {m1_name} with {pos1_p} positive mentions for {pos1_name}.",
                },
                {
                    "month": m2_name,
                    "title": f"Strong Improvement in {pos2_name}",
                    "description": f"{pos2_name} recorded {pos2_p} positive mentions in {m2_name} compared to {pos1_p} for {pos1_name} in {m1_name}.",
                },
            ]
        elif m1_pos_has:
            pos_header = f'{m1_name}: "{pos1_name}"'
            pos_metrics_block = (
                f'1. Positive Category ({pos_header}):\n'
                f'   - {m1_name} ("{pos1_name}"): {pos1_p} positive mentions (Total Mentions: {pos1_m})\n'
                f'   - {m2_name}: No positive data (0 mentions)'
            )
            pos_instruction = (
                f'3. Generate "key_insights" ONLY for {m1_name} ("{pos1_name}"). Do NOT generate any insight for {m2_name} since it has 0 mentions.'
            )
            example_insights = [
                {
                    "month": m1_name,
                    "title": f"Solid Baseline in {pos1_name}",
                    "description": f"{m1_name} recorded {pos1_p} positive mentions for {pos1_name} (Total Mentions: {pos1_m}).",
                }
            ]
        else:
            pos_header = f'{m2_name}: "{pos2_name}"'
            pos_metrics_block = (
                f'1. Positive Category ({pos_header}):\n'
                f'   - {m1_name}: No positive data (0 mentions)\n'
                f'   - {m2_name} ("{pos2_name}"): {pos2_p} positive mentions (Total Mentions: {pos2_m})'
            )
            pos_instruction = (
                f'3. Generate "key_insights" ONLY for {m2_name} ("{pos2_name}"). Do NOT generate any insight for {m1_name} since it has 0 mentions.'
            )
            example_insights = [
                {
                    "month": m2_name,
                    "title": f"Positive Momentum in {pos2_name}",
                    "description": f"{m2_name} recorded {pos2_p} positive mentions for {pos2_name} (Total Mentions: {pos2_m}).",
                }
            ]

    # Negative metrics & instructions
    if not m1_neg_has and not m2_neg_has:
        neg_header = "None (No negative data)"
        neg_metrics_block = "2. Negative Category: No negative data available (0 mentions in both months)."
        neg_instruction = '4. Since no negative category data is available for either month, return "key_alerts": [] (empty array). Do NOT fabricate alerts for "N/A".'
        example_alerts = []
    else:
        if m1_neg_has and m2_neg_has:
            neg_header = f'"{neg1_name}"' if neg1_name == neg2_name else f'{m1_name}: "{neg1_name}" vs {m2_name}: "{neg2_name}"'
            neg_shift_line = (
                f"   - Net Shift: {neg_diff:+} mentions ({neg_pct:+.1f}% change from {m1_name} to {m2_name})"
                if neg1_n > 0
                else f"   - Net Shift: +{neg2_n} negative mentions in {m2_name} (no prior negative baseline in {m1_name})"
            )
            neg_metrics_block = (
                f'2. Negative Category ({neg_header}):\n'
                f'   - {m1_name} ("{neg1_name}"): {neg1_n} negative mentions (Total Mentions: {neg1_m})\n'
                f'   - {m2_name} ("{neg2_name}"): {neg2_n} negative mentions (Total Mentions: {neg2_m})\n'
                f'{neg_shift_line}'
            )
            neg_instruction = (
                f'4. Generate "key_alerts" focusing on the negative category for BOTH {m1_name} ("{neg1_name}") and {m2_name} ("{neg2_name}").'
            )
            example_alerts = [
                {
                    "month": m1_name,
                    "title": f"Initial {neg1_name} Bottlenecks",
                    "description": f"{m1_name} recorded {neg1_n} negative mentions for {neg1_name}, representing a primary operational friction point.",
                },
                {
                    "month": m2_name,
                    "title": f"Continued {neg2_name} Attention Required",
                    "description": f"{m2_name} recorded {neg2_n} negative mentions for {neg2_name} compared to {neg1_n} in {neg1_name} during {m1_name}.",
                },
            ]
        elif m1_neg_has:
            neg_header = f'{m1_name}: "{neg1_name}"'
            neg_metrics_block = (
                f'2. Negative Category ({neg_header}):\n'
                f'   - {m1_name} ("{neg1_name}"): {neg1_n} negative mentions (Total Mentions: {neg1_m})\n'
                f'   - {m2_name}: No negative data (0 mentions)'
            )
            neg_instruction = (
                f'4. Generate "key_alerts" ONLY for {m1_name} ("{neg1_name}"). Do NOT generate any alert for {m2_name} since it has 0 mentions.'
            )
            example_alerts = [
                {
                    "month": m1_name,
                    "title": f"Initial {neg1_name} Bottlenecks",
                    "description": f"{m1_name} recorded {neg1_n} negative mentions for {neg1_name}, representing a primary operational friction point.",
                }
            ]
        else:
            neg_header = f'{m2_name}: "{neg2_name}"'
            neg_metrics_block = (
                f'2. Negative Category ({neg_header}):\n'
                f'   - {m1_name}: No negative data (0 mentions)\n'
                f'   - {m2_name} ("{neg2_name}"): {neg2_n} negative mentions (Total Mentions: {neg2_m})'
            )
            neg_instruction = (
                f'4. Generate "key_alerts" ONLY for {m2_name} ("{neg2_name}"). Do NOT generate any alert for {m1_name} since it has 0 mentions.'
            )
            example_alerts = [
                {
                    "month": m2_name,
                    "title": f"{neg2_name} Attention Required",
                    "description": f"{m2_name} recorded {neg2_n} negative mentions for {neg2_name}, highlighting a key friction point.",
                }
            ]

    example_json = json.dumps({"key_insights": example_insights, "key_alerts": example_alerts}, indent=2)

    return f"""You are an expert Voice of Customer (VOC) & Customer Experience Analytics AI.

ANALYSIS TYPE: 2-MONTH CATEGORY TREND COMPARISON ANALYSIS
CATEGORY UNDER ANALYSIS: "{category}"{date_range_line}

POSITIVE CATEGORY: {pos_header}
NEGATIVE CATEGORY: {neg_header}

PRE-COMPUTED EXACT METRICS & STATISTICAL SHIFTS:
{pos_metrics_block}

{neg_metrics_block}

INSTRUCTIONS:
1. Ground ALL analysis strictly in the provided comparison data and exact metrics. Do NOT invent metrics, numbers, or unprovided categories, and NEVER generate insights/alerts for "N/A" or 0-mention categories.
2. CITE each active month's exact category name and exact counts in your narrative descriptions.
{pos_instruction}
   - Each insight MUST be an object with: "month" ("{m1_name}" or "{m2_name}"), "title" (concise 3-6 word header), and "description" (2-3 sentence narrative citing exact counts).
{neg_instruction}
   - Each alert MUST be an object with: "month" ("{m1_name}" or "{m2_name}"), "title" (concise 3-6 word header), and "description" (2-3 sentence narrative citing exact counts and pain points).

Return ONLY valid JSON matching this exact structure:
{example_json}

Return ONLY valid JSON. NO EXTRA TEXT.
"""


