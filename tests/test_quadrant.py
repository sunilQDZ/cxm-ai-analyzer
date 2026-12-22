from datetime import date
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app import app
from config import API_TOKEN
from quadrant.schema import QuadrantRequest
from quadrant.service import (
    get_strength,
    get_quadrant,
    resolve_date_range,
    calculate_category_correlation,
    build_response_category_matrix,
    calculate_driver_quadrant,
    get_quadrant_data,
)
from utils.helpers import normalize_nps_score

client = TestClient(app)
VALID_HEADERS = {"x-api-key": API_TOKEN}
INVALID_HEADERS = {"x-api-key": "invalid-token-123"}


def test_quadrant_schema_validation():
    # Valid payload
    req = QuadrantRequest(client_id=1, survey_id=10, start_date=date(2026, 1, 1), end_date=date(2026, 1, 31))
    assert req.client_id == 1
    assert req.survey_id == 10
    assert req.start_date is not None and req.end_date is not None and req.start_date <= req.end_date

    # Reversed dates should auto-swap
    req_reversed = QuadrantRequest(client_id=1, survey_id=10, start_date=date(2026, 5, 1), end_date=date(2026, 1, 1))
    assert req_reversed.start_date == date(2026, 1, 1)
    assert req_reversed.end_date == date(2026, 5, 1)

    # Segment defaults and choices
    assert req.segment == "theme_quadrant"
    req_driver = QuadrantRequest(client_id=1, survey_id=10, segment="driver_quadrant")
    assert req_driver.segment == "driver_quadrant"


def test_normalize_nps_score():
    assert normalize_nps_score(9) == 9
    assert normalize_nps_score("10") == 10
    assert normalize_nps_score("8/10") == 8
    assert normalize_nps_score("invalid") is None
    assert normalize_nps_score(15) is None
    assert normalize_nps_score(None) is None


def test_get_strength():
    assert get_strength(None) == "N/A"
    assert "Strong (+)" in get_strength(0.65)
    assert "Moderate (-)" in get_strength(-0.35)
    assert "Weak (+)" in get_strength(0.25)
    assert "Negligible" in get_strength(0.05)


def test_get_quadrant():
    assert get_quadrant(10, 100, None, None) == "Insufficient Data"
    # Major detractor driver (r < 0, share >= 15%)
    assert get_quadrant(20, 100, -0.4, 0.01) == "Major Detractor Driver - Fix First"
    # Emerging detractor risk (r < 0, share < 15, significant)
    assert get_quadrant(5, 100, -0.4, 0.01) == "Emerging Detractor Risk - Watch"
    # When r > 0 and significant, it matches Niche Promoter Driver first
    assert get_quadrant(25, 100, 0.5, 0.01) == "Niche Promoter Driver - Nurture"
    # When r > 0 and mention_share >= 15 but not significant
    assert get_quadrant(25, 100, 0.5, 0.10) == "Major Promoter Driver - Protect"
    # Neutral
    assert get_quadrant(5, 100, 0.1, 0.5) == "Neutral - No clear NPS link"


def test_resolve_date_range():
    d1, d2 = resolve_date_range(date(2026, 2, 1), date(2026, 2, 28), None, None)
    assert d1 == date(2026, 2, 1)
    assert d2 == date(2026, 2, 28)

    # By month and year
    d1, d2 = resolve_date_range(None, None, 2, 2024)
    assert d1 == date(2024, 2, 1)
    assert d2 == date(2024, 2, 29)


def test_calculate_category_correlation():
    matrix = [
        {"survey_res_id": 1, "nps": 10, "Speed": 1, "Pricing": 0},
        {"survey_res_id": 2, "nps": 9, "Speed": 1, "Pricing": 0},
        {"survey_res_id": 3, "nps": 4, "Speed": 0, "Pricing": 1},
        {"survey_res_id": 4, "nps": 3, "Speed": 0, "Pricing": 1},
    ]
    res = calculate_category_correlation(matrix)
    assert "Speed" in res
    assert res["Speed"]["correlation"] > 0
    assert "Pricing" in res
    assert res["Pricing"]["correlation"] < 0


def test_quadrant_unauthorized():
    payload = {
        "client_id": 1,
        "survey_id": 10,
        "start_date": "2026-01-01",
        "end_date": "2026-01-31"
    }
    # No header
    res1 = client.post("/api/quadrant", json=payload)
    assert res1.status_code == 401
    assert res1.json()["detail"] == "Unauthorized API Token"

    # Invalid header
    res2 = client.post("/api/quadrant", json=payload, headers=INVALID_HEADERS)
    assert res2.status_code == 401
    assert res2.json()["detail"] == "Unauthorized API Token"


@patch("quadrant.router.get_quadrant_data")
def test_quadrant_endpoint_survey_not_found(mock_get_data):
    mock_get_data.return_value = None

    payload = {
        "client_id": 999,
        "survey_id": 999,
        "start_date": "2026-01-01",
        "end_date": "2026-01-31"
    }
    response = client.post("/api/quadrant", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 404
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "Quadrant analysis data not found"


@patch("quadrant.router.get_quadrant_data")
def test_quadrant_endpoint_success(mock_get_data):
    mock_get_data.return_value = {
        "survey_id": 10,
        "client_id": 1,
        "segment": "theme_quadrant",
        "start_date": "2026-01-01",
        "end_date": "2026-01-31",
        "nps_data": {
            "total_responses": 100,
            "promoters": 70,
            "passives": 20,
            "detractors": 10,
            "nps": 60.0
        },
        "quadrant_data": {
            "Delivery": {
                "mentions": 30,
                "mention_share": 30.0,
                "correlation": 0.45,
                "r_squared": 0.20,
                "strength": "Moderate (+)",
                "t_stat": 2.1,
                "p_value": 0.02,
                "significant": "Yes",
                "quadrant": "Major Promoter Driver - Protect"
            }
        },
        "quadrant_table": []
    }

    payload = {
        "client_id": 1,
        "survey_id": 10,
        "start_date": "2026-01-01",
        "end_date": "2026-01-31"
    }
    # Test POST /api/quadrant
    response = client.post("/api/quadrant", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["survey_id"] == 10
    assert "Delivery" in data["data"]["quadrant_data"]

    # Ensure POST /quadrant without prefix returns 404
    response_no_prefix = client.post("/quadrant", json=payload, headers=VALID_HEADERS)
    assert response_no_prefix.status_code == 404


@patch("quadrant.router.get_quadrant_data")
def test_quadrant_endpoint_driver_segment(mock_get_data):
    mock_get_data.return_value = {
        "analysis_type": "rating_vs_nps",
        "survey_id": 10,
        "client_id": 1,
        "segment": "driver_quadrant",
        "start_date": None,
        "end_date": None,
        "nps_data": {
            "total_responses": 50,
            "promoters": 30,
            "passives": 15,
            "detractors": 5,
            "nps": 50.0
        },
        "average_performance": 4.2,
        "average_impact": 0.48,
        "quadrant_data": {},
        "quadrant_table": []
    }

    payload = {
        "client_id": 1,
        "survey_id": 10,
        "segment": "driver_quadrant"
    }
    response = client.post("/api/quadrant", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["segment"] == "driver_quadrant"
    mock_get_data.assert_called_with(
        db=mock_get_data.call_args.kwargs["db"],
        survey_id=10,
        client_id=1,
        start_date=None,
        end_date=None,
        month=None,
        year=None,
        segment="driver_quadrant"
    )


def test_calculate_driver_quadrant():
    mock_db = MagicMock()
    mock_inspector = MagicMock()
    mock_db.bind = MagicMock()

    with patch("quadrant.service.inspect", return_value=mock_inspector), \
         patch("quadrant.service.get_nps_question") as mock_nps_q:

        mock_inspector.has_table.return_value = True
        mock_inspector.get_columns.return_value = [
            {"name": "id"},
            {"name": "nps_col"},
            {"name": "driver_csat"},
            {"name": "response_date"},
        ]

        mock_nps = MagicMock()
        mock_nps.slug = "nps_col"
        mock_nps_q.return_value = mock_nps

        driver_q = MagicMock()
        driver_q.id = 101
        driver_q.slug = "driver_csat"
        driver_q.type = "csat"
        driver_q.scale = "1-5"
        driver_q.question = "How satisfied are you?"

        # Mock database rows: (5, 10), (4, 9), (2, 4), (1, 2)
        mock_rows = [
            {"id": 1, "nps_col": 10, "driver_csat": 5, "response_date": date(2026, 1, 1)},
            {"id": 2, "nps_col": 9, "driver_csat": 4, "response_date": date(2026, 1, 2)},
            {"id": 3, "nps_col": 4, "driver_csat": 2, "response_date": date(2026, 1, 3)},
            {"id": 4, "nps_col": 2, "driver_csat": 1, "response_date": date(2026, 1, 4)},
        ]
        mock_execute = MagicMock()
        mock_execute.mappings.return_value.all.return_value = mock_rows
        mock_db.execute.return_value = mock_execute

        result = calculate_driver_quadrant(
            db=mock_db,
            survey_id=1,
            driver_questions=[driver_q],
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 31),
        )

        assert result is not None
        assert result["analysis_type"] == "rating_vs_nps"
        assert result["survey_id"] == 1
        assert "driver_csat" in result["quadrant_data"]
        quadrant_info = result["quadrant_data"]["driver_csat"]
        assert quadrant_info["responses"] == 4
        assert quadrant_info["correlation"] > 0
        assert quadrant_info["avg_performance"] == 3.0
        assert result["nps_data"]["total_responses"] == 4
        assert result["nps_data"]["promoters"] == 2
        assert result["nps_data"]["detractors"] == 2


def test_quadrant_ai_summary_theme_and_driver():
    from prompts.quadrant_summary import build_quadrant_summary_prompt
    from quadrant.service import generate_quadrant_ai_summary

    theme_result = {
        "survey_id": 10,
        "client_id": 1,
        "segment": "theme_quadrant",
        "start_date": "2026-01-01",
        "end_date": "2026-01-31",
        "nps_data": {"total_responses": 100, "promoters": 60, "passives": 20, "detractors": 20, "nps": 40.0},
        "average_mentions": 25.0,
        "average_correlation": 0.05,
        "quadrant_table": [
            {
                "theme": "Support",
                "mentions": 25,
                "share_of_mentions": 25.0,
                "correlation": -0.45,
                "strength": "Moderate (-)",
                "p_value": 0.01,
                "significant": "Yes",
                "quadrant": "Major Detractor Driver - Fix First",
            },
            {
                "theme": "Delivery",
                "mentions": 35,
                "share_of_mentions": 35.0,
                "correlation": 0.55,
                "strength": "Strong (+)",
                "p_value": 0.002,
                "significant": "Yes",
                "quadrant": "Major Promoter Driver - Protect",
            },
        ],
    }

    prompt = build_quadrant_summary_prompt(theme_result)
    assert "THEME QUADRANT" in prompt
    assert '"Support"' in prompt
    assert '"Delivery"' in prompt
    assert "Fix First" in prompt
    assert "Strongly pulls satisfaction down" in prompt

    # 1. Mocked AI response
    with patch("quadrant.service.call_ai_completion") as mock_ai:
        mock_ai.return_value = (
            {
                "overview": "NPS is 40.0 across 100 responses, led by Delivery strength while Support delays pull scores down.",
                "key_focus_areas": [{"title": "Support", "quadrant": "Fix First", "description": "Prioritize support improvements to resolve recurring delays."}],
                "key_strengths": [{"title": "Delivery", "quadrant": "Protect", "description": "Maintain fast delivery performance to protect loyalty."}],
            },
            "openai",
        )
        summary = generate_quadrant_ai_summary(theme_result)
        assert "status" not in summary
        assert "key_issues" not in summary
        assert "key_strengths_message" not in summary
        assert "key_focus_areas_message" not in summary
        assert "NPS is 40.0" in summary["overview"]
        assert summary["key_focus_areas"][0]["quadrant"] == "Fix First"
        assert summary["key_strengths"][0]["quadrant"] == "Protect"

    # 2. Fallback when AI is unavailable (actionable suggestions, no statistical jargon)
    with patch("quadrant.service.call_ai_completion", return_value=(None, "unavailable")):
        fallback = generate_quadrant_ai_summary(theme_result)
        assert "key_issues" not in fallback
        assert "NPS is 40.0" in fallback["overview"]
        assert "Support" in fallback["overview"]
        assert fallback["key_focus_areas"][0]["title"] == "Support"
        assert fallback["key_focus_areas"][0]["quadrant"] == "Fix First"
        assert "r=" not in fallback["key_focus_areas"][0]["description"]
        assert fallback["key_strengths"][0]["title"] == "Delivery"
        assert fallback["key_strengths"][0]["quadrant"] == "Protect"
        assert "r=" not in fallback["key_strengths"][0]["description"]

    # 3. Empty table returns clear short no-data message and empty arrays without calling AI
    with patch("quadrant.service.call_ai_completion") as mock_ai:
        empty_summary = generate_quadrant_ai_summary({"segment": "theme_quadrant", "nps_data": {"total_responses": 0}, "quadrant_table": []})
        assert empty_summary == {
            "message": "No theme quadrant data available for the selected date range.",
            "key_focus_areas": [],
            "key_strengths": [],
        }
        empty_driver_summary = generate_quadrant_ai_summary({"segment": "driver_quadrant", "nps_data": {"total_responses": 0}, "quadrant_table": []})
        assert empty_driver_summary == {
            "message": "No driver quadrant data available for the selected date range.",
            "key_focus_areas": [],
            "key_strengths": [],
        }
        mock_ai.assert_not_called()

    # 4. End-to-end get_quadrant_data populates BOTH ai_summary_theme and ai_summary_driver in /api/quadrant response
    mock_survey = MagicMock()
    mock_voc_1 = MagicMock(id=1, survey_res_id=101, score=10, category="Delivery", keyword="fast")
    mock_voc_2 = MagicMock(id=2, survey_res_id=102, score=9, category="Delivery", keyword="quick")
    mock_voc_3 = MagicMock(id=3, survey_res_id=103, score=2, category="Support", keyword="slow")
    mock_voc_4 = MagicMock(id=4, survey_res_id=104, score=1, category="Support", keyword="rude")

    mock_driver_payload = {
        "analysis_type": "rating_vs_nps",
        "survey_id": 10,
        "start_date": None,
        "end_date": None,
        "nps_data": {"total_responses": 50, "promoters": 30, "passives": 15, "detractors": 5, "nps": 50.0},
        "average_performance": 3.8,
        "average_impact": 0.40,
        "quadrant_data": {},
        "quadrant_table": [
            {
                "driver": "Wait Time Rating",
                "avg_performance": 2.9,
                "performance_vs_avg": "Low",
                "correlation": 0.55,
                "impact_vs_avg": "High",
                "quadrant": "Priority Focus",
            },
            {
                "driver": "Staff Courtesy Rating",
                "avg_performance": 4.7,
                "performance_vs_avg": "High",
                "correlation": 0.60,
                "impact_vs_avg": "High",
                "quadrant": "Maintain / Strength",
            },
        ],
    }

    with patch("quadrant.service.get_survey", return_value=mock_survey), \
         patch("quadrant.service.get_voc_alerts", return_value=[mock_voc_1, mock_voc_2, mock_voc_3, mock_voc_4]), \
         patch("quadrant.service.get_linked_driver_questions", return_value=[MagicMock()]), \
         patch("quadrant.service.calculate_driver_quadrant", return_value=mock_driver_payload), \
         patch("quadrant.service.call_ai_completion") as mock_ai:
        mock_ai.side_effect = [
            (
                {
                    "overview": "Delivery lifts NPS while Support pulls it down.",
                    "key_focus_areas": [{"title": "Support", "quadrant": "Fix First", "description": "Prioritize support fixes."}],
                    "key_strengths": [{"title": "Delivery", "quadrant": "Protect", "description": "Maintain delivery speed."}],
                },
                "openai",
            ),
            (
                {
                    "overview": "Wait Time pulls loyalty down while Staff Courtesy stands out.",
                    "key_focus_areas": [{"title": "Wait Time Rating", "quadrant": "Priority Focus", "description": "Reduce customer wait times."}],
                    "key_strengths": [{"title": "Staff Courtesy Rating", "quadrant": "Maintain / Strength", "description": "Keep maintaining staff courtesy."}],
                },
                "openai",
            ),
        ]
        res = client.post("/api/quadrant", json={"client_id": 1, "survey_id": 10}, headers=VALID_HEADERS)
        assert res.status_code == 200
        body = res.json()
        assert body["success"] is True
        assert "ai_summary" not in body["data"]
        assert "ai_summary_theme" in body["data"]
        assert "ai_summary_driver" in body["data"]
        assert body["data"]["ai_summary_theme"]["key_focus_areas"][0]["title"] == "Support"
        assert body["data"]["ai_summary_theme"]["key_strengths"][0]["title"] == "Delivery"
        assert body["data"]["ai_summary_driver"]["key_focus_areas"][0]["title"] == "Wait Time Rating"
        assert body["data"]["ai_summary_driver"]["key_strengths"][0]["title"] == "Staff Courtesy Rating"

    # 5. Driver Quadrant AI summary prompt & fallback
    driver_result = {
        "analysis_type": "rating_vs_nps",
        "survey_id": 10,
        "client_id": 1,
        "segment": "driver_quadrant",
        "nps_data": {"total_responses": 50, "promoters": 30, "passives": 15, "detractors": 5, "nps": 50.0},
        "average_performance": 3.8,
        "average_impact": 0.40,
        "quadrant_table": [
            {
                "driver": "Wait Time Rating",
                "avg_performance": 2.9,
                "performance_vs_avg": "Low",
                "correlation": 0.55,
                "impact_vs_avg": "High",
                "strength": "Strong (+)",
                "p_value": 0.001,
                "significant": "Yes",
                "responses": 50,
                "quadrant": "Priority Focus",
            },
            {
                "driver": "Staff Courtesy Rating",
                "avg_performance": 4.7,
                "performance_vs_avg": "High",
                "correlation": 0.60,
                "impact_vs_avg": "High",
                "strength": "Strong (+)",
                "p_value": 0.0005,
                "significant": "Yes",
                "responses": 50,
                "quadrant": "Maintain / Strength",
            },
        ],
    }
    driver_prompt = build_quadrant_summary_prompt(driver_result)
    assert "DRIVER QUADRANT" in driver_prompt
    assert '"Wait Time Rating"' in driver_prompt
    assert "Priority Focus" in driver_prompt
    assert '"Staff Courtesy Rating"' in driver_prompt
    with patch("quadrant.service.call_ai_completion", return_value=(None, "unavailable")):
        driver_fallback = generate_quadrant_ai_summary(driver_result)
        assert "key_issues" not in driver_fallback
        assert driver_fallback["key_focus_areas"][0]["title"] == "Wait Time Rating"
        assert driver_fallback["key_focus_areas"][0]["quadrant"] == "Priority Focus"
        assert driver_fallback["key_strengths"][0]["title"] == "Staff Courtesy Rating"
        assert driver_fallback["key_strengths"][0]["quadrant"] == "Maintain / Strength"

    # 6. All-Neutral survey returns key_strengths=[] and overrides wrong LLM quadrant labels
    neutral_only_result = {
        "survey_id": 6,
        "client_id": 19,
        "segment": "theme_quadrant",
        "nps_data": {"total_responses": 2000, "promoters": 345, "passives": 358, "detractors": 1297, "nps": -47.6},
        "quadrant_table": [
            {"theme": "Documentation", "mentions": 231, "share_of_mentions": 11.55, "correlation": -0.01, "p_value": 0.511, "quadrant": "Neutral - No clear NPS link"},
            {"theme": "Pricing & Interest Rate", "mentions": 228, "share_of_mentions": 11.4, "correlation": -0.04, "p_value": 0.053, "quadrant": "Neutral - No clear NPS link"},
        ],
    }
    with patch("quadrant.service.call_ai_completion") as mock_ai:
        mock_ai.return_value = (
            {
                "overview": "NPS is -47.6 across 2000 responses; themes fall in the Neutral quadrant.",
                "key_focus_areas": [{"title": "Documentation", "quadrant": "Fix First", "description": "Monitor feedback for clarity issues."}],
                "key_strengths": [{"title": "Communication", "quadrant": "Protect", "description": "Should be stripped"}],
            },
            "openai",
        )
        neutral_summary = generate_quadrant_ai_summary(neutral_only_result)
        assert "key_issues" not in neutral_summary
        assert neutral_summary["key_focus_areas"][0]["quadrant"] == "Neutral"
        assert neutral_summary["key_strengths"] == []
        assert neutral_summary["key_strengths_message"] == "No clear key strengths identified for this period."

    # 7. Additional edge cases: Nurture -> key_strengths, Low Priority vs Insufficient Data, and similar theme names
    edge_theme_result = {
        "survey_id": 20,
        "client_id": 1,
        "segment": "theme_quadrant",
        "nps_data": {"total_responses": 100, "promoters": 55, "passives": 20, "detractors": 25, "nps": 30.0},
        "quadrant_table": [
            {"theme": "Support", "mentions": 10, "share_of_mentions": 10.0, "correlation": -0.35, "p_value": 0.01, "quadrant": "Emerging Detractor Risk - Watch"},
            {"theme": "Customer Support", "mentions": 30, "share_of_mentions": 30.0, "correlation": -0.45, "p_value": 0.001, "quadrant": "Major Detractor Driver - Fix First"},
            {"theme": "Onboarding Speed", "mentions": 12, "share_of_mentions": 12.0, "correlation": 0.32, "p_value": 0.01, "quadrant": "Niche Promoter Driver - Nurture"},
            {"theme": "Communication", "mentions": 8, "share_of_mentions": 8.0, "correlation": 0.05, "p_value": 0.60, "quadrant": "Neutral - No clear NPS link"},
        ],
    }
    with patch("quadrant.service.call_ai_completion") as mock_ai:
        mock_ai.return_value = (
            {
                "overview": "Onboarding Speed lifts NPS while Customer Support and Support pull it down.",
                "key_focus_areas": [
                    {"title": "Customer Support", "quadrant": "Watch", "description": "Improve resolution speed."},
                    {"title": "Support", "quadrant": "Fix First", "description": "Track emerging issues."},
                ],
                "key_strengths": [
                    {"title": "Onboarding Speed", "quadrant": "Protect", "description": "Keep improving onboarding."},
                    {"title": "Communication", "quadrant": "Nurture", "description": "Neutral item that must be rejected."},
                ],
            },
            "openai",
        )
        edge_summary = generate_quadrant_ai_summary(edge_theme_result)
        # Longest exact match wins: "Customer Support" -> Fix First, "Support" -> Watch
        assert edge_summary["key_focus_areas"][0]["title"] == "Customer Support"
        assert edge_summary["key_focus_areas"][0]["quadrant"] == "Fix First"
        assert edge_summary["key_focus_areas"][1]["title"] == "Support"
        assert edge_summary["key_focus_areas"][1]["quadrant"] == "Watch"
        # Nurture enters key_strengths with exact calculated "Nurture" quadrant, while Neutral "Communication" is dropped
        assert len(edge_summary["key_strengths"]) == 1
        assert edge_summary["key_strengths"][0]["title"] == "Onboarding Speed"
        assert edge_summary["key_strengths"][0]["quadrant"] == "Nurture"

    # Low Priority enters key_focus_areas, while Insufficient Data (even with low avg score) is excluded
    driver_edge_result = {
        "analysis_type": "rating_vs_nps",
        "survey_id": 21,
        "client_id": 1,
        "segment": "driver_quadrant",
        "nps_data": {"total_responses": 20, "promoters": 10, "passives": 5, "detractors": 5, "nps": 25.0},
        "quadrant_table": [
            {"driver": "Invoice Clarity", "avg_performance": 2.5, "performance_vs_avg": "Low", "impact_vs_avg": "Low", "correlation": 0.12, "quadrant": "Low Priority"},
            {"driver": "Beta Feature", "avg_performance": 2.0, "performance_vs_avg": "Low", "impact_vs_avg": "N/A", "correlation": None, "quadrant": "Insufficient Data"},
        ],
    }
    with patch("quadrant.service.call_ai_completion", return_value=(None, "unavailable")):
        driver_edge_summary = generate_quadrant_ai_summary(driver_edge_result)
        assert len(driver_edge_summary["key_focus_areas"]) == 1
        assert driver_edge_summary["key_focus_areas"][0]["title"] == "Invoice Clarity"
        assert driver_edge_summary["key_focus_areas"][0]["quadrant"] == "Low Priority"
        assert driver_edge_summary["key_strengths"] == []
        assert driver_edge_summary["key_strengths_message"] == "No clear key strengths identified for this period."

    # Generic uses evidence-based wording without speculative LLM claims
    generic_result = {
        "survey_id": 128,
        "client_id": 56,
        "segment": "theme_quadrant",
        "nps_data": {"total_responses": 483, "promoters": 0, "passives": 0, "detractors": 483, "nps": -100.0},
        "quadrant_table": [
            {"theme": "Generic", "mentions": 118, "share_of_mentions": 24.43, "correlation": -0.02, "p_value": 0.63, "quadrant": "Major Detractor Driver - Fix First"},
        ],
    }
    with patch("quadrant.service.call_ai_completion") as mock_ai:
        mock_ai.return_value = (
            {
                "overview": "Overall NPS is -100.0 across 483 responses.",
                "key_focus_areas": [{"title": "Generic", "quadrant": "Fix First", "description": "Speculative lacking clarity wording"}],
                "key_strengths": [],
            },
            "openai",
        )
        generic_summary = generate_quadrant_ai_summary(generic_result)
        assert generic_summary["key_focus_areas"][0]["description"] == (
            "Uncategorized feedback limits visibility into customer problems. "
            "Review and classify feedback more accurately."
        )

    # 8. Edge cases: no data at all, single data point (Insufficient Data), focus-only, and strength-only
    with patch("quadrant.service.get_survey", return_value=mock_survey), \
         patch("quadrant.service.get_voc_alerts", return_value=[]), \
         patch("quadrant.service.get_linked_driver_questions", return_value=[]), \
         patch("quadrant.service.call_ai_completion") as mock_ai:
        no_data_res = client.post("/api/quadrant", json={"client_id": 1, "survey_id": 10}, headers=VALID_HEADERS).json()
        assert no_data_res["data"]["ai_summary_theme"] == {
            "message": "No theme quadrant data available for the selected date range.",
            "key_focus_areas": [],
            "key_strengths": [],
        }
        assert no_data_res["data"]["ai_summary_driver"] == {
            "message": "No driver quadrant data available for the selected date range.",
            "key_focus_areas": [],
            "key_strengths": [],
        }
        mock_ai.assert_not_called()

    # Single data point -> Insufficient Data surfaced in key_focus_areas, empty key_strengths + genuine message
    single_voc = MagicMock(id=1, survey_res_id=201, score=2, category="Support", keyword="slow")
    with patch("quadrant.service.get_survey", return_value=mock_survey), \
         patch("quadrant.service.get_voc_alerts", return_value=[single_voc]), \
         patch("quadrant.service.get_linked_driver_questions", return_value=[]), \
         patch("quadrant.service.call_ai_completion", return_value=(None, "unavailable")):
        one_pt_res = client.post("/api/quadrant", json={"client_id": 1, "survey_id": 10}, headers=VALID_HEADERS).json()
        theme_sum = one_pt_res["data"]["ai_summary_theme"]
        assert "not enough data variety" in theme_sum["overview"].lower()
        assert len(theme_sum["key_focus_areas"]) == 1
        assert theme_sum["key_focus_areas"][0]["title"] == "Support"
        assert theme_sum["key_focus_areas"][0]["quadrant"] == "Insufficient Data"
        assert theme_sum["key_strengths"] == []
        assert theme_sum["key_strengths_message"] == "No clear key strengths identified for this period."

    # Strength-only (no focus areas, 1 strength) -> key_focus_areas=[] cleanly without duplicate message
    strength_only = {
        "segment": "driver_quadrant",
        "nps_data": {"total_responses": 100, "promoters": 80, "passives": 15, "detractors": 5, "nps": 75.0},
        "quadrant_table": [
            {"driver": "Issue Resolution Ease", "avg_performance": 4.6, "performance_vs_avg": "High", "impact_vs_avg": "High", "correlation": 0.55, "quadrant": "Maintain / Strength"},
        ],
    }
    with patch("quadrant.service.call_ai_completion", return_value=(None, "unavailable")):
        s_only_sum = generate_quadrant_ai_summary(strength_only)
        assert s_only_sum["key_focus_areas"] == []
        assert "key_focus_areas_message" not in s_only_sum
        assert len(s_only_sum["key_strengths"]) == 1
        assert "key_strengths_message" not in s_only_sum
