from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app import app
from config import API_TOKEN

client = TestClient(app)
VALID_HEADERS = {"x-api-key": API_TOKEN}
INVALID_HEADERS = {"x-api-key": "invalid-token-123"}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_type" in data
    assert "ollama_available" in data
    assert "database_connected" in data
    assert data["version"] == "1.0.0"


def test_generate_unauthorized():
    payload = {
        "data": [
            {"id": "1", "client_id": 1, "survey_id": 10, "comments": "Good service"}
        ]
    }
    # No header
    res1 = client.post("/generate", json=payload)
    assert res1.status_code == 401

    # Invalid header
    res2 = client.post("/generate", json=payload, headers=INVALID_HEADERS)
    assert res2.status_code == 401


def test_generate_empty_payload():
    response = client.post("/generate", json={"data": []}, headers=VALID_HEADERS)
    assert response.status_code == 400
    assert "data list must not be empty" in response.json()["detail"]


@patch("routes.generate_insight")
def test_generate_single_comment_success(mock_insight):
    item = {
        "id": "c-101",
        "comments": "The delivery was fast and smooth.",
        "is_gibberish": 0,
        "category": "Delivery",
        "sub_category": "Delivery Time",
        "sentiment": "Positive",
        "emotion": "Happy",
        "priority": "Low",
        "keywords": "delivery, fast, smooth",
        "observation": "Customer expressed satisfaction with fast delivery.",
        "recommendations": "Maintain current logistics speed."
    }
    mock_insight.return_value = {
        "english": item
    }

    payload = {
        "data": [
            {"id": "c-101", "client_id": 1, "survey_id": 10, "comments": "The delivery was fast and smooth.", "language": "en"}
        ]
    }
    response = client.post("/generate", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert "data" in res_data
    assert len(res_data["data"]) == 1
    assert "english" in res_data["data"][0]
    assert res_data["data"][0]["english"]["category"] == "Delivery"
    assert res_data["data"][0]["english"]["sentiment"] == "Positive"


@patch("routes.process_batch_insights")
def test_generate_batch_comments_success(mock_batch):
    batch_items = [
        {
            "english": {
                "id": "c-101",
                "comments": "Great app",
                "is_gibberish": 0,
                "category": "App Experience",
                "sub_category": "UI",
                "sentiment": "Positive",
                "emotion": "Delighted",
                "priority": "Low",
                "keywords": "great, app",
                "observation": "User liked the app.",
                "recommendations": "Keep UI clean."
            }
        },
        {
            "english": {
                "id": "c-102",
                "comments": "Payment failed twice",
                "is_gibberish": 0,
                "category": "Billing",
                "sub_category": "Payment Gateway",
                "sentiment": "Negative",
                "emotion": "Frustrated",
                "priority": "High",
                "keywords": "payment, failed",
                "observation": "Payment processing error.",
                "recommendations": "Check payment gateway."
            }
        }
    ]
    mock_batch.return_value = batch_items

    payload = {
        "data": [
            {"id": "c-101", "client_id": 1, "survey_id": 10, "comments": "Great app", "language": "en"},
            {"id": "c-102", "client_id": 1, "survey_id": 10, "comments": "Payment failed twice", "language": "en"}
        ]
    }
    response = client.post("/generate", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert "data" in res_data
    assert len(res_data["data"]) == 2
    assert res_data["data"][1]["english"]["priority"] == "High"




def test_logs_endpoints():
    # Test GET /logs unauthorized
    res1 = client.get("/logs")
    assert res1.status_code == 401

    # Test GET /logs authorized
    res2 = client.get("/logs", headers=VALID_HEADERS)
    assert res2.status_code == 200

    # Test DELETE /logs authorized
    res3 = client.delete("/logs", headers=VALID_HEADERS)
    assert res3.status_code == 200


def test_clear_cache_endpoint():
    # Test POST /clear-cache unauthorized
    res1 = client.post("/clear-cache")
    assert res1.status_code == 401

    # Test POST /clear-cache authorized
    res2 = client.post("/clear-cache", headers=VALID_HEADERS)
    assert res2.status_code == 200
    data = res2.json()
    assert data["status"] == "ok"
    assert "message" in data


def test_dashboard_analyze_unauthorized():
    payload = {
        "dashboard_type": "snapshot",
        "category": "Overall Experience",
        "data": {"customer_responses": ["Good service"]}
    }
    response = client.post("/api/dashboard/snapshot", json=payload)
    assert response.status_code == 401


def test_dashboard_analyze_insufficient_data():
    payload = {
        "dashboard_type": "snapshot",
        "category": "Overall Experience",
        "data": {}
    }
    response = client.post("/api/dashboard/snapshot", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "no_data"
    assert "No survey feedback" in res_data["message"]


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_analyze_snapshot_success(mock_ai):
    mock_ai.return_value = (
        {
            "drivers": [
                {
                    "title": "Fast Customer Support",
                    "sentiment_type": "positive",
                    "description": "Agents respond within 2 minutes.",
                    "recommendation": "Maintain support staffing."
                }
            ]
        },
        "openai"
    )

    payload = {
        "dashboard_type": "snapshot",
        "category": "Support",
        "data": {
            "customer_responses": ["Support was very fast and helpful."]
        }
    }
    response = client.post("/api/dashboard/snapshot", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "snapshot"
    assert res_data["category"] == "Support"
    assert "drivers" in res_data["analysis"]
    assert res_data["analysis"]["drivers"][0]["title"] == "Fast Customer Support"


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_analyze_sentiment_success(mock_ai):
    mock_ai.return_value = (
        {
            "key_insights": [
                {
                    "title": "Strong Customer Experience Drivers",
                    "description": "High customer satisfaction in delivery."
                }
            ],
            "key_alerts": [
                {
                    "title": "App Performance Opportunity",
                    "description": "Increasing negative feedback around app performance."
                }
            ]
        },
        "openai"
    )

    payload = {
        "dashboard_type": "sentiment_analysis",
        "data": {
            "positive_category": {
                "name": "Fast Processing",
                "mentions": 300,
                "positive": 250,
                "negative": 50
            },
            "negative_category": {
                "name": "Waiting Time",
                "mentions": 150,
                "positive": 20,
                "negative": 130
            }
        }
    }
    response = client.post("/api/dashboard/sentiment-analysis", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "sentiment_analysis"
    assert "key_insights" in res_data["analysis"]
    assert "key_alerts" in res_data["analysis"]
    assert res_data["analysis"]["key_insights"][0]["title"] == "Strong Customer Experience Drivers"


def test_generate_edge_case_missing_optional_fields():
    # Item without client_id, survey_id, and with numeric id
    payload = {
        "data": [
            {"id": 999, "comments": "The representative was extremely polite and helpful."}
        ]
    }
    response = client.post("/generate", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert "data" in res_data
    assert len(res_data["data"]) == 1
    assert "english" in res_data["data"][0]
    assert res_data["data"][0]["english"]["id"] == "999"
    assert res_data["data"][0]["english"]["sentiment"] in ["Positive", "Neutral", "Negative"]


def test_generate_mixed_client_and_survey_ids():
    payload = {
        "data": [
            {"id": "item-1", "client_id": 101, "survey_id": 5, "comments": "App crashed when submitting payment."},
            {"id": "item-2", "client_id": 202, "survey_id": 12, "comments": "Quick response from customer care team."},
            {"id": "item-3", "client_id": "303", "survey_id": "99", "comments": "Good overall experience."}
        ]
    }
    response = client.post("/generate", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert "data" in res_data
    assert len(res_data["data"]) == 3
    assert res_data["data"][0]["english"]["id"] == "item-1"
    assert res_data["data"][1]["english"]["id"] == "item-2"
    assert res_data["data"][2]["english"]["id"] == "item-3"


def test_generate_gibberish_and_valid_mixed_batch():
    payload = {
        "data": [
            {"id": "g-1", "client_id": 1, "survey_id": 1, "comments": "asdfghjkl zxcvbnm"},
            {"id": "v-1", "client_id": 1, "survey_id": 1, "comments": "Great service and fast delivery time."}
        ]
    }
    response = client.post("/generate", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert "data" in res_data
    assert len(res_data["data"]) == 2
    assert res_data["data"][0]["english"]["is_gibberish"] == 1
    assert res_data["data"][0]["english"]["category"] == "Generic"
    assert res_data["data"][1]["english"]["is_gibberish"] == 0




@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_snapshot_dedicated_endpoint(mock_ai):
    mock_ai.return_value = (
        {
            "drivers": [
                {
                    "title": "Fast Processing",
                    "sentiment_type": "promoter",
                    "description": "Application approval was fast.",
                    "recommendation": "Maintain processing speeds."
                }
            ]
        },
        "openai"
    )

    payload = {
        "survey_id": 69,
        "client_id": 1,
        "start_date": "2026-09-01",
        "end_date": "2026-09-18",
        "data": {
            "segment": "promoter",
            "l1": {"question": "What did you like most?", "selected_option": "Quick Service", "count": 245},
            "l2": {"question": "What did you like about Quick Service?", "selected_option": "Fast Processing", "count": 190},
            "customer_responses": ["Application was processed very quickly"]
        }
    }
    response = client.post("/api/dashboard/snapshot", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "snapshot"
    assert len(res_data["analysis"]["drivers"]) == 1


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_sentiment_dedicated_endpoint(mock_ai):
    mock_ai.return_value = (
        {
            "key_insights": [
                {
                    "title": "Strong Customer Experience Drivers",
                    "description": "Service speed and staff support are highly praised across touchpoints."
                }
            ],
            "key_alerts": [
                {
                    "title": "Opportunity in Peak Hour Staffing",
                    "description": "Staff availability during peak hours requires operational attention."
                }
            ]
        },
        "openai"
    )

    payload = {
        "survey_id": 69,
        "client_id": 1,
        "dashboard_type": "sentiment_analysis",
        "data": {
            "positive_category": {
                "name": "Fast Processing",
                "mentions": 300,
                "positive": 250,
                "negative": 50
            },
            "negative_category": {
                "name": "Waiting Time",
                "mentions": 150,
                "positive": 20,
                "negative": 130
            }
        }
    }
    response = client.post("/api/dashboard/sentiment-analysis", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "sentiment_analysis"
    assert len(res_data["analysis"]["key_insights"]) == 1
    assert "title" in res_data["analysis"]["key_insights"][0]
    assert "description" in res_data["analysis"]["key_insights"][0]


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_trend_dedicated_endpoint(mock_ai):
    mock_ai.return_value = (
        {
            "key_insights": [
                {
                    "title": "Positive Trajectory Shift",
                    "description": "Positive sentiment increased by 15% from August to September."
                }
            ],
            "key_alerts": [
                {
                    "title": "Steady Waiting Time Negative Mentions",
                    "description": "Negative mentions regarding waiting time remained steady."
                }
            ]
        },
        "openai"
    )

    payload = {
        "survey_id": 69,
        "client_id": 1,
        "dashboard_type": "trend_analysis",
        "month_1": {
            "month": "August",
            "data": {
                "positive_category": {"name": "Fast Processing", "mentions": 250, "positive": 200, "negative": 50},
                "negative_category": {"name": "Waiting Time", "mentions": 180, "positive": 30, "negative": 150}
            }
        },
        "month_2": {
            "month": "September",
            "data": {
                "positive_category": {"name": "Fast Processing", "mentions": 300, "positive": 250, "negative": 50},
                "negative_category": {"name": "Waiting Time", "mentions": 150, "positive": 20, "negative": 130}
            }
        }
    }
    response = client.post("/api/dashboard/trend-analysis", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert "months" in res_data["analysis"]
    assert isinstance(res_data["analysis"]["months"]["August"], list)
    assert isinstance(res_data["analysis"]["months"]["September"], list)
    assert res_data["dashboard_type"] == "trend_analysis"


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_snapshot_multi_segment_payload(mock_ai):
    mock_ai.return_value = (
        {
            "drivers": [
                {
                    "title": "Fast Processing Speed",
                    "sentiment_type": "promoter",
                    "description": "Customers praise rapid turn-around.",
                    "recommendation": "Maintain processing speed."
                },
                {
                    "title": "Customer Service Unresponsiveness",
                    "sentiment_type": "detractor",
                    "description": "Detractors complain about unanswered tickets.",
                    "recommendation": "Establish SLA thresholds."
                }
            ]
        },
        "openai"
    )

    # Multi-segment payload sending BOTH promoter and detractor in the same API request
    payload = {
        "survey_id": 69,
        "client_id": 1,
        "dashboard_type": "snapshot",
        "start_date": "2026-09-01",
        "end_date": "2026-09-18",
        "data": [
            {
                "segment": "promoter",
                "l1": {"question": "What did you like most?", "selected_option": "Quick Service", "count": 245},
                "l2": {"question": "What did you like about Quick Service?", "selected_option": "Fast Processing", "count": 190},
                "customer_responses": ["Application was processed very quickly"]
            },
            {
                "segment": "detractor",
                "l1": {"question": "What needs improvement?", "selected_option": "Customer Support", "count": 120},
                "l2": {"question": "What went wrong with Support?", "selected_option": "Slow Response", "count": 85},
                "customer_responses": ["No response for 3 days after raising ticket"]
            }
        ]
    }
    response = client.post("/api/dashboard/snapshot", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "snapshot"
    drivers = res_data["analysis"]["drivers"]
    assert len(drivers) == 2
    assert drivers[0]["sentiment_type"] == "promoter"
    assert drivers[1]["sentiment_type"] == "detractor"




@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_snapshot_mode_1_l1_l2(mock_ai):
    mock_ai.return_value = (
        {
            "drivers": [
                {
                    "title": "Efficient Application Process",
                    "sentiment_type": "promoter",
                    "description": "Promoters highlighted the smooth and efficient application process.",
                    "recommendation": "Maintain and enhance the streamlined application process."
                },
                {
                    "title": "Lengthy Loan Approval Timelines",
                    "sentiment_type": "detractor",
                    "description": "Detractors expressed frustration over lengthy loan approval timelines.",
                    "recommendation": "Optimize the loan approval process to reduce timelines."
                }
            ]
        },
        "openai"
    )

    payload = {
        "data": [
            {
                "l1": {
                    "count": 884,
                    "question": "Basis your loan disbursement experience how likely are you to recommend Aavas Financiers to friends and family on a scale of 0-10",
                    "selected_option": "Promoter(9-10)"
                },
                "l2": {
                    "count": 883,
                    "question": "We are happy for your experience. Please share the reason for your rating",
                    "selected_option": "Inquiry Experience, Application process, Form filling and Documentation"
                },
                "segment": "promoter",
                "customer_responses": None
            },
            {
                "l1": {
                    "count": 3230,
                    "question": "Basis your loan disbursement experience how likely are you to recommend Aavas Financiers to friends and family on a scale of 0-10",
                    "selected_option": "Detractor(0-6)"
                },
                "l2": {
                    "count": 3229,
                    "question": "We are sorry about your experience. Please share the reason for your rating",
                    "selected_option": "Inquiry Experience, Application process, Form filling and Documentation"
                },
                "segment": "detractor",
                "customer_responses": None
            }
        ],
        "start_date": "2023-01-01",
        "end_date": "2026-09-30",
        "client_id": 18,
        "survey_id": 8,
        "dashboard_type": "snapshot"
    }

    response = client.post("/api/dashboard/snapshot", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "snapshot"
    assert "Promoter(9-10)" in res_data["category"]
    assert len(res_data["analysis"]["drivers"]) == 2
    assert res_data["analysis"]["drivers"][0]["sentiment_type"] == "promoter"
    assert res_data["analysis"]["drivers"][1]["sentiment_type"] == "detractor"


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_snapshot_mode_2_customer_response_category(mock_ai):
    mock_ai.return_value = (
        {
            "drivers": [
                {
                    "title": "Delivery Experience",
                    "sentiment_type": "negative",
                    "description": "Delivery Experience received 11 mentions, of which 10 were negative and 1 was positive, indicating predominantly negative customer sentiment.",
                    "recommendation": "Investigate key factors contributing to negative sentiment around Delivery Experience."
                },
                {
                    "title": "Billing & Charges",
                    "sentiment_type": "negative",
                    "description": "Billing & Charges received 2 mentions, all of which were negative, indicating a consistently negative sentiment for this category.",
                    "recommendation": "Review the billing and charges experience to improve transparency."
                }
            ]
        },
        "openai"
    )

    payload = {
        "data": [
            {
                "l1": None,
                "l2": None,
                "segment": "promoter",
                "customer_responses": {
                    "category": "Delivery Experience",
                    "mentions": 11,
                    "negative": 10,
                    "positive": 1
                }
            },
            {
                "l1": None,
                "l2": None,
                "segment": "detractor",
                "customer_responses": {
                    "category": "Billing & Charges",
                    "mentions": 2,
                    "negative": 2,
                    "positive": 0
                }
            }
        ],
        "start_date": "2020-01-01",
        "end_date": "2026-09-30",
        "client_id": 19,
        "survey_id": 37,
        "dashboard_type": "snapshot"
    }

    response = client.post("/api/dashboard/snapshot", json=payload, headers=VALID_HEADERS)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["dashboard_type"] == "snapshot"
    assert res_data["category"] == "Overall Experience"
    drivers = res_data["analysis"]["drivers"]
    assert len(drivers) == 2
    assert drivers[0]["title"] == "Delivery Experience"
    assert drivers[0]["sentiment_type"] == "negative"
    assert drivers[1]["title"] == "Billing & Charges"
    assert drivers[1]["sentiment_type"] == "negative"


@patch("services.dashboard_analysis.call_ai_completion")
def test_dashboard_laravel_aligned_payloads(mock_ai):
    # 1. Snapshot Case B with "name" field + all 0 counts returns status="no_data" and drivers=[] without calling AI
    na_payload = {
        "survey_id": 38,
        "client_id": 19,
        "dashboard_type": "snapshot",
        "start_date": "2026-12-01",
        "end_date": "2026-12-31",
        "data": [
            {"segment": "promoter", "l1": None, "l2": None, "customer_responses": {"name": "N/A", "mentions": 0, "positive": 0, "negative": 0}},
            {"segment": "detractor", "l1": None, "l2": None, "customer_responses": {"name": "N/A", "mentions": 0, "positive": 0, "negative": 0}},
        ],
    }
    na_res = client.post("/api/dashboard/snapshot", json=na_payload, headers=VALID_HEADERS)
    assert na_res.status_code == 200
    na_json = na_res.json()
    assert na_json["status"] == "no_data"
    assert na_json["message"] == "No survey feedback or issue classification data available for the selected date range."
    assert na_json["analysis"] == {"drivers": []}
    mock_ai.assert_not_called()

    # 2. Trend Analysis with different negative categories in month_1 vs month_2
    mock_ai.return_value = (
        {
            "key_insights": [
                {"month": "November", "title": "Pricing Baseline", "description": "14 positive mentions."},
                {"month": "December", "title": "Pricing Growth", "description": "20 positive mentions."},
            ],
            "key_alerts": [
                {"month": "November", "title": "Delivery Friction", "description": "8 negative mentions in Delivery."},
                {"month": "December", "title": "Support Friction", "description": "11 negative mentions in Support."},
            ],
        },
        "openai",
    )
    trend_payload = {
        "survey_id": 12,
        "client_id": 5,
        "dashboard_type": "trend_analysis",
        "month_1": {
            "month": "November",
            "data": {
                "positive_category": {"name": "Pricing", "mentions": 18, "positive": 14, "negative": 2},
                "negative_category": {"name": "Delivery", "mentions": 10, "positive": 1, "negative": 8},
            },
        },
        "month_2": {
            "month": "December",
            "data": {
                "positive_category": {"name": "Pricing", "mentions": 25, "positive": 20, "negative": 2},
                "negative_category": {"name": "Support", "mentions": 15, "positive": 1, "negative": 11},
            },
        },
    }
    trend_res = client.post("/api/dashboard/trend-analysis", json=trend_payload, headers=VALID_HEADERS)
    assert trend_res.status_code == 200
    trend_data = trend_res.json()
    assert trend_data["status"] == "ok"
    assert trend_data["category"] == "Pricing & Delivery / Support"
    assert len(trend_data["analysis"]["months"]["November"]) == 2
    assert len(trend_data["analysis"]["months"]["December"]) == 2
    called_prompt = mock_ai.call_args[0][0]
    assert 'November ("Delivery")' in called_prompt
    assert 'December ("Support")' in called_prompt

    # 3. Sentiment Analysis when positive_category and negative_category are the same fallback category
    mock_ai.return_value = (
        {
            "key_insights": [{"title": "Pricing Strengths", "description": "20 positive mentions."}],
            "key_alerts": [{"title": "Pricing Friction", "description": "2 negative mentions."}],
        },
        "openai",
    )
    same_cat_payload = {
        "survey_id": 12,
        "client_id": 5,
        "dashboard_type": "sentiment_analysis",
        "start_date": "2026-12-01",
        "end_date": "2026-12-31",
        "data": {
            "positive_category": {"name": "Pricing", "mentions": 25, "positive": 20, "negative": 2},
            "negative_category": {"name": "Pricing", "mentions": 25, "positive": 20, "negative": 2},
        },
    }
    sent_res = client.post("/api/dashboard/sentiment-analysis", json=same_cat_payload, headers=VALID_HEADERS)
    assert sent_res.status_code == 200
    sent_data = sent_res.json()
    assert sent_data["category"] == "Pricing"
    sent_prompt = mock_ai.call_args[0][0]
    assert "Combined Mentions (Provided Categories): 25" in sent_prompt
    assert "Combined Positive Mentions (Provided Categories): 20 (80.0%)" in sent_prompt
    assert "Combined Negative Mentions (Provided Categories): 2 (8.0%)" in sent_prompt

    # 4. Trend Analysis all-zero counts return status="no_data" with empty month arrays without calling AI
    mock_ai.reset_mock()
    trend_empty_payload = {
        "survey_id": 38,
        "client_id": 19,
        "dashboard_type": "trend_analysis",
        "month_1": {
            "month": "October 2024",
            "data": {
                "positive_category": {"name": "N/A", "mentions": 0, "positive": 0, "negative": 0},
                "negative_category": {"name": "N/A", "mentions": 0, "positive": 0, "negative": 0},
            },
        },
        "month_2": {
            "month": "November 2024",
            "data": {
                "positive_category": {"name": "N/A", "mentions": 0, "positive": 0, "negative": 0},
                "negative_category": {"name": "N/A", "mentions": 0, "positive": 0, "negative": 0},
            },
        },
    }
    trend_empty_res = client.post("/api/dashboard/trend-analysis", json=trend_empty_payload, headers=VALID_HEADERS)
    assert trend_empty_res.status_code == 200
    trend_empty_json = trend_empty_res.json()
    assert trend_empty_json["status"] == "no_data"
    assert trend_empty_json["message"] == "No monthly comparison data available for the selected months."
    assert trend_empty_json["analysis"] == {"months": {"October 2024": [], "November 2024": []}}
    mock_ai.assert_not_called()

    mock_ai.return_value = (None, "unavailable")
    trend_unavail_res = client.post("/api/dashboard/trend-analysis", json=trend_payload, headers=VALID_HEADERS)
    assert trend_unavail_res.status_code == 200
    trend_unavail_json = trend_unavail_res.json()
    assert trend_unavail_json["status"] == "service_unavailable"
    assert "months" in trend_unavail_json["analysis"]
    assert len(trend_unavail_json["analysis"]["months"]["December"]) == 2
    assert trend_unavail_json["analysis"]["months"]["December"][0]["segment"] == "key_insight"
    assert trend_unavail_json["analysis"]["months"]["December"][1]["segment"] == "key_alert"

    # 5. Sentiment Analysis all-zero counts return status="no_data" with empty key_insights=[] and key_alerts=[]
    mock_ai.reset_mock()
    sent_zero_payload = {
        "survey_id": 179,
        "client_id": 18,
        "dashboard_type": "sentiment_analysis",
        "start_date": "2026-12-01",
        "end_date": "2026-12-31",
        "data": {
            "negative_category": {"name": "N/A", "mentions": 0, "negative": 0, "positive": 0},
            "positive_category": {"name": "N/A", "mentions": 0, "negative": 0, "positive": 0},
        },
    }
    sent_zero_res = client.post("/api/dashboard/sentiment-analysis", json=sent_zero_payload, headers=VALID_HEADERS)
    assert sent_zero_res.status_code == 200
    sent_zero_json = sent_zero_res.json()
    assert sent_zero_json["status"] == "no_data"
    assert sent_zero_json["message"] == "No customer feedback or sentiment data available for the selected date range."
    assert sent_zero_json["analysis"] == {"key_insights": [], "key_alerts": []}
    mock_ai.assert_not_called()

    # 6. Sentiment Analysis with 0 positive mentions filters out stray key_insights
    mock_ai.return_value = (
        {
            "key_insights": [{"title": "Solid N/A", "description": "Fake positive."}],
            "key_alerts": [{"title": "Checkout Friction", "description": "5 negative mentions."}],
        },
        "openai",
    )
    sent_neg_only_payload = {
        "survey_id": 179,
        "client_id": 18,
        "dashboard_type": "sentiment_analysis",
        "start_date": "2026-12-01",
        "end_date": "2026-12-31",
        "data": {
            "positive_category": {"name": "N/A", "mentions": 0, "negative": 0, "positive": 0},
            "negative_category": {"name": "Checkout Experience", "mentions": 5, "negative": 5, "positive": 0},
        },
    }
    sent_neg_res = client.post("/api/dashboard/sentiment-analysis", json=sent_neg_only_payload, headers=VALID_HEADERS)
    assert sent_neg_res.status_code == 200
    sent_neg_json = sent_neg_res.json()
    assert sent_neg_json["analysis"]["key_insights"] == []
    assert len(sent_neg_json["analysis"]["key_alerts"]) == 1

    # 7. Trend Analysis partial data: November negative only, positive N/A -> strips fake N/A key_insight
    # Also verifies omitted "month" routes correctly to November 2026 when December 2026 has 0 negative data
    mock_ai.return_value = (
        {
            "key_insights": [{"month": "November 2026", "title": "Solid Baseline in N/A", "description": "0 positive mentions."}],
            "key_alerts": [{"title": "Initial Checkout Experience Bottlenecks", "description": "1 negative mention."}],
        },
        "openai",
    )
    trend_partial_payload = {
        "survey_id": 179,
        "client_id": 18,
        "dashboard_type": "trend_analysis",
        "month_1": {
            "month": "November 2026",
            "data": {
                "negative_category": {"name": "Checkout Experience", "mentions": 1, "negative": 1, "positive": 0},
                "positive_category": {"name": "N/A", "mentions": 0, "negative": 0, "positive": 0},
            },
        },
        "month_2": {
            "month": "December 2026",
            "data": {
                "negative_category": {"name": "N/A", "mentions": 0, "negative": 0, "positive": 0},
                "positive_category": {"name": "N/A", "mentions": 0, "negative": 0, "positive": 0},
            },
        },
    }
    trend_partial_res = client.post("/api/dashboard/trend-analysis", json=trend_partial_payload, headers=VALID_HEADERS)
    assert trend_partial_res.status_code == 200
    trend_partial_json = trend_partial_res.json()
    assert trend_partial_json["status"] == "ok"
    assert trend_partial_json["category"] == "Checkout Experience"
    nov_items = trend_partial_json["analysis"]["months"]["November 2026"]
    assert len(nov_items) == 1
    assert nov_items[0]["segment"] == "key_alert"
    assert nov_items[0]["title"] == "Initial Checkout Experience Bottlenecks"
    assert trend_partial_json["analysis"]["months"]["December 2026"] == []
    partial_prompt = mock_ai.call_args[0][0]
    assert '"key_insights": []' in partial_prompt
    assert "Solid Baseline in N/A" not in partial_prompt





