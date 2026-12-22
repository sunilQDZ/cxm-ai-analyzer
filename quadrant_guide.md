# How Quadrant Analysis Works (Easy Guide)

Quadrant Analysis (`POST /api/quadrant`) finds **which customer topics or rating questions affect your NPS score the most**, so your team knows what to fix first and what to protect. Unlike the Dashboard AI endpoints, it uses **pure math and statistics on database records** (no AI/LLM).

---

## Input We Receive

The caller sends a `POST` request to `/api/quadrant` (with `x-api-key`) containing:
- **Client & Survey IDs** (`client_id`, `survey_id`)
- **Date Filter** (optional `start_date` and `end_date`, or `month` and `year`)
- **Segment Type:** either **Theme Quadrant** (default) or **Driver Quadrant**

First, Python checks that the survey exists for that client in MySQL and resolves the date range. Then it runs one of two modes:

---

## 1. Theme Quadrant (Default — Feedback Categories vs. NPS)

- **Where Data Comes From:** Reads customer feedback records from `voc_alerts` for that survey and date range (each record includes the tagged category and the customer's NPS score).
- **How We Process It:**
  1. Counts how many times each category was mentioned and calculates its share of total mentions (`%`).
  2. Checks each customer response (`0–10` NPS score) against whether each category was mentioned (`1` or `0`).
  3. Calculates **Pearson correlation** between each category and NPS to see whether mentioning that topic pushes NPS **up** (`+`) or **down** (`-`), and whether the link is statistically meaningful (`p_value < 0.05`, requiring at least 3 responses with variation).
  4. Places each category into an action quadrant:
     - **Major Detractor Driver - Fix First:** Negative impact on NPS and high share (`15%+` of mentions).
     - **Emerging Detractor Risk - Watch:** Negative impact on NPS and statistically significant.
     - **Major Promoter Driver - Protect:** Positive impact on NPS and high share (`15%+` of mentions).
     - **Niche Promoter Driver - Nurture:** Positive impact on NPS and statistically significant.
     - **Neutral - No clear NPS link** (or **Insufficient Data** if there is not enough variation).

---

## 2. Driver Quadrant (Rating Questions vs. NPS)

- **Where Data Comes From:** Looks up the survey's main **NPS question** and **rating questions** (`rating`, `ces`, `csat`) in `questions`, then reads customer answers from the survey's response table (`survey_responses_{id}` or `survey_responses_nr_{id}`).
- **How We Process It:**
  1. Pairs each customer's rating score on a question with their NPS score.
  2. Calculates each question's **average performance score** and its **Pearson correlation (impact)** on NPS.
  3. Compares each question against the overall **average performance** and **average impact** to place it into one of four quadrants:
     - **Priority Focus:** Low score, High impact on NPS *(fix immediately)*.
     - **Maintain / Strength:** High score, High impact on NPS *(keep doing well)*.
     - **Monitor / Possible Overinvest:** High score, Low impact on NPS.
     - **Low Priority:** Low score, Low impact on NPS *(or **Insufficient Data** if correlation cannot be computed)*.

---

## Output We Give

Both modes return a JSON response with:
- **Overall NPS Summary:** Total responses, counts of Promoters (`9–10`), Passives (`7–8`), Detractors (`0–6`), and overall NPS score.
- **Quadrant Results (`quadrant_data` & `quadrant_table`):** For every category or rating question, its mention share or average score, correlation strength and significance, and its final quadrant label.
- **AI Summaries (`ai_summary_theme` & `ai_summary_driver`):** Returns two separate summaries generated for the survey and date range — `ai_summary_theme` (from `voc_alerts` themes) and `ai_summary_driver` (from linked rating/CSAT/CES driver questions). Each contains `overview`, **Key Focus Areas** (`Fix First`/`Watch`/`Priority Focus`/`Low Priority`), and **Key Strengths** (`Protect`/`Nurture`/`Maintain / Strength`), with each item carrying its `title`, `quadrant`, and actionable `description`. When `key_strengths` has no qualifying items, it keeps `[]` and adds `key_strengths_message`. If theme or driver data is unavailable, that summary returns `"No theme quadrant data available for the selected date range."` or `"No driver quadrant data available for the selected date range."` with empty lists.

---

## Quick Overview

| Mode | Where Data Comes From | Basis of Calculation | Output Quadrants |
| :--- | :--- | :--- | :--- |
| **Theme Quadrant** | `voc_alerts` (tagged VOC categories + NPS score) | Mention share (`%`) + correlation with NPS | Fix First, Watch, Protect, Nurture, Neutral |
| **Driver Quadrant** | `questions` + `survey_responses` table (rating/CSAT/CES scores + NPS score) | Average rating score vs. correlation (impact) on NPS | Priority Focus, Maintain / Strength, Monitor, Low Priority |
