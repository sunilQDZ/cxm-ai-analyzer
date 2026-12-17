# How Snapshot, Sentiment Analysis & Trend Analysis Work

All 3 services follow the same simple process: the dashboard collects the survey summary numbers and sends them to our API, Python checks the data and calculates the required totals and percentages, and the AI writes clear, easy-to-read cards for the dashboard.

---

## 1. Snapshot

- **Where Input Comes From:** The dashboard (`DashboardSnapshot.php`) sends a request to `POST /api/dashboard/snapshot`.
- **What Input We Get:** We receive the date range and two customer groups (Promoter and Detractor) in one of two ways:
  - **Case A (NPS Survey with Follow-up Question Logic):** When the survey starts with an NPS question and has follow-up branching logic (`SurveyQuestionLogic`), the dashboard sends L1 (the main NPS question, Promoter/Detractor choice, and count) and L2 (the follow-up question triggered by that choice, selected answers, and count), while customer responses stays empty (null).
  - **Case B (No Follow-up Logic or Non-NPS Survey):** When there is no follow-up question logic or the first question is not NPS, L1 and L2 are null. Instead, customer responses sends the top positive category (under Promoter) and top negative category (under Detractor) with each category's name, total mentions, positive count, and negative count from VocAlert and MasterCategory.
- **How We Analyze:** In Case A, the AI looks at the Promoter/Detractor group, L1 and L2 answers, and response counts to explain what is making customers happy or unhappy. In Case B, the AI sticks strictly to those category mention, positive, and negative counts without guessing extra complaints.
- **Output We Give:** A list of Driver cards, where each card includes a title, sentiment type (promoter, detractor, positive, negative, or neutral), description, and a clear action recommendation.

---

## 2. Sentiment Analysis

- **Where Input Comes From:** The dashboard (`SentimentAnalysis.php`) sends a request to `POST /api/dashboard/sentiment-analysis`.
- **What Input We Get:** We receive the date range along with the top positive category and top negative category from VocAlert and MasterCategory (each with its name, total mentions, positive count, and negative count).
- **How We Analyze:** Because the dashboard sends only the top positive and top negative categories (without whole-survey totals), Python calculates the combined mentions, positive count, negative count, and exact percentages across those provided categories (avoiding double-counting if both point to the same category). Using these exact numbers and category names, the AI writes positive takeaways and problem warnings strictly for those highlighted categories.
- **Output We Give:** Key Insights (1 to 3 cards showing what customers like) and Key Alerts (1 to 3 cards showing what needs attention), each with a title and description.

---

## 3. Trend Analysis

- **Where Input Comes From:** The dashboard (`TrendAnalysis.php`) sends a request to `POST /api/dashboard/trend-analysis`.
- **What Input We Get:** We receive data for two months (Month 1 and Month 2), where each month includes its name along with its top positive category and top negative category counts from VocAlert and MasterCategory.
- **How We Analyze:** Python compares Month 1 and Month 2 to calculate the exact increase or decrease and percentage change for both the positive and negative categories. Using these exact shifts, the AI writes insights and alerts for both months, and Python organizes the final cards under each month's name.
- **Output We Give:** Month-wise cards grouped under Month 1 and Month 2, where each card includes its segment (Key Insight or Key Alert), title, and description.

---

## Quick Overview

| Service | Input Sent by Dashboard | What Python & AI Do | Output Returned |
| :--- | :--- | :--- | :--- |
| **Snapshot** | Promoter & Detractor groups with L1/L2 questions & counts (Case A), or top category counts (Case B) | Uses L1/L2 answers & counts (Case A), or strictly category positive vs. negative counts (Case B) | Driver cards (title, sentiment type, description, recommendation) |
| **Sentiment Analysis** | Date range + top positive and negative category counts | Python calculates total mentions, positive/negative counts, and exact percentages; AI writes summaries | Key Insights (positive drivers) and Key Alerts (problem areas) |
| **Trend Analysis** | Month 1 and Month 2 top positive/negative category counts | Python calculates count changes and `%` shifts between months; AI writes summaries grouped by month | Month-wise Key Insights and Key Alerts for Month 1 and Month 2 |
