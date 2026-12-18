# Routing benchmark results (InsightRAG Routing Benchmark v1, 50 questions)

Run at 2026-12-18T15:54:53+00:00. A route is correct when it can answer the question (`acceptable_routes`); strict accuracy requires the single `expected_route`.

| Strategy | Accuracy | Strict accuracy | LLM calls |
|---|---|---|---|
| Rules only (current default) | 74.00% (37/50) | 74.00% | 0 |

## By category

| Category | n | Rules only (current default) |
|---|---|---|
| doc_explicit | 5 | 5/5 |
| doc_implicit | 12 | 12/12 |
| sql_explicit | 7 | 6/7 |
| sql_implicit | 12 | 3/12 |
| hybrid_explicit | 4 | 4/4 |
| hybrid_implicit | 3 | 0/3 |
| both_sources | 4 | 4/4 |
| out_of_scope | 3 | 3/3 |

## Latency

- rules_ms_mean: 2.663

## Misrouted questions

| Id | Category | Expected | Rules only (current default) | Question |
|---|---|---|---|---|
| R023 | sql_explicit | sql | **document** ✗ | List the employees_fte value for each segment in 2025. |
| R025 | sql_implicit | sql | **document** ✗ | What is the total order revenue by region? |
| R026 | sql_implicit | sql | **document** ✗ | Which customer bought the most tonnes of rebar? |
| R027 | sql_implicit | sql | **document** ✗ | How many orders were placed in 2025? |
| R029 | sql_implicit | sql | **document** ✗ | Which industry generated the highest order revenue in 2024? |
| R030 | sql_implicit | sql | **document** ✗ | Which of our customers are located in Brazil? |
| R032 | sql_implicit | sql | **document** ✗ | Which month in 2025 had the highest order revenue? |
| R034 | sql_implicit | sql | **document** ✗ | What is the average revenue per tonne for each product? |
| R035 | sql_implicit | sql | **document** ✗ | Who are our top three customers by revenue? |
| R036 | sql_implicit | sql | **document** ✗ | What share of order revenue came from the construction industry? |
| R041 | hybrid_implicit | hybrid | **document** ✗ | Our biggest customers are in automotive and construction; are those also the key end markets ArcelorMittal describes? |
| R042 | hybrid_implicit | hybrid | **sql** ✗ | How does our rebar order volume in 2025 compare with ArcelorMittal's total steel shipments that year? |
| R043 | hybrid_implicit | hybrid | **document** ✗ | Which of our customer regions has the most revenue, and how did ArcelorMittal's sales in that region develop in 2025? |
