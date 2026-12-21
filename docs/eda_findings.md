# Exploratory Data Analysis Findings

All statistics below are computed on the deduplicated, cleaned orders table (`data/processed/orders_clean.csv`, n = 4000 orders, 427 refunds = 10.675%).

## (a) Five-Number Summary

| column | min | q1 | median | q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.0000 | 12.5939 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 | 1.0649 |
| actual_delivery_min | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 | 2.5992 |
| restaurant_rating | 2.5000 | 3.8000 | 4.1000 | 4.4000 | 5.0000 | -0.1438 |

**Most skewed column**: `order_value_inr` (skewness = `12.5939`). Its mean/upper tail is stretched far to the right by a cluster of high-value customer baskets and the 8 injected extreme values (up to 8874 INR) relative to a median of 311 INR.

## (b) Outliers by the 1.5 x IQR Rule

Lower fence = `Q1 - 1.5 * IQR`; upper fence = `Q3 + 1.5 * IQR`.

| column | q1 | q3 | iqr | lower_fence | upper_fence | below_count | above_count | total_outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 245.0000 | 429.0000 | 184.0000 | -31.0000 | 705.0000 | 0 | 410 | 410 |
| delivery_distance_km | 2.4000 | 5.4000 | 3.0000 | -2.1000 | 9.9000 | 0 | 105 | 105 |
| actual_delivery_min | 39.0000 | 59.0000 | 20.0000 | 9.0000 | 89.0000 | 0 | 105 | 105 |
| restaurant_rating | 3.8000 | 4.4000 | 0.6000 | 2.9000 | 5.3000 | 23 | 0 | 23 |

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)

| feature | correlation_with_refund_requested |
| --- | --- |
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1200 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0072 |
| order_value_inr | 0.0032 |

Notice that `actual_delivery_min` has the strongest positive linear correlation with `refund_requested` (`0.3323`), followed by `restaurant_rating` (`-0.1200`), `order_hour` (`0.0784`), and `items_count` (`0.0503`), while `orders_last_90d` and `customer_tenure_days` are weakly negative.

## (d) Refund Rate by Group

### By `city_tier`

| city_tier | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Metro | 3183 | 320 | 10.0530 |
| Tier-2 | 817 | 107 | 13.0970 |

### By `payment_mode`

| payment_mode | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Card | 743 | 80 | 10.7670 |
| Cash on Delivery | 694 | 84 | 12.1040 |
| UPI | 2157 | 217 | 10.0600 |
| Wallet | 406 | 46 | 11.3300 |

### By `weather`

| weather | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Clear | 3230 | 314 | 9.7210 |
| Rain | 770 | 113 | 14.6750 |

**Key observations**: Tier-2 cities (`13.10%` vs `10.05%` in Metro) and rainy weather (`14.68%` vs `9.72%` in Clear weather) show substantially higher refund rates, aligning with the delivery delay penalties in the synthetic data. Among payment modes, Cash on Delivery has the highest observed refund rate (`12.10%`), followed by Wallet (`11.33%`), Card (`10.77%`), and UPI (`10.06%`).
