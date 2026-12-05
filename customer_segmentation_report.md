# Customer segmentation

RFM uses days since last recorded positive purchase, frequency of distinct dated order IDs (or purchase days when order IDs are incomplete), and observed positive spend. The reference is the day after the last sale in each file. K-Means uses standardized log-transformed features, capped at the 99.5th percentile for clustering only, seed 42, 20 initializations and candidates k=2–5. Each cluster must have at least five profiles and at least 1% of the eligible population, rounded up. The highest eligible silhouette selects the displayed k. The silhouette uses a fixed 2,000-profile sample when the population is larger. This is a descriptive internal score. Frequency can be constant when each customer has a single order. The chart uses PCA only for visualization.


## cleaned_sales_data.xlsx

Eligible customers: **5,833**. Frequency uses distinct dated order IDs. Selected **k=2**, silhouette **0.745**.

Candidate scores: k=2: 0.745, k=3: 0.406, k=4: 0.487, k=5: 0.437.

The two most frequent recorded customer identifiers account for 20.0% of accepted sales rows. The minimum eligible cluster size was 59. All fitted clusters met the size rule.

| Segment | Customers | Median age of last purchase (days) | Median frequency | Median spend |
| --- | ---: | ---: | ---: | ---: |
| Segment 1 | 160 | 242.0 | 2.0 | 3,258.36 |
| Segment 2 | 5673 | 556.0 | 1.0 | 827.79 |

![Customer segment projection and counts](cleaned_sales_data_customer_segments.png)

## retail_sales_dataset.csv

Eligible customers: **1,000**. Frequency uses distinct dated order IDs. Selected **k=3**, silhouette **0.493**.

Candidate scores: k=2: 0.438, k=3: 0.493, k=4: 0.483, k=5: 0.450.

The two most frequent recorded customer identifiers account for 0.2% of accepted sales rows. The minimum eligible cluster size was 10. All fitted clusters met the size rule.

| Segment | Customers | Median age of last purchase (days) | Median frequency | Median spend |
| --- | ---: | ---: | ---: | ---: |
| Segment 1 | 338 | 212.5 | 1.0 | 1,000.00 |
| Segment 2 | 149 | 27.0 | 1.0 | 120.00 |
| Segment 3 | 513 | 217.0 | 1.0 | 75.00 |

![Customer segment projection and counts](retail_sales_dataset_customer_segments.png)

## Customer-Purchase-History.xlsx

Customer analytics requires usable customer IDs and positive dated sales.
