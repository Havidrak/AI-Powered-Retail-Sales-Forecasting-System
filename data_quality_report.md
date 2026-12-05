# Sales data quality

Each supplied file was audited independently. Dimensions count data rows below the header. Missing cells count parser nulls. Exact duplicates are repeated complete rows within a worksheet. The monthly purchase-history sheets share the same schema and were pooled within their workbook after rejecting undated rows.

| File | Sheets | Raw rows | Input columns | Missing cells | Exact duplicates | Clean dated rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cleaned_sales_data.xlsx | 1 | 7,500 | 38 | 178,879 | 0 | 7,500 |
| retail_sales_dataset.csv | 1 | 1,000 | 9 | 0 | 0 | 1,000 |
| Customer-Purchase-History.xlsx | 12 | 369 | 7 | 79 | 0 | 356 |

## cleaned_sales_data.xlsx

Dated sales span 2023-01-01 to 2025-06-30. There are 912 calendar days, including 0 days with no accepted rows. Recorded labels include 10 products and 3 categories. The cleaned rows contain 0 negative and 0 zero revenue entries, and 0 missing or invalid quantities. Median daily revenue was 11,700.58; the 10th–90th percentiles were 5,150.14 to 21,311.16 in source currency.

| Worksheet | Raw rows | Missing | Duplicates | Unusable date | Missing usable revenue | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sheet1 | 7500 | 178879 | 0 | 0 | 0 | 7500 |

Largest missing-field counts: `couponcode` 6,609, `gender` 6,500, `age` 6,500, `promotion` 6,370, `shippingaddress` 6,300, `orderstatus` 6,300, `trackingnumber` 6,300, `itemsincart` 6,300.

## retail_sales_dataset.csv

Dated sales span 2023-01-01 to 2024-01-01. There are 366 calendar days, including 21 days with no accepted rows. Recorded labels include 0 products and 3 categories. The cleaned rows contain 0 negative and 0 zero revenue entries, and 0 missing or invalid quantities. Median daily revenue was 1,000.00; the 10th–90th percentiles were 50.00 to 2,800.00 in source currency.

| Worksheet | Raw rows | Missing | Duplicates | Unusable date | Missing usable revenue | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CSV | 1000 | 0 | 0 | 0 | 0 | 1000 |

## Customer-Purchase-History.xlsx

Dated sales span 2021-01-03 to 2021-12-31. There are 363 calendar days, including 7 days with no accepted rows. Recorded labels include 6 products and 0 categories. The cleaned rows contain 0 negative and 0 zero revenue entries, and 0 missing or invalid quantities. Median daily revenue was 15.00; the 10th–90th percentiles were 10.00 to 60.00 in source currency.

| Worksheet | Raw rows | Missing | Duplicates | Unusable date | Missing usable revenue | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jan 2021 | 27 | 6 | 0 | 1 | 0 | 26 |
| Feb 2021 | 29 | 6 | 0 | 1 | 0 | 28 |
| March 2021 | 32 | 6 | 0 | 1 | 0 | 31 |
| April 2021 | 31 | 6 | 0 | 1 | 0 | 30 |
| May 2021 | 32 | 6 | 0 | 1 | 0 | 31 |
| June 2021 | 31 | 6 | 0 | 1 | 0 | 30 |
| July 2021 | 32 | 6 | 0 | 1 | 0 | 31 |
| Aug 2021 | 32 | 6 | 0 | 1 | 0 | 31 |
| Sep 2021 | 27 | 6 | 0 | 1 | 0 | 26 |
| Oct 2021 | 32 | 6 | 0 | 1 | 0 | 31 |
| Nov 2021 | 32 | 13 | 0 | 2 | 1 | 30 |
| Dec 2021 | 32 | 6 | 0 | 1 | 0 | 31 |

Largest missing-field counts: `NO` 13, `Product` 13, `Date` 13, `Quantity` 13, `Unit Price` 13, `Payment Method` 13, `Total Price` 1.

## Cleaning and interpretation

Explicit line totals take precedence over unit prices. Quantity × price fills missing totals only when both values exist. Negative revenue remains in net sales; stock demand uses nonnegative quantities. Rows lacking valid dates or amounts and within-sheet exact duplicates are excluded. Missing dates between the first and last observed days are treated as zero recorded revenue. Incomplete extracts and closed stores cannot be distinguished from zero sales. Source sheets do not provide a verified common currency for cross-file financial comparisons and were never pooled.
