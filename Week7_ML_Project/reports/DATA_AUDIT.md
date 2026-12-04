# Supplied Dataset Audit

| Dataset | Rows | Columns | Duplicate Response IDs | Missing cells | Missing-cell rate |
|---|---:|---:|---:|---:|---:|
| 2020 | 1,507 | 73 | 0 | 1,958 | 1.78% |
| 2021 | 1,512 | 109 | 0 | 30,191 | 18.32% |

The files have different structures and some different reference periods. They are independent survey samples. Response ID is not a stable person identifier across years.

For the 2021 prediction target, all 1,512 records have a usable response. The derived classes are 110 no remote preference, 488 some remote preference, and 914 majority remote preference. Conditional management questions and pay-cut questions have substantial missingness. Treat those missing values as potentially structural, not automatically as random nonresponse.
