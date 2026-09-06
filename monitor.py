import joblib
import pandas as pd
import warnings

from steps.clean import Cleaner

from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.metrics import (
    DatasetMissingValueCount,
    DuplicatedRowCount,
    EmptyColumnsCount,
    EmptyRowsCount,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. Load trained model
# ============================================================

model = joblib.load("models/model.pkl")


# ============================================================
# 2. Load datasets
# ============================================================

reference = pd.read_csv("data/train.csv")
current = pd.read_csv("data/test.csv")

# Production data is not available yet
# production = pd.read_csv("data/production.csv")


# ============================================================
# 3. Clean data
# ============================================================

cleaner = Cleaner()

reference = cleaner.clean_data(reference)
current = cleaner.clean_data(current)

# Production cleaning is disabled because production.csv
# is not available yet.
# production = cleaner.clean_data(production)


# ============================================================
# 4. Define model features
# ============================================================

features = [
    "Age",
    "AnnualPremium",
    "HasDrivingLicense",
    "RegionID",
    "Switch",
    "Gender",
    "PastAccident",
]


# ============================================================
# 5. Generate model predictions
# ============================================================

reference["prediction"] = model.predict(reference[features])
current["prediction"] = model.predict(current[features])

# Production prediction is disabled.
# production["prediction"] = model.predict(production[features])


# ============================================================
# 6. Create Evidently report
# ============================================================

test_report = Report(
    metrics=[
        DataDriftPreset(),
        DataSummaryPreset(),

        # Data quality metrics
        DatasetMissingValueCount(),
        DuplicatedRowCount(),
        EmptyRowsCount(),
        EmptyColumnsCount(),
    ]
)


# ============================================================
# 7. Compare TRAIN vs TEST
# ============================================================

snapshot = test_report.run(
    reference_data=reference,
    current_data=current,
)


# ============================================================
# 8. Save TEST report
# ============================================================

snapshot.save_html("test_drift.html")


print("========================================")
print("TEST MONITORING COMPLETED")
print("========================================")
print("Reference : data/train.csv")
print("Current   : data/test.csv")
print("Report    : test_drift.html")


# ============================================================
# 9. PRODUCTION MONITORING - DISABLED
# ============================================================

# Production monitoring will be enabled when
# data/production.csv becomes available.

# production_report = Report(
#     metrics=[
#         DataDriftPreset(),
#         DataSummaryPreset(),
#         DatasetMissingValueCount(),
#         DuplicatedRowCount(),
#         EmptyRowsCount(),
#         EmptyColumnsCount(),
#     ]
# )

# production_snapshot = production_report.run(
#     reference_data=reference,
#     current_data=production,
# )

# production_snapshot.save_html("production_drift.html")

# print("========================================")
# print("PRODUCTION MONITORING COMPLETED")
# print("========================================")
# print("Reference : data/train.csv")
# print("Current   : data/production.csv")
# print("Report    : production_drift.html")