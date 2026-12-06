
import pandas as pd
from pathlib import Path
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"

OVERALL_PATH = RESULT_DIR / "four_model_overall_comparison.csv"
PER_CLASS_PATH = RESULT_DIR / "four_model_per_class_f1.csv"
MODEL4_REPORT_PATH = RESULT_DIR / "model4_classification_report.csv"
MODEL4_METRICS_PATH = RESULT_DIR / "model4_test_metrics.csv"

OUTPUT_PATH = RESULT_DIR / "final_experimental_results.xlsx"


# ==========================================
# 2. CHECK FILES
# ==========================================

required_files = [
    OVERALL_PATH,
    PER_CLASS_PATH,
    MODEL4_REPORT_PATH,
    MODEL4_METRICS_PATH
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# ==========================================
# 3. LOAD VALIDATION RESULTS
# ==========================================

validation_overall = pd.read_csv(OVERALL_PATH)
validation_per_class = pd.read_csv(PER_CLASS_PATH)

# Convert metrics to percentage
validation_overall["Accuracy"] *= 100
validation_overall["Macro F1"] *= 100

validation_per_class.iloc[:, 1:] *= 100


# ==========================================
# 4. LOAD MODEL 4 TEST RESULTS
# ==========================================

model4_report = pd.read_csv(
    MODEL4_REPORT_PATH,
    index_col=0
)

model4_metrics = pd.read_csv(
    MODEL4_METRICS_PATH
)

# Convert report metrics to percentage
for column in ["precision", "recall", "f1-score"]:
    if column in model4_report.columns:
        model4_report[column] *= 100

# Format accuracy row correctly
if "accuracy" in model4_report.index:

    accuracy_value = model4_report.loc[
        "accuracy", "f1-score"
    ]

    model4_report.loc["accuracy"] = [
        None,
        None,
        accuracy_value,
        692
    ]

# Set index name
model4_report.index.name = "Class"

# ==========================================
# 5. TEST COMPARISON
# ==========================================

test_comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1"
    ],

    "Model 3 - Partial Fine-tuning": [
        60.69,
        57.74,
        56.37,
        56.28,
        60.39
    ],

    "Model 4 - Weighted Partial": [
        61.27,
        59.89,
        58.05,
        58.79,
        61.08
    ]
})


# ==========================================
# 6. EXPORT EXCEL
# ==========================================

with pd.ExcelWriter(
    OUTPUT_PATH,
    engine="openpyxl"
) as writer:

    validation_overall.to_excel(
        writer,
        sheet_name="Validation_Overall",
        index=False
    )

    validation_per_class.to_excel(
        writer,
        sheet_name="Validation_Per_Class",
        index=False
    )

    test_comparison.to_excel(
        writer,
        sheet_name="Test_Comparison",
        index=False
    )

    model4_report.to_excel(
        writer,
        sheet_name="Model4_Test_Report"
    )

    # ======================================
    # 7. FORMAT EXCEL
    # ======================================

    workbook = writer.book

    for worksheet in workbook.worksheets:

        # Header formatting
        for cell in worksheet[1]:
            cell.font = Font(
                bold=True,
                color="FFFFFF"
            )

            cell.fill = PatternFill(
                start_color="1F4E78",
                end_color="1F4E78",
                fill_type="solid"
            )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        # Auto column width
        for column_cells in worksheet.columns:

            max_length = 0
            column_letter = get_column_letter(
                column_cells[0].column
            )

            for cell in column_cells:
                if cell.value is not None:
                    max_length = max(
                        max_length,
                        len(str(cell.value))
                    )

            worksheet.column_dimensions[
                column_letter
            ].width = min(max_length + 4, 35)

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions


# ==========================================
# 8. COMPLETED
# ==========================================

print("\n==========================================")
print("FINAL EXPERIMENTAL RESULTS EXPORTED")
print("==========================================")

print("Output:", OUTPUT_PATH)
print("Sheets:")
print("- Validation_Overall")
print("- Validation_Per_Class")
print("- Test_Comparison")
print("- Model4_Test_Report")

print("\nExport completed successfully!")
