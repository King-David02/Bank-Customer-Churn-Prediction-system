from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence
import logging
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema

logger = logging.getLogger(__name__)

MIN_ROW = 500
MIN_MINORITY_RATE = 0.05

def _feature_columns() -> dict[str, Column]:
    return {
        "CreditScore": Column(int, Check.in_range(300, 900, error = "Credit score not within 300 and 900"), nullable=False),
        "Geography": Column(str, Check.isin(["France", "Spain", "Germany"])),
        "Gender": Column(str, Check.isin(["Male", "Female"])),
        "Age": Column(int, Check.in_range(16, 100, error= "Must be in the range of 16 and 100")),
        "Tenure": Column(int, Check.in_range(0, 10)),
        "Balance": Column(float, Check.ge(0)),
        "EstimatedSalary": Column(float, Check.ge(0)),
        "NumOfProducts": Column(int, Check.in_range(1, 4)),
        "HasCrCard": Column(int, Check.isin([0, 1])),
        "IsActiveMember": Column(int, Check.isin([0, 1])),
    }

def build_schema(target: str = "Exited") -> DataFrameSchema:
    Columns = _feature_columns()
    Columns[target]= Column(int, Check.isin([0, 1])) 
    
    return DataFrameSchema(
        columns = Columns,
        checks = [
            Check(lambda df: len(df) >= MIN_ROW, error= f"length of data frame is less than {MIN_ROW}"),
            Check(lambda df: min(df[target].mean(), 1 - df[target].mean()) >= MIN_MINORITY_RATE,
                  error=f"minority class below {MIN_MINORITY_RATE}"
                  )
        ], strict=False,
        coerce = True
    )
    
def inference_schema() -> DataFrameSchema:
    return DataFrameSchema(columns=_feature_columns(), strict=False, coerce=True)

def validate_dataframe(df: pd.DataFrame, target: str = "Exited"):
    schema = build_schema(target)
    
    try:
        validated = schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        problems = e.failure_cases[["column", "check", "failure_case"]].head(20).to_string()
        logger.error(f"Data validation failed with {len(e.failure_cases)} problem(s):\n{problems}")
        raise
    n_missing = df.isnull().sum().sum()
    if n_missing > 0:
        logger.info(f"The dataframe contains {n_missing} missing cells")
    missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
    logger.info(f"Percentage of missing value is {missing_pct}")
    logger.info(f"class distribution is {df[target].value_counts(normalize=True).to_dict()}")
    return validated

def validate_inference(df):
    schema = inference_schema()
    validated = schema.validate(df, lazy=True)
    return validated

def get_validation_report(file_path: str | Path, target: str = "Exited") -> dict:
    file_path = Path(file_path)
    report: dict = {"file": str(file_path), "status": "unknown"}
    
    try:
        df = pd.read_csv(file_path)
        build_schema(target).validate(df, lazy=True)
        report["status"] = "passed"
        report["rows"] = len(df)
        report["columns"] = len(df.columns)
        report["null_pct"] = round(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100, 2)
        report["class_balance"] = {str(k): float(v) for k, v in df[target].value_counts(normalize=True).round(3).items()}
        report["duplicates"] = int(df.duplicated().sum())
    except pa.errors.SchemaErrors as e:
        report["status"] = "failed"
        report["errors"] = [
            {"check": str(row["check"]), "column": str(row["column"] or "dataframe"), "value": str(row["failure_case"])}
            for _, row in e.failure_cases.iterrows()
        ]
    except Exception as e:
        report["status"] = "error"
        report["message"] = str(e)
    return report

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the BankChurn dataset before training")
    parser.add_argument("--data-path", default="data/raw/churn.csv", help="Path to the CSV file")
    parser.add_argument("--target", default="Exited", help="Name of the target column")
    parser.add_argument("--report", action="store_true", help="Print a JSON report instead of a summary")
    args = parser.parse_args(argv)
    if args.report:
        report = get_validation_report(args.data_path, args.target)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "passed" else 1
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    try:
        df = pd.read_csv(args.data_path)
        validated = validate_dataframe(df, args.target)
    except FileNotFoundError:
        print(f"File not found: {args.data_path}", file=sys.stderr)
        return 1
    except pa.errors.SchemaErrors as e:
        print(f"Validation failed with {len(e.failure_cases)} problem(s)", file=sys.stderr)
        return 1
    print(f"All checks passed: {len(validated)} rows validated")
    return 0

if __name__ == "__main__":
    sys.exit(main())