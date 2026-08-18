from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .common import DataUtils, LOGGER
from .config import PipelineConfig


class DatasetProfiler:
    """Profile all top-level CSV files in the raw data directory."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("profiling")

    def _profile_dataframe(
        self,
        df: pd.DataFrame,
        dataset_name: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        dataset_summary = {
            "dataset": dataset_name,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum()),
            "column_names": ", ".join(df.columns.astype(str).tolist()),
        }

        column_rows: list[dict[str, Any]] = []
        json_columns: dict[str, Any] = {}

        for column in df.columns:
            series = df[column]
            missing_count = int(series.isna().sum())
            missing_percentage = round(float(series.isna().mean() * 100), 2)
            unique_count = int(series.nunique(dropna=True))

            unique_values = (
                series.dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if len(unique_values) <= 50:
                unique_display = ", ".join(unique_values)
            else:
                unique_display = (
                    ", ".join(unique_values[:50])
                    + f" ... ({unique_count} unique values total)"
                )

            minimum = None
            maximum = None

            if pd.api.types.is_numeric_dtype(series):
                non_null = series.dropna()
                if not non_null.empty:
                    minimum = DataUtils.json_safe(non_null.min())
                    maximum = DataUtils.json_safe(non_null.max())

            column_rows.append(
                {
                    "dataset": dataset_name,
                    "column": column,
                    "data_type": str(series.dtype),
                    "missing_count": missing_count,
                    "missing_percentage": missing_percentage,
                    "unique_count": unique_count,
                    "unique_values": unique_display,
                    "minimum": minimum,
                    "maximum": maximum,
                }
            )

            json_columns[str(column)] = {
                "data_type": str(series.dtype),
                "missing_count": missing_count,
                "missing_percentage": missing_percentage,
                "unique_count": unique_count,
                "unique_values": unique_values,
                "minimum": minimum,
                "maximum": maximum,
            }

        return (
            dataset_summary,
            column_rows,
            {
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "duplicate_rows": int(df.duplicated().sum()),
                "column_names": df.columns.astype(str).tolist(),
                "columns_profile": json_columns,
            },
        )

    def run(self) -> dict[str, str]:
        self.logger.info("Starting profiling")

        csv_files = sorted(Path(self.config.raw_dir).glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No raw CSV files found in {self.config.raw_dir}"
            )

        dataset_results: list[dict[str, Any]] = []
        column_results: list[dict[str, Any]] = []
        json_results: dict[str, Any] = {}

        for file_path in csv_files:
            self.logger.info("Profiling %s", file_path.name)
            df = pd.read_csv(file_path)

            dataset_summary, column_rows, json_profile = (
                self._profile_dataframe(df, file_path.name)
            )

            dataset_results.append(dataset_summary)
            column_results.extend(column_rows)
            json_results[file_path.name] = json_profile

        dataset_summary_path = self.config.profiling_dir / "dataset_summary.csv"
        column_profile_path = self.config.profiling_dir / "column_profile.csv"
        json_path = self.config.profiling_dir / "dataset_profiling.json"

        pd.DataFrame(dataset_results).to_csv(
            dataset_summary_path,
            index=False,
        )
        pd.DataFrame(column_results).to_csv(
            column_profile_path,
            index=False,
        )

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(
                json_results,
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        self.logger.info("Profiling completed")

        return {
            "dataset_summary": str(dataset_summary_path),
            "column_profile": str(column_profile_path),
            "json_profile": str(json_path),
        }
