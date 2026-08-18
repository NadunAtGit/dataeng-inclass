from __future__ import annotations

import logging
from typing import Any

import pandas as pd


def build_logger(name: str = "freshmart") -> logging.Logger:
    """Create a simple console logger without duplicate handlers."""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
    )
    logger.addHandler(handler)
    return logger


LOGGER = build_logger()


class DataUtils:
    """Shared cleaning and validation helpers."""

    @staticmethod
    def clean_string(series: pd.Series) -> pd.Series:
        """Trim whitespace while preserving missing values."""
        return series.astype("string").str.strip()

    @staticmethod
    def require_columns(
        df: pd.DataFrame,
        required_columns: list[str],
        dataset_name: str,
    ) -> None:
        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]
        if missing:
            raise ValueError(
                f"{dataset_name} is missing required columns: {missing}"
            )

    @staticmethod
    def parse_expected_month_dates(
        series: pd.Series,
        expected_year: int,
        expected_month: int,
    ) -> pd.Series:
        """
        Parse mixed date formats and use the expected file month to resolve
        ambiguous day/month ordering where possible.

        Two vectorized parses are attempted:
        - month-first
        - day-first

        If only one interpretation belongs to the expected year/month, that
        interpretation is used. Otherwise the month-first parse is retained.
        """
        try:
            month_first = pd.to_datetime(
                series,
                format="mixed",
                dayfirst=False,
                errors="coerce",
            )
            day_first = pd.to_datetime(
                series,
                format="mixed",
                dayfirst=True,
                errors="coerce",
            )
        except TypeError:
            month_first = pd.to_datetime(
                series,
                dayfirst=False,
                errors="coerce",
            )
            day_first = pd.to_datetime(
                series,
                dayfirst=True,
                errors="coerce",
            )

        result = month_first.copy()

        mf_expected = (
            (month_first.dt.year == expected_year)
            & (month_first.dt.month == expected_month)
        )
        df_expected = (
            (day_first.dt.year == expected_year)
            & (day_first.dt.month == expected_month)
        )

        use_day_first = (~mf_expected) & df_expected
        result.loc[use_day_first] = day_first.loc[use_day_first]

        # If month-first completely failed but day-first parsed something,
        # use day-first even if the later month validation may reject it.
        fallback = result.isna() & day_first.notna()
        result.loc[fallback] = day_first.loc[fallback]

        return result

    @staticmethod
    def json_safe(value: Any) -> Any:
        if pd.isna(value):
            return None
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value
