from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_project_root() -> Path:
    # project/src/freshmart/config.py -> project/
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelineConfig:
    """
    Central configuration for the FreshMart pipeline.

    Default layout:
        project/
        ├── data/                     <- raw CSV files
        ├── data/profiling/
        ├── data/processed/
        ├── data/integrated/
        ├── data/analysis/
        └── data/analysis/visualizations/

    You can override the project/data locations later in Airflow with
    environment variables:
        FRESHMART_PROJECT_ROOT
        FRESHMART_RAW_DIR
    """

    project_root: Path = field(default_factory=_default_project_root)
    raw_dir: Path | None = None

    customers_file: str = "customers.csv"
    products_file: str = "products.csv"
    stores_file: str = "stores.csv"
    dataset_summary_file: str = "dataset_summary.csv"

    monthly_sales: dict[str, tuple[int, int]] = field(
        default_factory=lambda: {
            "sales_january_2026.csv": (2026, 1),
            "sales_february_2026.csv": (2026, 2),
            "sales_march_2026.csv": (2026, 3),
        }
    )

    merged_sales_file: str = "merged_sales_q1_2026.csv"
    integrated_file: str = "integrated_sales_dataset.csv"

    def __post_init__(self) -> None:
        env_project_root = os.getenv("FRESHMART_PROJECT_ROOT")
        env_raw_dir = os.getenv("FRESHMART_RAW_DIR")

        if env_project_root:
            object.__setattr__(
                self,
                "project_root",
                Path(env_project_root).expanduser().resolve(),
            )

        if env_raw_dir:
            object.__setattr__(
                self,
                "raw_dir",
                Path(env_raw_dir).expanduser().resolve(),
            )
        elif self.raw_dir is None:
            object.__setattr__(
                self,
                "raw_dir",
                self.project_root / "data",
            )

    @property
    def profiling_dir(self) -> Path:
        return self.project_root / "data" / "profiling"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def integrated_dir(self) -> Path:
        return self.project_root / "data" / "integrated"

    @property
    def analysis_dir(self) -> Path:
        return self.project_root / "data" / "analysis"

    @property
    def visualization_dir(self) -> Path:
        return self.analysis_dir / "visualizations"

    def create_directories(self) -> None:
        for directory in (
            self.profiling_dir,
            self.processed_dir,
            self.integrated_dir,
            self.analysis_dir,
            self.visualization_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
