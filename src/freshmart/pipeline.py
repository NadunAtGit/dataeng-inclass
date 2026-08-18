from __future__ import annotations

from typing import Any

from .analysis import FreshMartAnalyzer
from .common import LOGGER
from .config import PipelineConfig
from .integration import (
    DatasetJoiner,
    IntegratedDataValidator,
    SalesMerger,
)
from .preprocessing import FreshMartPreprocessor
from .profiling import DatasetProfiler
from .visualization import FreshMartVisualizer


class FreshMartPipeline:
    """
    OOP orchestrator for the complete FreshMart pipeline.

    Each method is intentionally a separate stage so it can later map cleanly
    to one Airflow task. Stages communicate through files instead of passing
    large DataFrames between tasks/XCom.
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.config.create_directories()
        self.logger = LOGGER.getChild("pipeline")

    def profile(self) -> dict[str, str]:
        return DatasetProfiler(self.config).run()

    def preprocess(self) -> str:
        return FreshMartPreprocessor(self.config).run()

    def merge_sales(self) -> str:
        return SalesMerger(self.config).run()

    def join_datasets(self) -> str:
        return DatasetJoiner(self.config).run()

    def validate(self) -> str:
        return IntegratedDataValidator(self.config).run()

    def analyze(self) -> dict[str, str]:
        return FreshMartAnalyzer(self.config).run()

    def visualize(self) -> list[str]:
        return FreshMartVisualizer(self.config).run()

    def run_all(self) -> dict[str, Any]:
        self.logger.info("FreshMart pipeline started")

        results: dict[str, Any] = {
            "profiling": self.profile(),
            "preprocessing": self.preprocess(),
            "merge": self.merge_sales(),
            "join": self.join_datasets(),
            "validation": self.validate(),
            "analysis": self.analyze(),
            "visualizations": self.visualize(),
        }

        self.logger.info("FreshMart pipeline completed successfully")
        return results
