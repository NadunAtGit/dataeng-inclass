from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .common import LOGGER
from .config import PipelineConfig


class FreshMartVisualizer:
    """Create business-facing PNG charts from analysis outputs."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("visualization")

    @staticmethod
    def _save(path) -> None:
        plt.tight_layout()
        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def revenue_by_category(self) -> str:
        df = pd.read_csv(
            self.config.analysis_dir / "category_sales.csv"
        )

        plt.figure(figsize=(10, 6))
        bars = plt.bar(
            df["Category"],
            df["Total_Revenue"],
        )
        plt.title("FreshMart Revenue by Product Category", fontweight="bold")
        plt.xlabel("Product Category")
        plt.ylabel("Total Revenue")
        plt.xticks(rotation=45, ha="right")
        plt.grid(axis="y", alpha=0.25)

        for bar in bars:
            value = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        output = (
            self.config.visualization_dir
            / "01_revenue_by_category.png"
        )
        self._save(output)
        return str(output)

    def revenue_by_store(self) -> str:
        df = pd.read_csv(
            self.config.analysis_dir / "store_sales.csv"
        ).sort_values("Total_Revenue")

        labels = (
            df["StoreID"].astype(str)
            + " - "
            + df["StoreName"].astype(str)
        )

        plt.figure(figsize=(11, 9))
        plt.barh(labels, df["Total_Revenue"])
        plt.title("FreshMart Revenue by Store", fontweight="bold")
        plt.xlabel("Total Revenue")
        plt.ylabel("Store")
        plt.grid(axis="x", alpha=0.25)

        output = (
            self.config.visualization_dir
            / "02_revenue_by_store.png"
        )
        self._save(output)
        return str(output)

    def customer_spending_distribution(self) -> str:
        df = pd.read_csv(
            self.config.analysis_dir / "customer_behavior.csv"
        )

        plt.figure(figsize=(10, 6))
        plt.hist(
            df["Total_Spent"],
            bins=40,
            edgecolor="black",
            alpha=0.8,
        )
        plt.title("Distribution of Customer Spending", fontweight="bold")
        plt.xlabel("Total Amount Spent per Customer")
        plt.ylabel("Number of Customers")
        plt.grid(axis="y", alpha=0.25)

        output = (
            self.config.visualization_dir
            / "03_customer_spending_distribution.png"
        )
        self._save(output)
        return str(output)

    def customer_frequency_vs_spending(self) -> str:
        df = pd.read_csv(
            self.config.analysis_dir / "customer_behavior.csv"
        )

        plt.figure(figsize=(10, 6))
        plt.scatter(
            df["Number_of_Transactions"],
            df["Total_Spent"],
            alpha=0.5,
        )
        plt.title(
            "Customer Purchase Frequency vs Total Spending",
            fontweight="bold",
        )
        plt.xlabel("Number of Transactions")
        plt.ylabel("Total Amount Spent")
        plt.grid(alpha=0.25)

        output = (
            self.config.visualization_dir
            / "04_customer_frequency_vs_spending.png"
        )
        self._save(output)
        return str(output)

    def top_products(self) -> str:
        df = pd.read_csv(
            self.config.analysis_dir / "top_15_products.csv"
        ).sort_values("Total_Revenue")

        labels = (
            df["ProductID"].astype(str)
            + " - "
            + df["ProductName"].astype(str)
        )

        plt.figure(figsize=(11, 8))
        bars = plt.barh(labels, df["Total_Revenue"])
        plt.title("Top 15 Products by Revenue", fontweight="bold")
        plt.xlabel("Total Revenue")
        plt.ylabel("Product")
        plt.grid(axis="x", alpha=0.25)

        for bar in bars:
            width = bar.get_width()
            plt.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:,.0f}",
                va="center",
                fontsize=8,
            )

        output = (
            self.config.visualization_dir
            / "05_top_products_by_revenue.png"
        )
        self._save(output)
        return str(output)

    def monthly_revenue(self) -> str:
        df = pd.read_csv(
            self.config.analysis_dir / "monthly_revenue.csv"
        )

        plt.figure(figsize=(9, 5))
        plt.plot(
            df["Month"],
            df["Total_Revenue"],
            marker="o",
            linewidth=2,
        )
        plt.title(
            "FreshMart Monthly Revenue Trend - Q1 2026",
            fontweight="bold",
        )
        plt.xlabel("Month")
        plt.ylabel("Total Revenue")
        plt.grid(alpha=0.25)

        for x, y in zip(df["Month"], df["Total_Revenue"]):
            plt.text(
                x,
                y,
                f"{y:,.0f}",
                ha="center",
                va="bottom",
            )

        output = (
            self.config.visualization_dir
            / "06_monthly_revenue_trend.png"
        )
        self._save(output)
        return str(output)

    def top_customers(self) -> str:
        df = (
            pd.read_csv(
                self.config.analysis_dir / "customer_behavior.csv"
            )
            .nlargest(10, "Total_Spent")
            .sort_values("Total_Spent")
        )

        plt.figure(figsize=(10, 6))
        bars = plt.barh(
            df["CustomerID"].astype(str),
            df["Total_Spent"],
        )
        plt.title("Top 10 Customers by Total Spending", fontweight="bold")
        plt.xlabel("Total Amount Spent")
        plt.ylabel("Customer ID")
        plt.grid(axis="x", alpha=0.25)

        for bar in bars:
            width = bar.get_width()
            plt.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:,.0f}",
                va="center",
                fontsize=8,
            )

        output = (
            self.config.visualization_dir
            / "07_top_customers.png"
        )
        self._save(output)
        return str(output)

    def run(self) -> list[str]:
        self.logger.info("Starting visualizations")

        outputs = [
            self.revenue_by_category(),
            self.revenue_by_store(),
            self.customer_spending_distribution(),
            self.customer_frequency_vs_spending(),
            self.top_products(),
            self.monthly_revenue(),
            self.top_customers(),
        ]

        self.logger.info(
            "Visualization completed: %d charts",
            len(outputs),
        )
        return outputs
