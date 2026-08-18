from __future__ import annotations

import pandas as pd

from .common import LOGGER
from .config import PipelineConfig


class FreshMartAnalyzer:
    """Produce the business-analysis tables required by management."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("analysis")

    def _load(self) -> pd.DataFrame:
        path = (
            self.config.integrated_dir
            / self.config.integrated_file
        )
        df = pd.read_csv(path, parse_dates=["Date"])

        if "TotalAmount" not in df.columns:
            df["TotalAmount"] = (
                df["Quantity"] * df["UnitPrice"]
            ).round(2)

        return df

    def run(self) -> dict[str, str]:
        self.logger.info("Starting business analysis")
        df = self._load()

        total_revenue = float(df["TotalAmount"].sum())
        total_transactions = int(df["TransactionID"].nunique())

        management_summary = pd.DataFrame(
            {
                "Metric": [
                    "Total Revenue",
                    "Total Transactions",
                    "Total Items Sold",
                    "Unique Customers",
                    "Unique Products",
                    "Number of Stores",
                    "Average Transaction Value",
                ],
                "Value": [
                    round(total_revenue, 2),
                    total_transactions,
                    int(df["Quantity"].sum()),
                    int(df["CustomerID"].nunique()),
                    int(df["ProductID"].nunique()),
                    int(df["StoreID"].nunique()),
                    round(
                        total_revenue / total_transactions,
                        2,
                    )
                    if total_transactions
                    else 0,
                ],
            }
        )

        category_sales = (
            df.groupby("Category", as_index=False)
            .agg(
                Total_Revenue=("TotalAmount", "sum"),
                Total_Quantity=("Quantity", "sum"),
                Number_of_Transactions=("TransactionID", "nunique"),
                Unique_Customers=("CustomerID", "nunique"),
            )
        )
        category_sales["Average_Transaction_Value"] = (
            category_sales["Total_Revenue"]
            / category_sales["Number_of_Transactions"]
        )
        category_sales = (
            category_sales
            .sort_values("Total_Revenue", ascending=False)
            .reset_index(drop=True)
        )

        store_group = ["StoreID", "StoreName"]
        if "StoreCity" in df.columns:
            store_group.append("StoreCity")
        if "Region" in df.columns:
            store_group.append("Region")

        store_sales = (
            df.groupby(store_group, as_index=False)
            .agg(
                Total_Revenue=("TotalAmount", "sum"),
                Total_Quantity=("Quantity", "sum"),
                Number_of_Transactions=("TransactionID", "nunique"),
                Unique_Customers=("CustomerID", "nunique"),
            )
        )
        store_sales["Average_Transaction_Value"] = (
            store_sales["Total_Revenue"]
            / store_sales["Number_of_Transactions"]
        )
        store_sales = (
            store_sales
            .sort_values("Total_Revenue", ascending=False)
            .reset_index(drop=True)
        )

        customer_group = ["CustomerID"]
        for column in ("CustomerName", "Gender", "CustomerCity"):
            if column in df.columns:
                customer_group.append(column)

        customer_behavior = (
            df.groupby(
                customer_group,
                as_index=False,
                dropna=False,
            )
            .agg(
                Total_Spent=("TotalAmount", "sum"),
                Number_of_Transactions=("TransactionID", "nunique"),
                Total_Items_Purchased=("Quantity", "sum"),
                Unique_Products=("ProductID", "nunique"),
                First_Purchase=("Date", "min"),
                Last_Purchase=("Date", "max"),
            )
        )
        customer_behavior["Average_Order_Value"] = (
            customer_behavior["Total_Spent"]
            / customer_behavior["Number_of_Transactions"]
        )
        customer_behavior["Active_Days"] = (
            customer_behavior["Last_Purchase"]
            - customer_behavior["First_Purchase"]
        ).dt.days
        customer_behavior = (
            customer_behavior
            .sort_values("Total_Spent", ascending=False)
            .reset_index(drop=True)
        )

        product_revenue = (
            df.groupby(
                ["ProductID", "ProductName", "Category"],
                as_index=False,
            )
            .agg(
                Total_Revenue=("TotalAmount", "sum"),
                Units_Sold=("Quantity", "sum"),
                Number_of_Transactions=("TransactionID", "nunique"),
                Unique_Customers=("CustomerID", "nunique"),
            )
            .sort_values("Total_Revenue", ascending=False)
            .reset_index(drop=True)
        )
        product_revenue["Average_Revenue_Per_Transaction"] = (
            product_revenue["Total_Revenue"]
            / product_revenue["Number_of_Transactions"]
        )

        monthly_revenue = (
            df.assign(
                Month=df["Date"].dt.to_period("M").astype(str)
            )
            .groupby("Month", as_index=False)
            .agg(
                Total_Revenue=("TotalAmount", "sum"),
                Transactions=("TransactionID", "nunique"),
                Units_Sold=("Quantity", "sum"),
                Unique_Customers=("CustomerID", "nunique"),
            )
        )

        outputs = {
            "management_summary": (
                self.config.analysis_dir / "management_summary.csv"
            ),
            "category_sales": (
                self.config.analysis_dir / "category_sales.csv"
            ),
            "store_sales": (
                self.config.analysis_dir / "store_sales.csv"
            ),
            "customer_behavior": (
                self.config.analysis_dir / "customer_behavior.csv"
            ),
            "product_revenue": (
                self.config.analysis_dir / "product_revenue.csv"
            ),
            "top_15_products": (
                self.config.analysis_dir / "top_15_products.csv"
            ),
            "monthly_revenue": (
                self.config.analysis_dir / "monthly_revenue.csv"
            ),
        }

        management_summary.to_csv(outputs["management_summary"], index=False)
        category_sales.to_csv(outputs["category_sales"], index=False)
        store_sales.to_csv(outputs["store_sales"], index=False)
        customer_behavior.to_csv(outputs["customer_behavior"], index=False)
        product_revenue.to_csv(outputs["product_revenue"], index=False)
        product_revenue.head(15).to_csv(outputs["top_15_products"], index=False)
        monthly_revenue.to_csv(outputs["monthly_revenue"], index=False)

        self.logger.info("Business analysis completed")
        return {key: str(value) for key, value in outputs.items()}
