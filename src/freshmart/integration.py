from __future__ import annotations

import pandas as pd

from .common import DataUtils, LOGGER
from .config import PipelineConfig


class SalesMerger:
    """Vertically combine all cleaned monthly sales files."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("merge")

    def run(self) -> str:
        self.logger.info("Starting monthly sales merge")

        frames: list[pd.DataFrame] = []
        reference_columns: list[str] | None = None

        for filename in self.config.monthly_sales:
            path = self.config.processed_dir / filename

            if not path.exists():
                raise FileNotFoundError(
                    f"Processed sales file not found: {path}"
                )

            df = pd.read_csv(
                path,
                parse_dates=["Date"],
            )

            current_columns = df.columns.tolist()

            if reference_columns is None:
                reference_columns = current_columns
            elif current_columns != reference_columns:
                raise ValueError(
                    f"Schema mismatch in {filename}. "
                    f"Expected {reference_columns}, found {current_columns}"
                )

            frames.append(df)

        merged = pd.concat(
            frames,
            ignore_index=True,
        )

        rows_before = len(merged)
        cross_file_duplicates = int(
            merged.duplicated(
                subset=["TransactionID"],
                keep="first",
            ).sum()
        )

        merged = (
            merged
            .drop_duplicates(
                subset=["TransactionID"],
                keep="first",
            )
            .sort_values(["Date", "TransactionID"])
            .reset_index(drop=True)
        )

        output = (
            self.config.integrated_dir
            / self.config.merged_sales_file
        )
        merged.to_csv(output, index=False)

        pd.DataFrame(
            [
                {"metric": "input_rows", "value": rows_before},
                {
                    "metric": "cross_file_duplicate_transaction_ids_removed",
                    "value": cross_file_duplicates,
                },
                {"metric": "merged_rows", "value": len(merged)},
                {"metric": "merged_columns", "value": len(merged.columns)},
            ]
        ).to_csv(
            self.config.integrated_dir / "merge_report.csv",
            index=False,
        )

        self.logger.info(
            "Merge completed: %d rows",
            len(merged),
        )
        return str(output)


class DatasetJoiner:
    """Join merged sales to cleaned customer/product/store masters."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("join")

    def run(self) -> str:
        self.logger.info("Starting dataset joins")

        sales = pd.read_csv(
            self.config.integrated_dir
            / self.config.merged_sales_file,
            parse_dates=["Date"],
        )

        customers = pd.read_csv(
            self.config.processed_dir
            / self.config.customers_file
        )
        products = pd.read_csv(
            self.config.processed_dir
            / self.config.products_file
        )
        stores = pd.read_csv(
            self.config.processed_dir
            / self.config.stores_file
        )

        customers = customers.rename(
            columns={"City": "CustomerCity"}
        )
        stores = stores.rename(
            columns={"City": "StoreCity"}
        )

        sales_rows = len(sales)

        integrated = sales.merge(
            customers,
            on="CustomerID",
            how="left",
            validate="many_to_one",
            indicator="_customer_join",
        )
        unmatched_customers = int(
            (integrated["_customer_join"] == "left_only").sum()
        )
        integrated = integrated.drop(columns=["_customer_join"])

        integrated = integrated.merge(
            products,
            on="ProductID",
            how="left",
            validate="many_to_one",
            indicator="_product_join",
        )
        unmatched_products = int(
            (integrated["_product_join"] == "left_only").sum()
        )
        integrated = integrated.drop(columns=["_product_join"])

        integrated = integrated.merge(
            stores,
            on="StoreID",
            how="left",
            validate="many_to_one",
            indicator="_store_join",
        )
        unmatched_stores = int(
            (integrated["_store_join"] == "left_only").sum()
        )
        integrated = integrated.drop(columns=["_store_join"])

        if len(integrated) != sales_rows:
            raise ValueError(
                "Join unexpectedly changed the transaction count: "
                f"{sales_rows} -> {len(integrated)}"
            )

        integrated = (
            integrated
            .sort_values(["Date", "TransactionID"])
            .reset_index(drop=True)
        )

        output = (
            self.config.integrated_dir
            / self.config.integrated_file
        )
        integrated.to_csv(output, index=False)

        pd.DataFrame(
            [
                {
                    "metric": "sales_rows_before_join",
                    "value": sales_rows,
                },
                {
                    "metric": "integrated_rows",
                    "value": len(integrated),
                },
                {
                    "metric": "unmatched_customers",
                    "value": unmatched_customers,
                },
                {
                    "metric": "unmatched_products",
                    "value": unmatched_products,
                },
                {
                    "metric": "unmatched_stores",
                    "value": unmatched_stores,
                },
                {
                    "metric": "final_columns",
                    "value": len(integrated.columns),
                },
            ]
        ).to_csv(
            self.config.integrated_dir / "join_report.csv",
            index=False,
        )

        self.logger.info(
            "Join completed: %d rows, %d columns",
            len(integrated),
            len(integrated.columns),
        )
        return str(output)


class IntegratedDataValidator:
    """Run final quality checks before business analysis."""

    REQUIRED_COLUMNS = [
        "TransactionID",
        "Date",
        "CustomerID",
        "ProductID",
        "StoreID",
        "Quantity",
        "UnitPrice",
        "TotalAmount",
        "Category",
        "StoreName",
        "ProductName",
    ]

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("validation")

    def run(self) -> str:
        self.logger.info("Starting final validation")

        path = (
            self.config.integrated_dir
            / self.config.integrated_file
        )
        df = pd.read_csv(path, parse_dates=["Date"])

        DataUtils.require_columns(
            df,
            self.REQUIRED_COLUMNS,
            path.name,
        )

        expected_total = (
            df["Quantity"].astype(float)
            * df["UnitPrice"].astype(float)
        ).round(2)

        checks = [
            {
                "check": "dataset_not_empty",
                "value": len(df),
                "passed": len(df) > 0,
            },
            {
                "check": "duplicate_transaction_ids",
                "value": int(df["TransactionID"].duplicated().sum()),
                "passed": int(df["TransactionID"].duplicated().sum()) == 0,
            },
            {
                "check": "missing_required_values",
                "value": int(
                    df[self.REQUIRED_COLUMNS]
                    .isna()
                    .sum()
                    .sum()
                ),
                "passed": int(
                    df[self.REQUIRED_COLUMNS]
                    .isna()
                    .sum()
                    .sum()
                ) == 0,
            },
            {
                "check": "quantity_must_be_positive",
                "value": int((df["Quantity"] <= 0).sum()),
                "passed": int((df["Quantity"] <= 0).sum()) == 0,
            },
            {
                "check": "unitprice_must_be_positive",
                "value": int((df["UnitPrice"] <= 0).sum()),
                "passed": int((df["UnitPrice"] <= 0).sum()) == 0,
            },
            {
                "check": "revenue_formula_mismatch",
                "value": int(
                    (
                        (expected_total - df["TotalAmount"])
                        .abs()
                        > 0.01
                    ).sum()
                ),
                "passed": int(
                    (
                        (expected_total - df["TotalAmount"])
                        .abs()
                        > 0.01
                    ).sum()
                ) == 0,
            },
        ]

        report = pd.DataFrame(checks)
        output = self.config.integrated_dir / "validation_report.csv"
        report.to_csv(output, index=False)

        failed = report.loc[~report["passed"], "check"].tolist()
        if failed:
            raise ValueError(
                "Integrated dataset validation failed: "
                + ", ".join(failed)
            )

        self.logger.info("Validation passed")
        return str(output)
