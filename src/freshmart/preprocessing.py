from __future__ import annotations

from typing import Any

import pandas as pd

from .common import DataUtils, LOGGER
from .config import PipelineConfig


class FreshMartPreprocessor:
    """Clean FreshMart master data and monthly transaction files."""

    CUSTOMER_COLUMNS = [
        "CustomerID",
        "CustomerName",
        "Gender",
        "City",
    ]

    PRODUCT_COLUMNS = [
        "ProductID",
        "ProductName",
        "Category",
        "StandardPrice",
    ]

    STORE_COLUMNS = [
        "StoreID",
        "StoreName",
        "City",
        "Region",
    ]

    SALES_COLUMNS = [
        "TransactionID",
        "Date",
        "CustomerID",
        "ProductID",
        "StoreID",
        "Quantity",
        "UnitPrice",
    ]

    # Extend these mappings after inspecting future profiling results.
    GENDER_MAP = {
        "m": "Male",
        "male": "Male",
        "f": "Female",
        "female": "Female",
    }

    CATEGORY_MAP = {
        "beverage": "Beverages",
        "beverages": "Beverages",
    }

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = LOGGER.getChild("preprocessing")

    def preprocess_customers(
        self,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        path = self.config.raw_dir / self.config.customers_file
        df = pd.read_csv(path)

        DataUtils.require_columns(
            df,
            self.CUSTOMER_COLUMNS,
            path.name,
        )

        rows_before = len(df)

        df["CustomerID"] = (
            DataUtils.clean_string(df["CustomerID"])
            .str.upper()
        )
        df = df[df["CustomerID"].notna()].copy()
        df = df.drop_duplicates(
            subset=["CustomerID"],
            keep="first",
        )

        df["CustomerName"] = (
            DataUtils.clean_string(df["CustomerName"])
            .fillna("Unknown")
        )

        gender = DataUtils.clean_string(df["Gender"]).str.lower()
        df["Gender"] = gender.map(self.GENDER_MAP).fillna("Unknown")

        df["City"] = (
            DataUtils.clean_string(df["City"])
            .str.title()
            .fillna("Unknown")
        )

        output = self.config.processed_dir / self.config.customers_file
        df.to_csv(output, index=False)

        return df, {
            "dataset": path.name,
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": rows_before - len(df),
        }

    def preprocess_products(
        self,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        path = self.config.raw_dir / self.config.products_file
        df = pd.read_csv(path)

        DataUtils.require_columns(
            df,
            self.PRODUCT_COLUMNS,
            path.name,
        )

        rows_before = len(df)

        df["ProductID"] = (
            DataUtils.clean_string(df["ProductID"])
            .str.upper()
        )
        df = df[df["ProductID"].notna()].copy()
        df = df.drop_duplicates(
            subset=["ProductID"],
            keep="first",
        )

        df["ProductName"] = (
            DataUtils.clean_string(df["ProductName"])
            .fillna("Unknown")
        )

        category = DataUtils.clean_string(df["Category"]).str.lower()
        mapped = category.map(self.CATEGORY_MAP)
        df["Category"] = (
            mapped.fillna(category.str.title())
            .fillna("Unknown")
        )

        df["StandardPrice"] = pd.to_numeric(
            df["StandardPrice"],
            errors="coerce",
        )
        df.loc[df["StandardPrice"] <= 0, "StandardPrice"] = pd.NA
        df = df.dropna(subset=["StandardPrice"]).copy()

        output = self.config.processed_dir / self.config.products_file
        df.to_csv(output, index=False)

        return df, {
            "dataset": path.name,
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": rows_before - len(df),
        }

    def preprocess_stores(
        self,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        path = self.config.raw_dir / self.config.stores_file
        df = pd.read_csv(path)

        DataUtils.require_columns(
            df,
            self.STORE_COLUMNS,
            path.name,
        )

        rows_before = len(df)

        df["StoreID"] = (
            DataUtils.clean_string(df["StoreID"])
            .str.upper()
        )
        df = df[df["StoreID"].notna()].copy()
        df = df.drop_duplicates(
            subset=["StoreID"],
            keep="first",
        )

        df["StoreName"] = (
            DataUtils.clean_string(df["StoreName"])
            .fillna("Unknown")
        )
        df["City"] = (
            DataUtils.clean_string(df["City"])
            .str.title()
            .fillna("Unknown")
        )
        df["Region"] = (
            DataUtils.clean_string(df["Region"])
            .str.title()
            .fillna("Unknown")
        )

        output = self.config.processed_dir / self.config.stores_file
        df.to_csv(output, index=False)

        return df, {
            "dataset": path.name,
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": rows_before - len(df),
        }

    def preprocess_sales_file(
        self,
        filename: str,
        expected_year: int,
        expected_month: int,
        customers: pd.DataFrame,
        products: pd.DataFrame,
        stores: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        path = self.config.raw_dir / filename
        df = pd.read_csv(path)

        DataUtils.require_columns(
            df,
            self.SALES_COLUMNS,
            path.name,
        )

        rows_before = len(df)
        report: dict[str, Any] = {
            "dataset": filename,
            "rows_before": rows_before,
        }

        # Standardize identifiers.
        for column in [
            "TransactionID",
            "CustomerID",
            "ProductID",
            "StoreID",
        ]:
            df[column] = (
                DataUtils.clean_string(df[column])
                .str.upper()
            )

        # Remove exact duplicate rows first.
        exact_duplicates = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()
        report["exact_duplicates_removed"] = exact_duplicates

        # TransactionID should be unique.
        tx_duplicates = int(
            df.duplicated(
                subset=["TransactionID"],
                keep="first",
            ).sum()
        )
        df = df.drop_duplicates(
            subset=["TransactionID"],
            keep="first",
        ).copy()
        report["duplicate_transaction_ids_removed"] = tx_duplicates

        # Mixed/inconsistent dates.
        df["Date"] = DataUtils.parse_expected_month_dates(
            df["Date"],
            expected_year,
            expected_month,
        )

        invalid_date_mask = df["Date"].isna()
        report["invalid_dates_removed"] = int(invalid_date_mask.sum())
        df = df[~invalid_date_mask].copy()

        wrong_month_mask = ~(
            (df["Date"].dt.year == expected_year)
            & (df["Date"].dt.month == expected_month)
        )
        report["wrong_month_dates_removed"] = int(wrong_month_mask.sum())
        df = df[~wrong_month_mask].copy()
        df["Date"] = df["Date"].dt.normalize()

        # Missing IDs cannot be reliably imputed.
        critical_id_columns = [
            "TransactionID",
            "CustomerID",
            "ProductID",
            "StoreID",
        ]
        missing_id_mask = df[critical_id_columns].isna().any(axis=1)
        report["missing_critical_ids_removed"] = int(missing_id_mask.sum())
        df = df[~missing_id_mask].copy()

        # Foreign-key validation against cleaned master tables.
        valid_customers = set(customers["CustomerID"])
        valid_products = set(products["ProductID"])
        valid_stores = set(stores["StoreID"])

        invalid_customer = ~df["CustomerID"].isin(valid_customers)
        report["invalid_customer_ids_removed"] = int(invalid_customer.sum())
        df = df[~invalid_customer].copy()

        invalid_product = ~df["ProductID"].isin(valid_products)
        report["invalid_product_ids_removed"] = int(invalid_product.sum())
        df = df[~invalid_product].copy()

        invalid_store = ~df["StoreID"].isin(valid_stores)
        report["invalid_store_ids_removed"] = int(invalid_store.sum())
        df = df[~invalid_store].copy()

        # Quantity cleaning + product-level median imputation.
        df["Quantity"] = pd.to_numeric(
            df["Quantity"],
            errors="coerce",
        )
        df.loc[df["Quantity"] <= 0, "Quantity"] = pd.NA

        report["quantity_missing_before_imputation"] = int(
            df["Quantity"].isna().sum()
        )

        product_quantity_median = (
            df.groupby("ProductID")["Quantity"]
            .transform("median")
        )
        df["Quantity"] = df["Quantity"].fillna(product_quantity_median)

        overall_quantity_median = df["Quantity"].median()
        if pd.notna(overall_quantity_median):
            df["Quantity"] = df["Quantity"].fillna(
                overall_quantity_median
            )

        df["Quantity"] = df["Quantity"].round().astype("Int64")

        # UnitPrice cleaning + master-product price imputation.
        df["UnitPrice"] = pd.to_numeric(
            df["UnitPrice"],
            errors="coerce",
        )
        df.loc[df["UnitPrice"] <= 0, "UnitPrice"] = pd.NA

        report["unitprice_missing_before_imputation"] = int(
            df["UnitPrice"].isna().sum()
        )

        standard_price_map = (
            products
            .set_index("ProductID")["StandardPrice"]
        )
        df["UnitPrice"] = df["UnitPrice"].fillna(
            df["ProductID"].map(standard_price_map)
        )

        # Final critical-value check.
        critical_columns = [
            "TransactionID",
            "Date",
            "CustomerID",
            "ProductID",
            "StoreID",
            "Quantity",
            "UnitPrice",
        ]
        remaining_missing = df[critical_columns].isna().any(axis=1)
        report["remaining_missing_rows_removed"] = int(
            remaining_missing.sum()
        )
        df = df[~remaining_missing].copy()

        # Revenue.
        df["UnitPrice"] = df["UnitPrice"].astype(float).round(2)
        df["TotalAmount"] = (
            df["Quantity"].astype(float)
            * df["UnitPrice"]
        ).round(2)

        # Traceability fields are useful for audits and Airflow.
        df["SourceFile"] = filename
        df["SourceYear"] = expected_year
        df["SourceMonth"] = expected_month

        df = (
            df.sort_values(["Date", "TransactionID"])
            .reset_index(drop=True)
        )

        report["rows_after"] = len(df)
        report["total_rows_removed"] = rows_before - len(df)

        output = self.config.processed_dir / filename
        df.to_csv(output, index=False)

        return df, report

    def run(self) -> str:
        self.logger.info("Starting preprocessing")

        reports: list[dict[str, Any]] = []

        customers, report = self.preprocess_customers()
        reports.append(report)

        products, report = self.preprocess_products()
        reports.append(report)

        stores, report = self.preprocess_stores()
        reports.append(report)

        for filename, (year, month) in self.config.monthly_sales.items():
            self.logger.info("Preprocessing %s", filename)
            _, report = self.preprocess_sales_file(
                filename=filename,
                expected_year=year,
                expected_month=month,
                customers=customers,
                products=products,
                stores=stores,
            )
            reports.append(report)

        report_path = self.config.processed_dir / "cleaning_report.csv"
        pd.DataFrame(reports).to_csv(
            report_path,
            index=False,
        )

        self.logger.info("Preprocessing completed")
        return str(report_path)
