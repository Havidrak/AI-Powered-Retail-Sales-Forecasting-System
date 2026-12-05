"""Read and normalize supported sales files without replacing missing facts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from xml.etree.ElementTree import ParseError
import zipfile

import numpy as np
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException
from xlrd import XLRDError

MAX_ROWS = 100_000
MAX_COLUMNS = 100
MAX_SHEETS = 24
SUPPORTED = {".csv", ".xlsx", ".xls"}
ALIASES = {
    "date": ("date", "orderdate", "transactiondate", "saledate", "salesdate", "invoicedate", "purchasedate", "timestamp", "datetime"),
    "revenue": ("revenue", "totalamount", "totalprice", "total", "salesamount", "netsales", "amount", "sales"),
    "unit_price": ("unitprice", "priceperunit", "sellingprice", "price"),
    "quantity": ("quantitysold", "quantity", "unitssold", "qty", "units", "pieces"),
    "product": ("product", "productname", "sku", "item", "itemname", "description"),
    "category": ("productcategory", "category", "department"),
    "customer": ("customerid", "custid", "clientid", "userid", "accountid"),
    "order": ("invoiceno", "invoiceid", "orderid", "transactionid", "receiptid"),
    "stock": ("currentstock", "stockonhand", "onhand", "stock", "inventorylevel"),
}


class DataError(ValueError):
    """An unsupported input or an unavailable dashboard prerequisite."""


@dataclass
class SalesDataset:
    rows: pd.DataFrame
    columns: list[str]
    profiles: list[dict]

    def daily(self, target: str) -> pd.Series:
        known = self.rows.dropna(subset=[target])
        if known.empty:
            raise DataError(f"No dated {target} values were found.")
        daily = known.groupby("date")[target].sum().sort_index()
        if (daily.index[-1] - daily.index[0]).days > 36525:
            raise DataError("The sales date range exceeds 100 years.")
        return daily.asfreq("D", fill_value=0.0)


def columns_for(frame: pd.DataFrame) -> dict[str, str]:
    columns = {re.sub(r"[^a-z0-9]", "", str(column).lower()): column for column in frame.columns}
    return {key: columns[alias] for key, aliases in ALIASES.items()
            if (alias := next((alias for alias in aliases if alias in columns), None))}


def numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
    else:
        normalized = (series.astype("string").str.strip().str.replace(r"^(?:RM|[$£€])\s*", "", regex=True)
                      .str.replace(",", "", regex=False)
                      .str.replace(r"^\((.+)\)$", r"-\1", regex=True))
        values = pd.to_numeric(normalized, errors="coerce")
    return values.astype(float).where(lambda column: np.isfinite(column) & column.abs().le(10**12))


def dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        result = pd.to_datetime(series, errors="coerce", utc=True)
    else:
        # Interpret ISO first so a day-first setting cannot swap its month/day.
        text = series.astype("string").str.strip()
        iso = text.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", na=False)
        us = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
        first, second = (pd.to_numeric(us[key], errors="coerce") for key in (0, 1))
        dayfirst = not (second.gt(12).any() and not first.gt(12).any())
        result = pd.to_datetime(text, format="mixed", dayfirst=dayfirst, errors="coerce", utc=True)
        result.loc[iso] = pd.to_datetime(text[iso], format="mixed", dayfirst=False, errors="coerce", utc=True)
        serial = pd.to_numeric(text.where(text.str.fullmatch(r"\d{5}(?:\.\d+)?", na=False)), errors="coerce")
        valid_serial = serial.between(20000, 80000)
        result.loc[valid_serial] = pd.to_datetime(serial[valid_serial], unit="D", origin="1899-12-30", utc=True)
    return result.dt.tz_convert(None).dt.normalize()


def read_sales_sheets(path: Path) -> dict[str, pd.DataFrame]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise DataError("Use a CSV, XLSX or XLS sales file.")
    try:
        if suffix == ".csv":
            # Stop after one row over the limit and avoid type inference for IDs.
            return {"CSV": pd.read_csv(path, nrows=MAX_ROWS + 1, dtype="string")}
        if suffix == ".xlsx":
            with zipfile.ZipFile(path) as archive:
                entries = archive.infolist()
                if len(entries) > 2000 or sum(entry.file_size for entry in entries) > 128 * 1024 * 1024:
                    raise DataError("This workbook expands beyond the supported size.")
        with pd.ExcelFile(path, engine="openpyxl" if suffix == ".xlsx" else "xlrd") as workbook:
            if len(workbook.sheet_names) > MAX_SHEETS:
                raise DataError(f"Use at most {MAX_SHEETS} worksheets.")
            sheets = {}
            input_rows = 0
            for name in workbook.sheet_names:
                sheet = workbook.parse(name, nrows=MAX_ROWS - input_rows + 1)
                if len(sheet.columns) > MAX_COLUMNS:
                    raise DataError(f"Use up to {MAX_COLUMNS} columns.")
                input_rows += len(sheet)
                if input_rows > MAX_ROWS:
                    raise DataError(f"Use up to {MAX_ROWS:,} rows across all worksheets.")
                sheets[name] = sheet
            return sheets
    except DataError:
        raise
    except ImportError as error:
        raise DataError("The Excel reader is unavailable. Install the project requirements.") from error
    except (OSError, EOFError, UnicodeError, ValueError, zipfile.BadZipFile,
            InvalidFileException, XLRDError, ParseError, KeyError, IndexError) as error:
        raise DataError("The file could not be read as a sales table.") from error


def prepare_sales(sheets: dict[str, pd.DataFrame]) -> SalesDataset:
    clean_frames = []
    profiles = []
    signatures: set[tuple[str, ...]] = set()
    for name, frame in sheets.items():
        if len(frame) > MAX_ROWS or len(frame.columns) > MAX_COLUMNS:
            raise DataError(f"Use up to {MAX_ROWS:,} rows and {MAX_COLUMNS} columns.")
        mapping = columns_for(frame)
        duplicate = frame.duplicated()
        missing = frame.isna().sum()
        profile = {
            "sheet": name, "rows": len(frame), "columns": len(frame.columns),
            "missing_cells": int(missing.sum()), "duplicates": int(duplicate.sum()),
            "missing_by_column": {str(k): int(v) for k, v in missing.items() if v},
            "accepted": 0, "invalid_dates": None, "missing_revenue": None,
        }
        profiles.append(profile)
        if "date" not in mapping or not ("revenue" in mapping or {"quantity", "unit_price"} <= mapping.keys()):
            continue
        signatures.add(tuple(sorted(mapping)))
        clean = pd.DataFrame(index=frame.index)
        for name_key in ("revenue", "quantity", "unit_price", "stock"):
            clean[name_key] = numeric(frame[mapping[name_key]]) if name_key in mapping else np.nan
        clean["revenue"] = clean["revenue"].fillna(clean["quantity"] * clean["unit_price"])
        clean["date"] = dates(frame[mapping["date"]])
        for name_key in ("product", "category", "customer", "order"):
            clean[name_key] = (frame[mapping[name_key]].astype("string").str.strip().replace("", pd.NA)
                               if name_key in mapping else pd.NA)
        profile["invalid_dates"] = int(clean["date"].isna().sum())
        profile["missing_revenue"] = int(clean["revenue"].isna().sum())
        valid = clean.loc[~duplicate].dropna(subset=["date", "revenue"]).sort_values("date", kind="stable")
        # Order identifiers may repeat across worksheets. The date disambiguates
        # daily register IDs without exporting customer or order identifiers.
        clean_frames.append(valid)
        profile["accepted"] = len(valid)
    if len(signatures) > 1:
        raise DataError("The workbook contains incompatible sales sheets. Upload each schema separately.")
    if not clean_frames or not any(len(frame) for frame in clean_frames):
        raise DataError("No usable sales rows. Include a date and a total, or quantity and unit price.")
    combined = pd.concat(clean_frames, ignore_index=True).sort_values("date", kind="stable")
    if (combined["date"].max() - combined["date"].min()).days > 36525:
        raise DataError("The sales date range exceeds 100 years.")
    return SalesDataset(combined, list(dict.fromkeys(str(column) for frame in sheets.values() for column in frame.columns)), profiles)


def load_sales(path: str | Path) -> SalesDataset:
    return prepare_sales(read_sales_sheets(Path(path)))
