"""Automatic discovery and loading of Excel and CSV cold-chain datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import load_config, resolve_path


@dataclass
class DiscoveredSheet:
    """Metadata describing a discovered Excel sheet or CSV table."""

    source_file: Path
    sheet_name: str
    role: Optional[str]
    n_rows: int
    n_cols: int
    columns: List[str]
    excluded: bool = False


def _is_excluded_sheet(sheet_name: str, exclude_substrings: List[str]) -> bool:
    upper = sheet_name.upper()
    return any(sub.upper() in upper for sub in exclude_substrings)


def _match_role(
    sheet_name: str, columns: List[str], expected_roles: Dict[str, Dict[str, Any]]
) -> Optional[str]:
    col_set = set(columns)
    for role, spec in expected_roles.items():
        req_cols = set(spec.get("required_columns", []))
        if req_cols and req_cols.issubset(col_set):
            return role
    for role, spec in expected_roles.items():
        hints = [h.lower() for h in spec.get("sheet_name_hints", [])]
        if sheet_name.lower() in hints:
            return role
    return None


def discover_and_load_datasets(
    raw_dir: str | Path | None = None,
    config: Dict[str, Any] | None = None,
    include_excluded: bool = False,
) -> Dict[str, Any]:
    """Discover all Excel and CSV datasets in the raw data folder and load them by schema role.

    Returns a dictionary containing:
      - ``tables``: mapping of role name -> DataFrame (for matched datasets)
      - ``unassigned``: mapping of identifier -> DataFrame (for any additional non-excluded tables)
      - ``catalog``: list of DiscoveredSheet records documenting every discovered sheet/file
    """
    cfg = config or load_config()
    raw_path = resolve_path(raw_dir or cfg["paths"]["raw_data_dir"], cfg)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")

    ds_cfg = cfg.get("datasets", {})
    exclude_substrings = ds_cfg.get("exclude_sheet_substrings", [])
    expected_roles = ds_cfg.get("expected_roles", {})

    excel_files = sorted(raw_path.glob(ds_cfg.get("excel_glob", "*.xlsx")))
    csv_files = sorted(raw_path.glob(ds_cfg.get("csv_glob", "*.csv")))

    tables: Dict[str, pd.DataFrame] = {}
    unassigned: Dict[str, pd.DataFrame] = {}
    catalog: List[DiscoveredSheet] = []

    for xlsx_path in excel_files:
        if xlsx_path.name.startswith("~$"):
            continue
        xl = pd.ExcelFile(xlsx_path, engine="openpyxl")
        for sheet in xl.sheet_names:
            excluded = _is_excluded_sheet(sheet, exclude_substrings)
            df = xl.parse(sheet)
            role = None if excluded else _match_role(sheet, list(df.columns), expected_roles)
            catalog.append(
                DiscoveredSheet(
                    source_file=xlsx_path,
                    sheet_name=sheet,
                    role=role,
                    n_rows=len(df),
                    n_cols=len(df.columns),
                    columns=list(df.columns),
                    excluded=excluded,
                )
            )
            if excluded and not include_excluded:
                continue
            if role and role not in tables:
                tables[role] = df
            else:
                unassigned[f"{xlsx_path.name}::{sheet}"] = df

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        role = _match_role(csv_path.stem, list(df.columns), expected_roles)
        catalog.append(
            DiscoveredSheet(
                source_file=csv_path,
                sheet_name=csv_path.stem,
                role=role,
                n_rows=len(df),
                n_cols=len(df.columns),
                columns=list(df.columns),
                excluded=False,
            )
        )
        if role and role not in tables:
            tables[role] = df
        else:
            unassigned[csv_path.name] = df

    return {"tables": tables, "unassigned": unassigned, "catalog": catalog}
