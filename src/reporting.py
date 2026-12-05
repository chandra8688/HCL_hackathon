"""Shared markdown reporting utilities."""

from __future__ import annotations

import pandas as pd


def df_to_markdown(df: pd.DataFrame, include_index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavored markdown table without external dependencies."""
    work = df.reset_index() if include_index else df.copy()
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in work.itertuples(index=False, name=None):
        cells = [str(v).replace("|", "\\|").replace("\n", " ") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
