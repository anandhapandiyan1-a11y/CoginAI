import re
import pandas as pd


def clean_markdown(text: str) -> str:
    """Remove malformed Markdown artifacts and keep the response presentation clean."""
    if not text:
        return ""

    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)

    # Remove standalone or orphaned bold markers, which often appear after LLM truncation.
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped in {"**", "***", "****"}:
            continue
        line = re.sub(r"^[ \t]*\*{2,3}[ \t]*$", "", line)
        lines.append(line)
    text = "\n".join(lines)

    # If there is an unmatched bold delimiter, close or remove it consistently.
    if text.count("**") % 2:
        text = text.rsplit("**", 1)[0]

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def detect_currency_columns(df: pd.DataFrame) -> list:
    """Detect columns that likely represent currency or monetary values."""
    currency_terms = ("currency", "usd", "dollar", "price", "cost", "revenue", "sales", "amount", "income", "total", "margin")
    return [
        col for col in df.columns
        if any(term in str(col).lower() for term in currency_terms)
        and pd.api.types.is_numeric_dtype(df[col])
    ]


def format_number(value, df: pd.DataFrame, column: str = "") -> str:
    """Format a number as currency only for an explicitly identified currency column."""
    number = float(value)
    currency_columns = detect_currency_columns(df)
    is_explicit_usd = column.lower() in {c.lower() for c in currency_columns} and any(
        term in column.lower() for term in ("usd", "dollar", "currency")
    )
    if is_explicit_usd:
        return f"${number:,.2f}"
    return f"{number:,.2f}".rstrip("0").rstrip(".")


def normalize_currency_output(text: str, df: pd.DataFrame) -> str:
    """Do not invent dollar signs unless the dataset explicitly has a USD/dollar column."""
    has_explicit_currency = any(
        term in str(col).lower()
        for col in detect_currency_columns(df)
        for term in ("usd", "dollar", "currency")
    )
    if has_explicit_currency:
        return clean_markdown(text)

    text = clean_markdown(text)
    return text.replace("$", "")
