import os
from dotenv import load_dotenv
import ollama
from google import genai
import re
import pandas as pd
from core.response_utils import clean_markdown, normalize_currency_output

load_dotenv()


class BusinessAgent:

  def __init__(self, model_name="gemini-3.8-flash", local_model="llama3"):
    self.model_name = model_name
    self.local_model = local_model
    self.client = None
    self.model_error = None

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
      try:
        self.client = genai.Client(api_key=api_key)
      except Exception as e:
        self.model_error = str(e)
    else:
      self.model_error = "API Key Missing"

  def _build_dataset_context(self, df):
    num_rows = len(df)
    num_cols = len(df.columns)
    cols = list(df.columns)

    numeric = df.select_dtypes(include="number")
    numeric_summary = {}
    for col in numeric.columns:
      series = numeric[col].dropna()
      if not series.empty:
        numeric_summary[str(col)] = {
          "count": int(series.count()),
          "mean": round(float(series.mean()), 2),
          "min": round(float(series.min()), 2),
          "max": round(float(series.max()), 2),
          "sum": round(float(series.sum()), 2),
        }

    categorical_summary = {}
    for col in df.select_dtypes(include=["object", "category", "bool"]).columns:
      top = df[col].dropna().value_counts().head(5)
      if not top.empty:
        categorical_summary[str(col)] = top.to_dict()

    context = f"""
- Dataset Rows: {num_rows:,}
- Dataset Columns ({num_cols}): {cols}
- Numeric Summary: {numeric_summary}
- Top Categorical Values: {categorical_summary}
- Top 5 Raw Rows: {df.head(5).to_dict(orient='records')}
"""
    return context

  def generate_strategic_analysis(self, df):
    context = self._build_dataset_context(df)
    prompt = f"""
        You are CoginAI, an Elite Enterprise Business Intelligence & Senior Strategy Agent.
        Analyze the following business dataset context and provide an executive-level strategic report.

        ### Dataset Context:
        {context}

        ### Instructions:
        Format your response cleanly in Markdown using structured sections:
        1. 🚀 Executive Growth & Performance Trends
        2. ⚠️ Operational Bottlenecks & Strategic Risks
        3. 🎯 Top 3 Actionable Strategic Recommendations
        Keep the tone executive, crisp, and direct.
        """

    if self.client and not self.model_error:
      try:
        response = self.client.models.generate_content(
            model=self.model_name, contents=prompt
        )
        return normalize_currency_output(response.text, df)
      except Exception as e:
        error_str = str(e)
        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
          pass
        else:
          return f"⚠️ **Gemini Error**: {error_str}"

    try:
      response = ollama.chat(
          model=self.local_model,
          messages=[{"role": "user", "content": prompt}],
      )
      return (
          "⚠️ *Cloud API Quota Exceeded. Automatically switched to Local Ollama"
          f" ({self.local_model}):*\n\n" + normalize_currency_output(response["message"]["content"], df)
      )
    except Exception as local_err:
      return self._get_fallback_analysis(
          df=df,
          note=f"⚠️ Both Cloud and Local LLM failed. Error: {str(local_err)}"
      )

  def _find_matching_column(self, df, query, numeric_only=False):
    candidates = df.select_dtypes(include="number").columns if numeric_only else df.columns
    query_words = set(re.findall(r"[a-z0-9]+", str(query).lower()))
    for col in candidates:
      col_words = set(re.findall(r"[a-z0-9]+", str(col).lower().replace("_", " ")))
      if str(col).lower() in str(query).lower() or col_words.intersection(query_words):
        return col
    return None

  def _deterministic_answer(self, df, user_query):
    query = str(user_query).lower().strip()
    if not query:
      return "Please enter a question about this dataset."

    if any(word in query for word in ("how many rows", "number of rows", "row count", "records")):
      return f"The dataset contains **{len(df):,} rows** and **{len(df.columns)} columns**."

    numeric_col = self._find_matching_column(df, query, numeric_only=True)

    if any(word in query for word in ("average", "mean")):
      if numeric_col:
        value = df[numeric_col].dropna().mean()
        return f"The average {numeric_col.replace('_', ' ')} is **{value:,.2f}**."

    if any(word in query for word in ("sum", "total", "revenue", "sales")):
      if numeric_col:
        value = df[numeric_col].dropna().sum()
        return f"The total {numeric_col.replace('_', ' ')} is **{value:,.2f}**."

    if any(word in query for word in ("maximum", "highest", "largest", "top", "best", "which")):
      if numeric_col:
        idx = df[numeric_col].idxmax()
        if pd.isna(idx):
          return f"No value is available for {numeric_col.replace('_', ' ')}."
        row = df.loc[idx].to_dict()
        return f"The highest {numeric_col.replace('_', ' ')} is **{df.loc[idx, numeric_col]:,.2f}**.\n\nTop matching row: `{row}`"

    if any(word in query for word in ("minimum", "lowest", "smallest")):
      if numeric_col:
        idx = df[numeric_col].idxmin()
        if pd.isna(idx):
          return f"No value is available for {numeric_col.replace('_', ' ')}."
        return f"The lowest {numeric_col.replace('_', ' ')} is **{df.loc[idx, numeric_col]:,.2f}**."

    if "correlation" in query:
      numeric = df.select_dtypes(include="number")
      if numeric.shape[1] >= 2:
        corr = numeric.corr()
        pairs = []
        for i, a in enumerate(corr.columns):
          for b in corr.columns[i + 1:]:
            value = corr.loc[a, b]
            if pd.notna(value):
              pairs.append((abs(float(value)), a, b, float(value)))
        if not pairs:
          return "There are not enough numeric columns to calculate correlation."
        _, a, b, value = sorted(pairs, reverse=True)[0]
        return f"The strongest correlation is between **{a}** and **{b}**: **{value:.3f}**."

    return None

  def answer_user_query(self, df, user_query):
    deterministic = self._deterministic_answer(df, user_query)
    if deterministic:
      return normalize_currency_output(deterministic, df)

    query_words = set(re.findall(r"[a-z0-9]+", str(user_query).lower()))
    column_words = set(re.findall(r"[a-z0-9]+", " ".join(map(str, df.columns)).lower().replace("_", " "))) 
    if not query_words.intersection(column_words):
      return "Indha dataset-la adhu pathi data illa. Please ask using a column or metric present in the uploaded dataset."

    context = self._build_dataset_context(df)
    prompt = f"""
You are CoginAI, an AI Business Intelligence Analyst.
Answer only from the real dataset context below. Do not invent facts or add unsupported values.
If the requested detail is not present, state exactly: Indha dataset-la adhu pathi data illa.

### Dataset Context:
{context}

### User Question:
"{user_query}"
"""

    if self.client and not self.model_error:
      try:
        response = self.client.models.generate_content(model=self.model_name, contents=prompt)
        return normalize_currency_output(response.text, df)
      except Exception:
        pass

    try:
      response = ollama.chat(model=self.local_model, messages=[{"role": "user", "content": prompt}])
      return normalize_currency_output(response["message"]["content"], df)
    except Exception:
      return "Indha dataset-la adhu pathi data illa. I could not verify that detail from the uploaded dataset."

  def _get_fallback_analysis(self, df=None, note=""):
    prefix = f"{note}\n\n" if note else ""
    if df is None or df.empty:
      return prefix + "# Executive Summary\nNo dataset rows were available for analysis."

    numeric = df.select_dtypes(include="number")
    highlights = []
    for col in numeric.columns:
      series = numeric[col].dropna()
      if not series.empty:
        highlights.append(f"- **{col.replace('_', ' ').title()}**: total {series.sum():,.2f}, average {series.mean():,.2f}, range {series.min():,.2f}–{series.max():,.2f}")

    category_lines = []
    for col in df.select_dtypes(include=["object", "category", "bool"]).columns:
      top = df[col].dropna().value_counts().head(3)
      if not top.empty:
        category_lines.append(f"- **{col.replace('_', ' ').title()}** leaders: " + ", ".join(f"{idx} ({count})" for idx, count in top.items()))

    trend_text = "\n".join(highlights[:6]) or "- No numeric KPI columns were detected."
    category_text = "\n".join(category_lines[:4]) or "- No categorical dimension columns were detected."

    report = f"""# Executive Business Intelligence Summary

## 1. 🚀 Executive Growth & Performance Trends
{trend_text}

## 2. ⚠️ Bottleneck Reduction & Operational Risks
{category_text}
- Missing values: **{int(df.isna().sum().sum())}** across **{len(df):,}** rows; prioritize quality gaps before forecasting.

## 3. 🎯 Top 3 Actionable Recommendations
1. Focus resources on the strongest numeric KPI and leading category identified above.
2. Investigate low-performing segments and unusually high or low KPI ranges.
3. Set an owner and weekly threshold for the highest-impact numeric metric.
"""
    return clean_markdown(prefix + normalize_currency_output(report, df))