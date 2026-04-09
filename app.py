from __future__ import annotations

import io
import os
from dataclasses import asdict

import pandas as pd
import streamlit as st

from src.gemma_sentiment import GemmaSentimentClassifier
from src.scrape import scrape_reviews


st.set_page_config(
    page_title="Review Sentiment Analyzer (Gemma 3 270M)",
    page_icon="🧾",
    layout="wide",
)


def _badge(label: str) -> str:
    if label == "positive":
        return "✅ Positive"
    if label == "negative":
        return "❌ Negative"
    return "➖ Neutral"


@st.cache_resource(show_spinner=False)
def _load_model(model_name_or_path: str, torch_dtype: str):
    return GemmaSentimentClassifier(model_name_or_path, torch_dtype=torch_dtype)


st.title("Product Review Sentiment Analyzer")
st.caption("Scrape reviews from Amazon/Flipkart and classify with **Gemma 3 270M** (label + short explanation).")

with st.sidebar:
    st.subheader("Model")
    model_name = st.text_input("Model name / path", value=os.environ.get("MODEL_NAME", "google/gemma-3-270m"))
    torch_dtype = st.selectbox("Torch dtype", ["fp32", "fp16", "bf16"], index=0)

    st.divider()
    st.subheader("Scraping")
    pages = st.slider("Pages to scrape", min_value=1, max_value=10, value=2)
    max_reviews = st.slider("Max reviews", min_value=10, max_value=200, value=60, step=10)
    use_selenium = st.toggle("Use Selenium fallback (if blocked)", value=False)
    selenium_headless = st.toggle("Selenium headless", value=True, disabled=not use_selenium)

    st.divider()
    st.subheader("Batch settings")
    run_limit = st.slider("Classify first N reviews", min_value=5, max_value=200, value=30, step=5)


tab_scrape, tab_upload = st.tabs(["Scrape & Classify", "Upload CSV & Classify"])

with tab_scrape:
    url = st.text_input(
        "Amazon/Flipkart product (or review) URL",
        placeholder="Paste a product URL from amazon.in or flipkart.com",
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        scrape_btn = st.button("Scrape reviews", type="primary", use_container_width=True)
    with col_b:
        classify_btn = st.button("Classify scraped reviews", use_container_width=True)

    if scrape_btn and url.strip():
        with st.spinner("Scraping reviews..."):
            try:
                result = scrape_reviews(
                    url.strip(),
                    pages=pages,
                    max_reviews=max_reviews,
                    use_selenium_fallback=use_selenium,
                    selenium_headless=selenium_headless,
                )
                st.session_state["scraped_reviews"] = result.reviews
                st.session_state["scrape_warnings"] = result.warnings
                st.success(f"Scraped {len(result.reviews)} reviews.")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))

    scraped = st.session_state.get("scraped_reviews", [])
    warnings = st.session_state.get("scrape_warnings", [])
    if warnings:
        with st.expander("Scraping warnings"):
            for w in warnings:
                st.warning(w)

    if scraped:
        st.subheader("Scraped reviews")
        df = pd.DataFrame([asdict(r) for r in scraped])
        st.dataframe(df[["source", "rating", "title", "text", "author", "date", "url"]], use_container_width=True, hide_index=True)

        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button("Download scraped CSV", data=buf.getvalue(), file_name="scraped_reviews.csv", mime="text/csv")

    if classify_btn:
        if not scraped:
            st.info("Scrape reviews first.")
        else:
            with st.spinner("Loading model (first time can take a bit)..."):
                clf = _load_model(model_name, torch_dtype)

            to_run = scraped[: min(run_limit, len(scraped))]
            rows = []
            progress = st.progress(0)
            for i, r in enumerate(to_run, start=1):
                res = clf.predict(f"{r.title}\n{r.text}".strip())
                rows.append(
                    {
                        "badge": _badge(res.label),
                        "label": res.label,
                        "explanation": res.explanation,
                        "rating": r.rating,
                        "title": r.title,
                        "text": r.text,
                        "source": r.source,
                    }
                )
                progress.progress(i / len(to_run))

            out_df = pd.DataFrame(rows)
            st.subheader("Predictions")
            st.dataframe(out_df, use_container_width=True, hide_index=True)

            out_buf = io.StringIO()
            out_df.to_csv(out_buf, index=False)
            st.download_button("Download predictions CSV", data=out_buf.getvalue(), file_name="predictions.csv", mime="text/csv")


with tab_upload:
    st.caption("Upload a CSV with a `text` column (and optional `title`). The app will classify each row.")
    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        if "text" not in df.columns:
            st.error("CSV must contain a `text` column.")
        else:
            st.write("Preview")
            st.dataframe(df.head(20), use_container_width=True, hide_index=True)

            if st.button("Classify uploaded CSV", type="primary"):
                with st.spinner("Loading model..."):
                    clf = _load_model(model_name, torch_dtype)

                rows = []
                n = min(run_limit, len(df))
                progress = st.progress(0)
                for i in range(n):
                    title = str(df.loc[i, "title"]) if "title" in df.columns and pd.notna(df.loc[i, "title"]) else ""
                    text = str(df.loc[i, "text"])
                    res = clf.predict(f"{title}\n{text}".strip())
                    rows.append(
                        {
                            "badge": _badge(res.label),
                            "label": res.label,
                            "explanation": res.explanation,
                        }
                    )
                    progress.progress((i + 1) / n)

                pred_df = pd.concat([df.head(n).reset_index(drop=True), pd.DataFrame(rows)], axis=1)
                st.subheader("Predictions")
                st.dataframe(pred_df, use_container_width=True, hide_index=True)

                out_buf = io.StringIO()
                pred_df.to_csv(out_buf, index=False)
                st.download_button("Download labeled CSV", data=out_buf.getvalue(), file_name="labeled_reviews.csv", mime="text/csv")

