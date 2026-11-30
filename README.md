# PS4: AI-Based Data Insights Assistant

Production-grade, modular automated EDA and executive insight generator for tabular CSV datasets using **NumPy**, **SciPy**, **Plotly**, **Streamlit**, and **Google Gemini**.

## Architecture (7-Stage Pipeline)

1. **Stage 01 — Load (`src/loader.py`):** Validates non-empty CSV ingestion and records initial dimensions $(n, k)$.
2. **Stage 02 — Clean (`src/loader.py`):** Deduplicates exact rows, coerces numeric strings safely, splits $k_{\text{num}}$ and $k_{\text{cat}}$, and builds `cleaning_audit` missingness flags.
3. **Stage 03 — Compute Mathematics (`src/stats_engine.py`):** Uses explicit NumPy and SciPy routines (`np.mean`, `np.var`, `np.std`, `np.median`, `np.percentile`, `np.corrcoef`, `scipy.stats.skew`, `scipy.stats.zscore`) for univariate metrics, Pearson correlations ($|r| \ge 0.6$), dual IQR + Z-score ($|Z| > 3.0$) outliers, and compact `JSON_EDA`.
4. **Stage 04 — Visualize (`src/visualizer.py`):** Builds interactive Plotly charts (annotated correlation heatmap, boxplots, histograms, OLS scatter trendline, and categorical bar chart).
5. **Stage 05 — Text Scoping (`docs/SRS.md`):** **Deliberately omitted.** NLP/TF-IDF vectorization is scoped out because PS4 is a structured tabular numerical/statistical EDA assistant; categorical features are profiled via frequency proportions ($p_k = \text{count}_k / n$).
6. **Stage 06 — LLM Structured Synthesis (`src/llm_insights.py`):** Sends only the row-free `JSON_EDA` summary to Gemini (`response_mime_type="application/json"`, `LLM_TEMPERATURE = 0.2`) using `GEMINI_API_KEY` from `.env`, returning a validated `JSON_REPORT`.
7. **Stage 07 — Executive Dashboard & Export (`src/main.py`):** Streamlit UI presenting KPI cards, summary tables, interactive charts, plain-English insight cards, and one-click export to `outputs/`.

## Project Layout

- `src/config.py` — Centralized mathematical constants and parameters (zero magic numbers elsewhere)
- `src/loader.py` — Stages 01–02 ingestion, cleaning, and schema audit
- `src/stats_engine.py` — Stage 03 NumPy/SciPy mathematics and `JSON_EDA` builder
- `src/visualizer.py` — Stage 04 Plotly visualizations and export helpers
- `src/llm_insights.py` — Stage 06 Gemini structured JSON synthesis with fallback handling
- `src/main.py` — Stage 07 Streamlit dashboard and report persistence
- `docs/variables.md` — Complete 5-kind variable classification table
- `docs/SRS.md` — Mathematical formulation, pipeline stages, and Stage 05 scoping decision
- `tests/test_pipeline.py` — Pytest suite covering cleaning, math, outliers, and LLM fallbacks

## Setup & Run Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure `.env`:**
   Ensure `.env` in the repository root contains your key:
   ```env
   GEMINI_API_KEY=your_key_here
   ```
   *(Optional)* Set `GEMINI_MODEL=gemini-3.8-flash` in `.env` if your API account requires a newer Gemini model than `gemini-2.5-flash`.
3. **Run tests & launch dashboard:**
   ```bash
   pytest -v
   streamlit run src/main.py
   ```
