# Software Requirements Specification (SRS) — PS4: AI-Based Data Insights Assistant

1. **Problem Statement:** Automate Exploratory Data Analysis (EDA), anomaly detection, visual profiling, and plain-English executive reporting for arbitrary tabular CSV datasets without exposing raw data rows to external LLMs.
2. **Mathematical Formulation:**
   - Central tendency & dispersion: $\mu = \frac{1}{n}\sum x_i$, $\sigma^2 = \frac{1}{n-1}\sum (x_i - \mu)^2$, $\text{IQR} = Q_3 - Q_1$, sample skewness via `scipy.stats.skew`.
   - Linear association: Pearson $r_{ab} = \frac{\text{cov}(a, b)}{\sigma_a \sigma_b} \in [-1, 1]$, retaining pairs with $|r_{ab}| \ge \text{CORR\_THRESHOLD}$.
   - Dual anomaly detection: Tukey fences $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ and standardized $|Z_{ij}| = |x_{ij} - \mu|/\sigma > 3.0$.
3. **7-Stage Pipeline Architecture:**
   - **Stage 01 (Load, `src/loader.py`):** Read CSV, verify $n, k \ge 1$, capture initial structural counts.
   - **Stage 02 (Clean, `src/loader.py`):** Drop exact duplicates, coerce numeric-like strings safely, split $k_{\text{num}}$ and $k_{\text{cat}}$, flag missing values in `cleaning_audit`.
   - **Stage 03 (Compute Mathematics, `src/stats_engine.py`):** Compute NumPy/SciPy univariate stats, Pearson matrix, dual outliers, and row-free `JSON_EDA`.
   - **Stage 04 (Visualize, `src/visualizer.py`):** Render Plotly correlation heatmap, boxplots, histograms, OLS scatter plot ($y = a + bx$), and categorical bar chart.
   - **Stage 05 (Text Scoping — Deliberately Omitted):** NLP/TF-IDF text vectorization is intentionally excluded because PS4 targets structured tabular numerical/categorical EDA; categorical columns are modeled via exact frequency distributions ($p_k = \text{count}_k / n$).
   - **Stage 06 (LLM Structured Synthesis, `src/llm_insights.py`):** Load `GEMINI_API_KEY` strictly from `.env`, send only `JSON_EDA` at `LLM_TEMPERATURE = 0.2`, validate structured `JSON_REPORT` with graceful fallbacks.
   - **Stage 07 (Executive UI & Export, `src/main.py`):** Streamlit dashboard displaying KPI cards, tables, Plotly charts, formatted insight cards, and full report export to `outputs/`.
