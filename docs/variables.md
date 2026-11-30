# Five-Kind Variable Classification (PS4: AI-Based Data Insights Assistant)

Every variable in the pipeline belongs to one of five strict mathematical categories:

| Kind | Symbol / Name | Description | Dtype | Unit | Valid Range / Domain | Source / Stage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Structural** | $n$ | Row count after deduplication | `int` | rows | $n \ge 1$ | Stage 01–02 (`loader.py`) |
| **Structural** | $k$ | Total feature column count | `int` | columns | $k = k_{\text{num}} + k_{\text{cat}} \ge 1$ | Stage 01–02 (`loader.py`) |
| **Structural** | $k_{\text{num}}$ | Numerical feature column count | `int` | columns | $0 \le k_{\text{num}} \le k$ | Stage 02 (`loader.py`) |
| **Structural** | $k_{\text{cat}}$ | Categorical feature column count | `int` | columns | $0 \le k_{\text{cat}} \le k$ | Stage 02 (`loader.py`) |
| **Input** | $x_{ij}$ | Observed numerical value at row $i$, col $j$ | `float64` / `int64` | dataset-specific | $(-\infty, +\infty)$ or `NaN` | Stage 01–02 (`loader.py`) |
| **Input** | $c_{ij}$ | Observed categorical label at row $i$, col $j$ | `str` / `category` | dimensionless | Non-empty label or `NaN` | Stage 01–02 (`loader.py`) |
| **Derived** | $\mu$ | Sample arithmetic mean of non-null $x_{\cdot j}$ | `float` | same as $x_{\cdot j}$ | $(-\infty, +\infty)$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $\sigma^2$ | Unbiased sample variance ($\text{ddof}=1$) | `float` | $(\text{unit})^2$ | $[0, +\infty)$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $\sigma$ | Sample standard deviation ($\sqrt{\sigma^2}$) | `float` | same as $x_{\cdot j}$ | $[0, +\infty)$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $Q_1, Q_2, Q_3$ | 25th, 50th (median), and 75th percentiles | `float` | same as $x_{\cdot j}$ | $Q_1 \le Q_2 \le Q_3$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $\text{IQR}$ | Interquartile range ($Q_3 - Q_1$) | `float` | same as $x_{\cdot j}$ | $[0, +\infty)$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $\text{skew}$ | Sample skewness (`scipy.stats.skew`) | `float` | dimensionless | $(-\infty, +\infty)$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $Z_{ij}$ | Standardized score $(x_{ij} - \mu) / \sigma$ | `float` | $\sigma$-units | $(-\infty, +\infty)$ | Stage 03 (`stats_engine.py`) |
| **Derived** | $r_{ab}$ | Pearson correlation between columns $a, b$ | `float` | dimensionless | $[-1.0, 1.0]$ | Stage 03 (`stats_engine.py`) |
| **Parameters** | `IQR_MULTIPLIER` | Tukey IQR fence scale factor | `float` | dimensionless | $1.5$ | `src/config.py` |
| **Parameters** | `Z_SCORE_THRESHOLD` | Extreme $Z$-score anomaly cutoff | `float` | $\sigma$-units | $3.0$ | `src/config.py` |
| **Parameters** | `CORR_THRESHOLD` | Minimum $|r_{ab}|$ for strong pairs | `float` | dimensionless | $0.6$ ($r^2 \ge 0.36$) | `src/config.py` |
| **Parameters** | `MAX_CATEGORIES` | Max distinct categories rendered per chart | `int` | categories | $10$ | `src/config.py` |
| **Parameters** | `LLM_TEMPERATURE` | Gemini decoding temperature | `float` | dimensionless | $0.2$ | `src/config.py` |
| **Parameters** | `LLM_MODEL` | Default Gemini model identifier | `str` | model ID | `"gemini-2.5-flash"` | `src/config.py` |
| **Output** | `outlier_flag` | Dual IQR ($[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$) & $|Z| > 3$ summary | `dict` | counts & % | $[0, n]$, $[0, 100\%]$ | Stage 03 (`stats_engine.py`) |
| **Output** | `JSON_EDA` | Row-free aggregate EDA payload sent to LLM | `dict` | structured JSON | Schema-bound dict | Stage 03 (`stats_engine.py`) |
| **Output** | `JSON_REPORT` | Validated LLM report (`executive_summary`, `key_patterns`, `data_quality_and_outliers`, `recommendations`) | `dict` | structured JSON | Schema-bound dict | Stage 06 (`llm_insights.py`) |
| **Output** | Saved artifacts | Interactive Plotly HTML charts, `JSON_EDA`, and Markdown/JSON reports | files | `.html`, `.json`, `.md` | Written to `outputs/` | Stage 04 & 07 |
