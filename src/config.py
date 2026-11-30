"""Centralized configuration and mathematical constants for PS4 Data Insights Assistant.

Purpose: Eliminate all magic numbers across the 7-stage EDA pipeline by defining
    explicit, documented parameters and output settings in one place.
Inputs: None (static configuration module).
Outputs: Module-level constants imported by loader, stats_engine, visualizer,
    llm_insights, and main.
"""

IQR_MULTIPLIER: float = 1.5  # Tukey's fence for mild outliers (~2.7 sigma under normality)
CORR_THRESHOLD: float = 0.6  # Captures moderate-to-strong linear association (r^2 >= 0.36)
Z_SCORE_THRESHOLD: float = 3.0  # Flags extreme deviations beyond the 99.7% empirical rule
MAX_CATEGORIES: int = 10  # Caps categorical cardinality for readable frequency plots
TOP_CATEGORIES_SUMMARY: int = 5  # Bounds per-column category entries in compact JSON_EDA
TOP_NUMERIC_PLOTS: int = 4  # Caps multi-panel boxplot/histogram figures for visual clarity
HISTOGRAM_BINS: int = 20  # Balanced bin granularity for univariate distribution histograms
PERCENTILES_QUARTILES: tuple[float, float, float] = (25.0, 50.0, 75.0)  # Quartile cutpoints (Q1, Q2, Q3)
ROUND_DECIMALS: int = 4  # Standard numeric precision for JSON_EDA metrics
PCT_ROUND_DECIMALS: int = 2  # Percentage precision (0.01%) for missingness and outlier rates
PCT_SCALE: float = 100.0  # Scale factor converting proportions [0, 1] to percentages [0, 100]
MIN_SAMPLE_FOR_CORR: int = 2  # Minimum paired observations required to define covariance
MIN_SAMPLE_FOR_SKEW: int = 3  # Minimum observations needed for meaningful sample skewness
MIN_STD_EPSILON: float = 1e-12  # Numerical floor preventing division by zero in Z-scores
TRENDLINE_POINTS: int = 100  # Grid resolution for plotting OLS regression trendlines
PREVIEW_ROWS: int = 10  # Maximum sample rows shown in the dataset preview table
OUTPUTS_DIR: str = "outputs"  # Directory for saved charts, JSON_EDA, and markdown/JSON reports
LLM_TEMPERATURE: float = 0.2  # Low temperature ensures deterministic, factual analytical synthesis
LLM_MODEL: str = "gemini-2.5-flash"  # Fast structured-JSON model for EDA synthesis
LLM_FALLBACK_MODELS: list[str] = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]  # Ordered fallback models to bypass transient 503 high-demand spikes
LLM_MAX_RETRIES: int = 3  # Number of retry attempts with exponential backoff for temporary server overload
LLM_RETRY_DELAY: float = 1.5  # Base delay in seconds before retrying transient 503/429 API errors
