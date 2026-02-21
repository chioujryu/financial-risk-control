# Credit Card Default Risk Control System

A production-ready machine learning pipeline for credit card default prediction with explainable AI and automated risk reporting. This system implements a deterministic, auditable workflow that generates probability of default (PD) scores, risk decisions, and comprehensive Word reports for high-risk cases.

## Features

- **Deterministic ML Pipeline**: Reproducible data splitting, feature engineering, model training, and evaluation
- **Dual Decision Modes**: Support for both threshold-based and expected loss (EL) decision frameworks
- **Explainable AI**: SHAP-based local explanations and structured reason codes for each high-risk case
- **Automated Reporting**: LLM-powered generation of professional Word reports with validated numerical accuracy
- **Knowledge Base Indexing**: LLM-assisted semantic chunking for RAG-enabled knowledge retrieval
- **Compliance-Ready**: Reason codes and explanations aligned with ECOA/Reg B requirements

## Architecture

```
datasets/credit-card/          # Input data
├── Credit_Card_train.csv
└── Credit_Card_test.csv

src/                           # Core modules
├── main.py                    # CLI entry point
├── pipeline.py                # Main ML pipeline
├── kb_agentic.py             # Knowledge base indexing
├── llm_chunking.py           # LLM-assisted document chunking
└── llm_reporting.py          # LLM-powered report generation

configs/
└── config.yaml               # Centralized configuration

artifacts/                     # Model artifacts and metadata
├── model.xgb
├── preprocess.pkl
├── metrics.json
└── chunk_metadata.json

predictions/                   # Prediction outputs
└── test_predictions.csv

reports/                       # Generated reports
├── flagged/                   # Word reports (LLM-generated)
├── reasons/                   # Reason codes and LLM outputs
└── figures/                  # Visualization assets
```

## Quick Start

### Prerequisites

- Python 3.11+
- Conda/Miniconda (recommended) or pip
- OpenAI API key (for LLM features)

### Installation

1. **Activate the conda environment**:
   ```bash
   conda activate financial-risk-control
   ```

2. **Update dependencies** (if needed):
   ```bash
   conda env update -n financial-risk-control -f environment.yml
   # or
   pip install -r requirements.txt
   ```

3. **Configure API key**:
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```

### Usage

**Run the complete pipeline** (training, evaluation, prediction, and reporting):
```bash
python -m src.main --config configs/config.yaml --task all
```

**Run only the ML pipeline** (without knowledge base indexing):
```bash
python -m src.main --config configs/config.yaml --task pipeline
```

**Build/update knowledge base index** (RAG/embedding):
```bash
python -m src.main --config configs/config.yaml --task kb_index
```

## Configuration

All parameters are centralized in `configs/config.yaml`. Key configuration sections:

### Data & Model
- `random_state`: Seed for reproducibility
- `split`: Train/validation/test ratios (default: 80/10/10)
- `model.params`: XGBoost hyperparameters
- `calibration`: Probability calibration method (`none`, `sigmoid`, `isotonic`)

### Decision Framework
- `decision_mode`: `threshold` or `expected_loss`
- `pd_threshold`: Probability threshold for threshold mode
- `lgd`, `ead_mode`, `el_threshold`: Expected loss parameters

### Reporting
- `max_reports`: Maximum number of Word reports to generate
- `top_k_reasons`: Number of principal reasons per case

### Agentic AI
- `agentic.chunking.enabled`: Enable LLM-assisted document chunking
- `agentic.reporting.enabled`: Enable LLM-powered report text generation
- `agentic.reporting.temperature`: LLM temperature (default: 0.3 for consistency)
- `agentic.reporting.fallback_to_template`: Fallback to template if LLM validation fails

See `configs/config.yaml` for the complete parameter reference.

## Output Artifacts

### Model Artifacts
- `artifacts/data_profile.json`: Data profiling statistics
- `artifacts/splits.csv`: Deterministic data split mapping
- `artifacts/model.xgb`: Trained XGBoost model
- `artifacts/preprocess.pkl`: Feature preprocessing pipeline
- `artifacts/calibrator.pkl`: Probability calibrator (if enabled)
- `artifacts/metrics.json`: Evaluation metrics (ROC-AUC, PR-AUC, KS, F1, etc.)
- `artifacts/chunk_metadata.json`: LLM chunking metadata for knowledge base

### Predictions
- `predictions/valid_predictions.csv`: Validation set predictions
- `predictions/internal_test_predictions.csv`: Internal test set predictions
- `predictions/test_predictions.csv`: External test set predictions

### Reports
- `reports/flagged_list.csv`: List of all high-risk cases
- `reports/flagged/{case_id}.docx`: Word reports for top high-risk cases (LLM-generated text)
- `reports/reasons/{case_id}.json`: Structured reason codes with SHAP values
- `reports/reasons/{case_id}_llm_text.json`: Raw LLM outputs for audit trail
- `reports/figures/{case_id}_*.png`: Visualization assets (7 figures per case)

## Report Structure

Each Word report contains 7 sections:

1. **Case Summary**: Risk level, key metrics (PD, EL, risk band)
2. **Model Output and Decision Basis**: Decision logic, thresholds, model version
3. **Principal Reasons**: Top 3-5 reason codes with evidence, percentiles, and SHAP contributions
4. **Behavior Trend Analysis**: Visual analysis of payment and utilization trends
5. **Loss View** (if EL mode): Expected loss calculation and business implications
6. **Suggested Actions**: Treatment recommendations and monitoring triggers
7. **Limitations**: Model limitations and caveats

All report text is generated by LLM with strict validation to ensure numerical accuracy and compliance with regulatory requirements.

## Technical Details

### Feature Engineering
- **Raw features**: Payment status (PAY_0~PAY_6), bill amounts, payment amounts, demographics
- **Derived features**: Utilization rate, payment ratio, delinquency count/max
- **Categorical encoding**: One-hot encoding for SEX, EDUCATION, MARRIAGE

### Model Training
- **Primary model**: XGBoost binary classifier (`binary:logistic` objective)
- **Baseline**: Optional Logistic Regression for comparison
- **Class imbalance**: Handled via `scale_pos_weight`
- **Early stopping**: Based on validation set performance
- **Calibration**: Sigmoid or isotonic regression for probability calibration

### Decision Logic
- **Threshold mode**: `decision = 1 if PD >= pd_threshold else 0`
- **Expected Loss mode**: `EL = PD × LGD × EAD`, `decision = 1 if EL >= el_threshold else 0`
- **Risk bands**: Configurable buckets (A/B/C/D) based on PD or EL

### Explainability
- **SHAP values**: Local feature contributions for each prediction
- **Reason codes**: Structured explanations with evidence, percentiles, and trend analysis
- **Compliance**: All reasons must correspond to actual model features (ECOA/Reg B compliant)

## LLM Integration

### Document Chunking
The system uses LLM to analyze document structure and create semantically coherent chunks for knowledge base indexing. Chunks are refined to ensure completeness while preserving all technical details.

### Report Generation
LLM generates narrative text for each report section with:
- **Input validation**: Structured JSON with case data, reason codes, and model metadata
- **Output validation**: Automatic checks for numerical accuracy and reason code correspondence
- **Fallback mechanism**: Template-based fallback if LLM validation fails
- **Audit trail**: All LLM outputs saved for compliance review

## Development

### Project Structure
```
financial-risk-control/
├── src/                    # Source code
├── configs/                # Configuration files
├── datasets/               # Input data
├── artifacts/              # Model artifacts
├── predictions/            # Prediction outputs
├── reports/                # Generated reports
├── knowledge-base/         # Documentation and specs
├── requirements.txt        # Python dependencies
├── environment.yml        # Conda environment
└── README.md              # This file
```

### Code Quality
- Type hints throughout
- Comprehensive logging
- Error handling with fallback mechanisms
- Deterministic and reproducible workflows
- No linter errors

## License

This project is for educational and research purposes.

## References

- UCI Machine Learning Repository: [Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- SHAP Documentation: [SHAP Explanation Methods](https://shap.readthedocs.io/)
- Regulatory Compliance: [ECOA/Reg B Requirements](https://www.consumerfinance.gov/rules-policy/regulations/1002/9)
