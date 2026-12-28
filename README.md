# Feature Engineering with LLMs: A New Paradigm

This project demonstrates how feature engineering has evolved:
- Traditional **TF-IDF** features
- Modern **LLM embeddings** (Sentence Transformers)
- **LLM-generated structured features** via prompting

## Quick Start

```bash
# Clone repo
git clone https://github.com/qasimali000/feature-engineering-with-LLMs-for-ML-Flow.git
cd feature-engineering-with-LLMs-for-ML-Flow

# Install dependencies
pip install -r requirements.txt

# Run the script
python feature_engineering_llms.py
```

The script trains the same logistic regression on 5,000 IMDb reviews, first with TF-IDF features and then with embeddings, and prints a classification report for each. The LLM-generated features are a fixed example; the OpenAI call is commented out, so no API key is needed.
