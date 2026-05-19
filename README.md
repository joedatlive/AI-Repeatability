# HCC Repeatability Study v2

A black-box characterization study testing the repeatability and semantic determinism of cloud-hosted LLM services (`gemini-2.5-flash-lite`) when temperature is explicitly set to `0.0`.

This study uses a unique nonce per call to bypass server-side exact-match prompt caching, forcing the underlying neural network to compute tokens dynamically across fresh HTTP sessions.

## Quick Start

### 1. Install Dependencies
Ensure you have the required external libraries installed for both data collection and analytical evaluation:

```pip install requests scikit-learn numpy```

### 2. Set API Key & Run
Set your Gemini API key as an environment variable and execute the data collection script:

#### Windows Command Prompt
```set GEMINI_API_KEY=your-actual-api-key-here```



#### Linux / macOS Terminal

```export GEMINI_API_KEY="your-actual-api-key-here```

#### Run

```python hcc_study_v2.py```

### 3. Run Analysis
After data collection completes and generates the raw CSV file, execute the analysis script to parse results, evaluate exact matches, and calculate semantic similarity metrics:

```python hcc_analyze.py```

### Repository Structure
hcc_study_v2.py: The core data collection script targeting 10 prompts across 4 distinct specificity/task categories (10 runs per prompt).

hcc_analyze.py: The evaluation script that processes the data, calculates statistical metrics, and outputs summary results.

hcc_v2_raw.csv: The raw textual outputs and metadata generated across all 100 API test executions.

hcc_v2_analysis.csv: The finalized analytics report containing calculated cosine similarity scores, character delta metrics, and variance breakdowns for each test category.
