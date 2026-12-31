# SentinelX

SentinelX is a Python predictive maintenance system that combines sensor readings and technician observations in one report. Sensor anomalies and spoken reports often arrive separately. SentinelX pairs an XGBoost classifier trained on synthetic data with a searchable set of inspection references so reviewers can see what informed each result.

## Architecture and features

```mermaid
flowchart TD
  UI[Streamlit inputs and report options] --> A[Single rule-based agent]
  A -->|Sensors| D[LangChain diagnostic tool / XGBoost and SHAP]
  A -->|Recording or note| V[LangChain voice tool / Whisper and spaCy]
  V -->|Transcript| R[LangChain maintenance tool]
  A -->|Guidance requested| R
  R --> K[Keyword or MiniLM and FAISS retrieval]
  K --> G[Evidence and optional OpenAI summary]
  G --> F[Dashboard and JSON export]
  D --> F
  V --> F
```

The agent routes structured requests by input availability and checkboxes. No LLM is required for routing. A failed tool leaves other results available. With both inputs, the audio supplies structured observations and the note provides extra search context. No database is required.

## Installation and execution

Use 64-bit Python 3.12. From the repository root in PowerShell with uv installed:

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.prediction.train
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Alternatively create a Python 3.12 environment with `python -m venv .venv` and install with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. On Linux or macOS substitute `.venv/bin/python` for the Windows interpreter path. Training downloads the UCI zip to data and writes models/failure.joblib. Load only locally trained artifacts.

Open http://127.0.0.1:8501 and try **Machine M-42 has a worn crane drum.** Select Generate health report. Try **Motor overheating** for insufficient evidence. Disable prediction for notes alone. Download JSON to retain a snapshot.

- By default, SentinelX uses local keyword matching. Leave audio and semantic search off to avoid extra model downloads. The full dependency install includes PyTorch.
- English WAV, FLAC or MP3 recordings up to one minute use Whisper tiny.en on CPU. SoundFile and SciPy decode and resample locally.
- Semantic search downloads all-MiniLM-L6-v2 on first use and caches an in-memory FAISS index. Equipment terms restrict eligible sections before a cosine cutoff of 0.30. Embedding errors fall back to keyword search.
- Optional generation requires copying .env.example to .env and setting OPENAI_API_KEY and OPENAI_MODEL. Enable summaries in the sidebar. API charges may apply. Only retrieved public passages go into the summary prompt. Scores and SHAP values come exclusively from the classifier.

## Data and measured results

Stephan Matzka, [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Synthetic, 10,000 rows, 339 failures, zero missing values. Pandas and NumPy derive power, temperature gap and wear times torque from the five readings. Product grade is one-hot encoded. IDs and all failure indicators are excluded from predictors.

Scikit-learn stratified 80/20 split, seed 42. XGBoost 3.1.3 uses the training negative-to-positive ratio as positive weight. At the default 0.5 threshold the measured failure precision was **0.7037**, recall **0.8382**, F1 **0.7651**.

| Actual / predicted | No failure | Failure |
|---|---:|---:|
| No failure | 1908 | 24 |
| Failure | 11 | 57 |

This is same-row classification on synthetic data. The uncalibrated score does not estimate time to failure. Random splitting can place adjacent, correlated observations in both sets. SHAP shows contributions to log-odds, without establishing cause.

## Evidence and limitations

data/guidance.json contains original paraphrases of public-domain US federal regulatory text from OSHA [1910.179(j)](https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.179) and [1910.334(a)](https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.334). These cover selected crane parts and portable electrical equipment. These references are independent of the AI4I dataset. Sensor scores alone cannot identify applicable documentation.

Term matching can miss synonyms or select irrelevant equipment. English rule-based extraction may miss IDs and negation. Verify transcripts and generated summaries. No real factory validation. Never use SentinelX to authorize work or equipment operation.

## Screenshots

No screenshots committed yet. Suggested captures include the sensor results with SHAP and a crane note with linked inspection evidence.

## Future improvements

- Multi-agent orchestration using LangGraph
- Advanced model optimisation and calibration
- Domain-specific LLM fine-tuning
- Improved industrial voice intelligence for noisy environments
