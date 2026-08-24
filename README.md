# Flipkart Order Intelligence & Support Assistant

One connected end-to-end project for Flipkart support agents:

1. Part 1 trains and saves a return-risk model from deterministic order history.
2. Part 2 trains and saves a Fashion-MNIST product-image classifier.
3. Part 3 exposes a LangGraph support assistant and Flask web console that call both saved artifacts and answer grounded policy questions from a local knowledge base.

## Repository Structure

- `app.py` - Flask web console for the connected assistant
- `templates/` and `static/` - HTML, CSS, and browser JavaScript
- `src/part1/` - return-risk scripts and model artifact generation
- `src/part2/` - Fashion-MNIST training, evaluation, and image export scripts
- `src/part3/` - policy knowledge base, FAISS index, tools, guardrails, mock LLM, and LangGraph graph
- `data/orders_dataset.csv` - generated deterministic order dataset
- `data/sample_images/` - exported Fashion-MNIST `.png` files used by the image tool
- `models/` - saved model artifacts and metadata
- `transcripts/` - mock-mode conversation transcripts

## Setup

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## Part 1 - Return-Risk Scoring

Regenerate the exact seeded dataset:

```powershell
python src\part1\generate_orders.py
```

Run the required analysis, baselines, tuned models, explainability, subgroup analysis, and final artifact save:

```powershell
python src\part1\verify_data.py
python src\part1\baseline_model.py
python src\part1\logistic_model.py
python src\part1\random_forest_model.py
python src\part1\explainability.py
python src\part1\subgroup_analysis.py
python src\part1\save_model.py
```

The final chosen artifact is the tuned Random Forest pipeline at `models/return_risk_model.pkl`. The Random-Forest-specific F1-maximising threshold is stored in `models/return_risk_model_meta.json`; the current `t*_rf` is `0.34`, so Part 3 uses `Low < 0.34`, `Medium >= 0.34 and < 0.49`, and `High >= 0.49`.

## Part 2 - Product Image Categoriser

Train the transfer-learning Fashion-MNIST classifier, evaluate it, and export real test images:

```powershell
python src\part2\train_model.py
python src\part2\evaluate_model.py
python src\part2\export_samples.py
```

The classifier weights are saved to `models/product_classifier.pt`. The image tool reads actual `.png` files from `data/sample_images/`; run `export_samples.py` after the Fashion-MNIST download to create those committed samples.

## Part 3 - LangGraph Agent

Build the local sentence-transformer + FAISS policy index, generate mock-mode transcripts, and evaluate retrieval:

## Implement Picture
<img width="1920" height="1080" alt="Screenshot (128)" src="https://github.com/user-attachments/assets/75a11f0d-c6c5-4813-ad69-bed51eb8b46d" /><img width="1920" height="1080" alt="Screenshot (127)" src="https://github.com/user-attachments/assets/da25f683-cd26-48a9-b944-597db7105ed4" />
<img width="1920" height="1080" alt="Screenshot (126)" src="https://github.com/user-attachments/assets/d6eb5ba8-038e-40c9-8fd6-5a946568e9e7" />


```powershell
python src\part3\build_index.py
python src\part3\run_transcripts.py
python src\part3\eval_retrieval.py
python src\part3\agent_graph.py
```

`MOCK_LLM` is the default path. It uses deterministic templates, requires no API keys, and makes no language-model network calls. The agent graph has an intent node, RAG retrieval node, tool-calling node, response-generation node, and conditional routing by intent.

## Flask Web Console

Run the full Python + Flask + HTML + CSS demo:

```powershell
python app.py
```

Open `http://127.0.0.1:5000/`. The console includes policy chat, direct return-risk scoring, direct product-image categorisation, and a reset button to clear short-term conversation state.

The Part 2 panel supports two image paths: upload a product image from your PC, or choose one of the exported Fashion-MNIST samples from `data/sample_images/`. The Part 3 chat panel renders the required structured answer schema as a human-friendly assistant message with source and confidence shown below the answer; the backend still returns `answer`, `source`, and `confidence` for grading.

## Example Transcript

```json
{
  "query": "What is the return window for a pair of shoes?",
  "response": {
    "answer": "Based on the policy knowledge base, Footwear returns are accepted within 7 days of delivery for size or fit issues, unless the product has been worn outside the home.",
    "source": "policy_kb",
    "confidence": 0.8
  }
}
```

## Submission Notes

- The return-risk tool loads `models/return_risk_model.pkl` and calls `.predict_proba`.
- The image-classification tool loads `models/product_classifier.pt` and predicts against `.png` files in `data/sample_images/`.
- Retrieval evaluation is document-level: chunks are mapped back to their parent policy documents before Precision@3 and Recall@3 are calculated.
- Before submission, initialize Git if needed, create a feature branch, make at least two commits on that branch, merge it into `main`, and push the public GitHub repository URL.
