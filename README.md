# ⚖️ AI Legal Document Analyzer

A hybrid AI system that uses a combination of deep learning (Hugging Face transformers) and symbolic AI to parse, summarize, and analyze legal documents for non-expert users.

## 📋 Overview
This tool helps non-specialists understand dense legal texts. It addresses the "reading paradox" where most people consent to contracts without reading them. The system leverages:

- **Zero-shot Classification** (`typeform/distilbert-base-uncased-mnli`) to identify clause types.
- **Abstractive Summarization** (`t5-small`) to generate plain-language summaries.
- **Rule-based Risk Detection** to flag common legal pitfalls (e.g., arbitration clauses, class action waivers).

## 🚀 How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
🧠 How It Works
Document Ingestion: Accepts input from a file or command line.

Summarization: Generates a plain-English summary of the entire document.

Clause Classification: Categorizes clauses using zero-shot NLI.

Risk Flagging: Scans for critical legal terms based on an expert rule-set.

Report Generation: Outputs a structured breakdown of findings.

🛠️ Technology Stack
Hugging Face Inference API (NLP Models)

Python (Requests Library)

Regular Expressions (Rule-Based Risk Detection)

Argparse (Command-Line Interface)

🔮 Future Improvements
Add support for more document formats (DOCX, PDF).

Expand the rule-set with international legal standards.

Develop a web-based UI with Streamlit.