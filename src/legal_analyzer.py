
"""
legal_analyzer.py - AI-assisted Legal Document Analyzer (Hugging Face Inference API version)

This tool reads a legal document, segments it into clauses, classifies each clause,
summarizes the content, extracts defined terms, and flags risky clauses.
All AI tasks are performed via Hugging Face's free Inference API.

"""

import os
import re
import sys
import json
import argparse
import time
from typing import List, Dict, Tuple, Optional
import requests

# ================== Configuration ==================
HF_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not HF_API_TOKEN:
    print("⚠️  Warning: HUGGINGFACEHUB_API_TOKEN environment variable not set.")
    print("Please set it or pass --token argument. Some features may fail.\n")

CLASSIFICATION_MODEL = "typeform/distilbert-base-uncased-mnli"
SUMMARIZATION_MODEL = "t5-small"   # or "facebook/bart-large-cnn" for better quality

# Candidate labels for clause classification
CANDIDATE_LABELS = [
    "Indemnification",
    "Arbitration",
    "Termination",
    "Limitation of Liability",
    "Warranty",
    "Confidentiality",
    "Data Privacy",
    "Governing Law",
    "Miscellaneous"
]

# Risk phrases (rule-based)
RISK_PHRASES = {
    "high": [
        r"\barbitration\b",
        r"\bclass action waiver\b",
        r"\bwaive.*class action\b",
        r"\bindemnify\b",
        r"\bhold harmless\b",
        r"\blimitation of liability\b.*indirect|consequential",
        r"\bno warranty\b",
        r"\bas is\b",
        r"\bentire agreement\b.*modification",
    ],
    "medium": [
        r"\btermination\b.*without cause",
        r"\bautomatic renewal\b",
        r"\bdata collection\b",
        r"\bpersonal information\b.*share",
        r"\bgoverning law\b.*different jurisdiction",
    ]
}
# ===================================================

class LegalDocAnalyzer:
    def __init__(self, api_token: Optional[str] = None):
        self.api_token = api_token or HF_API_TOKEN
        self.headers = {"Authorization": f"Bearer {self.api_token}"} if self.api_token else {}

    def read_document(self, file_path: str = None, text: str = None) -> str:
        """Read document from file or direct text input."""
        if file_path:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except Exception as e:
                print(f"Error reading file: {e}")
                sys.exit(1)
        elif text:
            return text
        else:
            print("No input provided. Use --file or --text.")
            sys.exit(1)

    def segment_clauses(self, text: str) -> List[str]:
        """
        Split document into clauses based on double newlines or numbered sections.
        """
       
        sections = re.split(r'\n\s*\d+\.\s+', text)
        if len(sections) > 1:
            clauses = []
            for i, sec in enumerate(sections):
                if i == 0:
                    clauses.append(sec.strip())
                else:
                    clauses.append(f"{i}. {sec.strip()}")
            return [c for c in clauses if c]
        else:
            # Fallback: split on double newline
            raw = re.split(r'\n\s*\n', text)
            return [c.strip() for c in raw if c.strip()]

    def call_hf_api(self, model: str, payload: dict, retries: int = 3) -> dict:
        """
        Call Hugging Face Inference API with retry logic.
        """
        if not self.api_token:
            raise Exception("API token missing. Please set HUGGINGFACEHUB_API_TOKEN or pass --token.")
        url = f"https://api-inference.huggingface.co/models/{model}"
        for attempt in range(retries):
            response = requests.post(url, headers=self.headers, json=payload, timeout=30)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 503 and attempt < retries - 1:
                # Model loading – wait and retry
                print(f"Model {model} is loading, waiting 10s... (attempt {attempt+1}/{retries})")
                time.sleep(10)
                continue
            else:
                raise Exception(f"API error {response.status_code}: {response.text}")
        raise Exception("Max retries exceeded.")

    def classify_clause(self, clause: str) -> Tuple[str, float]:
        """
        Use zero-shot classification via API.
        """
        if len(clause) < 20:
            return ("Unknown", 0.0)
        payload = {
            "inputs": clause,
            "parameters": {"candidate_labels": CANDIDATE_LABELS}
        }
        try:
            result = self.call_hf_api(CLASSIFICATION_MODEL, payload)
            # Expected response: {"labels": [...], "scores": [...]}
            return (result['labels'][0], result['scores'][0])
        except Exception as e:
            print(f"Classification API call failed for clause: {clause[:50]}... Error: {e}")
            return ("Unknown", 0.0)

    def summarize_document(self, text: str, max_length: int = 150, min_length: int = 40) -> str:
        """
        Generate summary via summarization API.
        """
       
        if len(text) > 5000:
            text = text[:5000] + " ..."
        payload = {
            "inputs": text,
            "parameters": {"max_length": max_length, "min_length": min_length}
        }
        try:
            result = self.call_hf_api(SUMMARIZATION_MODEL, payload)
            # Summarization returns a list: [{"summary_text": "..."}]
            if isinstance(result, list) and len(result) > 0:
                return result[0].get('summary_text', '')
            return str(result)
        except Exception as e:
            return f"Summarization failed: {e}"

    def extract_defined_terms(self, text: str) -> List[str]:
        """
        Find defined terms using regex.
        """
        patterns = [
            r'[“"]([A-Z][A-Z\s]+)[”"]\s+(?:means?|shall mean|is defined as)',
            r'\b([A-Z][A-Z\s]+)\b\s+(?:means?|shall mean|is defined as)',
            r'“(.*?)”\s+means?',
        ]
        terms = set()
        for pat in patterns:
            matches = re.findall(pat, text, re.IGNORECASE)
            for m in matches:
                term = m.strip().strip('"“”').strip()
                if term and len(term) > 1:
                    terms.add(term)
        return sorted(list(terms))

    def flag_risks(self, clauses: List[str]) -> List[Dict]:
        """
        Scan each clause for risk phrases. Return list of flagged clauses.
        """
        flagged = []
        for idx, clause in enumerate(clauses):
            clause_lower = clause.lower()
            for level, patterns in RISK_PHRASES.items():
                for pat in patterns:
                    if re.search(pat, clause_lower):
                        flagged.append({
                            "clause_index": idx + 1,
                            "clause_preview": clause[:100] + "..." if len(clause) > 100 else clause,
                            "risk_level": level,
                            "matched_pattern": pat
                        })
                        break   # only first match per clause
        return flagged

    def analyze(self, file_path: str = None, text: str = None):
        """Main analysis pipeline."""
        doc = self.read_document(file_path, text)
        print("\n--- Document Analysis (Hugging Face API) ---\n")

        # 1. Summarize
        print("📄 Generating summary... (may take a few seconds)")
        summary = self.summarize_document(doc)
        print(f"\n[SUMMARY]\n{summary}\n")

        # 2. Extract defined terms
        print("🔍 Extracting defined terms...")
        terms = self.extract_defined_terms(doc)
        if terms:
            print("\n[DEFINED TERMS]")
            for t in terms:
                print(f"  • {t}")
        else:
            print("\n[DEFINED TERMS] None found.\n")

        # 3. Segment and classify clauses
        print("\n📑 Segmenting and classifying clauses... (this may take a while for many clauses)")
        clauses = self.segment_clauses(doc)
        if not clauses:
            print("No clauses found.")
            return

        print(f"\nFound {len(clauses)} clauses. Classifying each via API...")
        clause_data = []
        for i, clause in enumerate(clauses):
            label, conf = self.classify_clause(clause)
            clause_data.append((i+1, clause[:80] + "..." if len(clause) > 80 else clause, label, conf))
            print(f"  Clause {i+1}: {label} (conf: {conf:.2f})")

        # 4. Risk flagging
        print("\n⚠️  Checking for risky clauses...")
        flagged = self.flag_risks(clauses)
        if flagged:
            print("\n[RISK FLAGS]")
            for f in flagged:
                print(f"  Clause {f['clause_index']} [{f['risk_level'].upper()}]: {f['clause_preview']}")
                print(f"    → Pattern: {f['matched_pattern']}\n")
        else:
            print("\n[RISK FLAGS] No high or medium risk clauses detected.\n")

        # 5. Final note
        print("\n--- End of Analysis ---")
        print("⚠️  This tool is for informational purposes only and does not constitute legal advice.")

def main():
    parser = argparse.ArgumentParser(description="AI Legal Document Analyzer (Hugging Face API)")
    parser.add_argument("--file", type=str, help="Path to text file containing the legal document")
    parser.add_argument("--text", type=str, help="Direct text input (enclose in quotes)")
    parser.add_argument("--token", type=str, help="Hugging Face API token (overrides env var)")
    args = parser.parse_args()

    if not args.file and not args.text:
        parser.print_help()
        sys.exit(1)

    # Use token from command line if provided
    token = args.token or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        print("ERROR: Hugging Face API token is required.")
        print("Please set the HUGGINGFACEHUB_API_TOKEN environment variable or provide --token.")
        sys.exit(1)

    analyzer = LegalDocAnalyzer(api_token=token)
    analyzer.analyze(file_path=args.file, text=args.text)

if __name__ == "__main__":
    main()