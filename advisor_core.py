import os
import re
import json
import pickle
import torch
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from nltk.stem import WordNetLemmatizer
import google.generativeai as genai

# ---------------- INIT ----------------
load_dotenv()

DATASET_PATH = "Model/Legal_Dataset.csv"
EMBEDDING_CACHE = "Model/legal_embeddings.pkl"
CONFIDENCE_THRESHOLD = 0.65


KEY = os.getenv("KEY")
if KEY:
    genai.configure(api_key=KEY)
else:
    genai = None


def get_reference_links(category: str):
    cat = (category or "").lower()
    if "cyber" in cat:
        return ["https://cybercrime.gov.in", "https://www.cert-in.org.in"]
    elif "criminal" in cat:
        return ["https://ncrb.gov.in", "https://services.ecourts.gov.in"]
    elif "consumer" in cat:
        return ["https://consumerhelpline.gov.in", "https://consumeraffairs.gov.in"]
    elif "labour" in cat:
        return ["https://labour.gov.in", "https://indiacode.nic.in"]
    elif "family" in cat:
        return ["https://nalsa.gov.in", "https://services.ecourts.gov.in"]
    else:
        return ["https://www.indiacode.nic.in/"]


def gemini_fallback_response(query: str):
    """Generate structured fallback answer using Gemini — stateless, context-locked, and domain-aware."""
    if not genai:
        return None

    genai.configure(api_key=os.getenv("KEY"))

    q_lower = query.lower()

    if any(word in q_lower for word in ["rape", "sexual", "molest", "assault", "harass"]):
        context_tag = "Sexual Offense (Section 375–376 IPC)"
        default_section = "Sections 375, 376 IPC"
    elif any(word in q_lower for word in ["threat", "kill", "attack", "violence", "intimidate"]):
        context_tag = "Criminal Threat / Intimidation (Sections 503–506 IPC)"
        default_section = "Sections 503–506 IPC"
    elif any(word in q_lower for word in ["fraud", "cheat", "scam", "deceive", "loan", "money", "amount", "payment"]):
        context_tag = "Financial Fraud / Cheating (Sections 415–420 IPC)"
        default_section = "Sections 415–420 IPC"
    elif any(word in q_lower for word in ["landlord", "tenant", "property", "rent", "eviction", "lease"]):
        context_tag = "Property / Landlord–Tenant Dispute"
        default_section = "Transfer of Property Act, 1882; Rent Control Act"
    else:
        context_tag = "General Legal Assistance"
        default_section = "N/A"

    prompt = f"""
    You are a senior Indian legal expert. The user will describe a personal legal issue.
    Analyze the query carefully and respond in the structured JSON format below — **strictly Indian law only**.
    And don't mix the current user query with the previous any other query unless not stated by the user. Forgot all the previous
    chats when executing the current one.

    CONTEXT: {context_tag}

    RULES:
    - Never mix this query with any prior one.
    - Use applicable Indian laws (IPC, CrPC, IT Act, etc.) only.
    - Do NOT assume violence, murder, or sexual offense unless explicitly stated.
    - Always emphasize safety, evidence, and reporting to authorities.
    - Include only factual, educational, and non-accusatory language.
    - Respond in simple English, not legal jargon.

    OUTPUT FORMAT (JSON only):
    {{
      "category": "{context_tag}",
      "law_reference": "<Applicable Act or Code>",
      "section": "<Relevant IPC or Act Section>",
      "remedy_type": "<Complaint / FIR / Injunction / Compensation>",
      "right_tag": "<Associated Fundamental or Legal Right>",
      "authority_reference": "<Authority or Department to Approach>",
      "detailed_case_summary": "<Plain English explanation>",
      "solution_steps": ["Step 1", "Step 2", "Step 3"],
      "reference_links": [
        "https://www.indiacode.nic.in/",
        "https://nalsa.gov.in/"
      ],
      "disclaimer": "This information is educational and not a substitute for professional legal advice."
    }}

    USER QUERY: "{query}"
    """

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(contents=prompt)
        text = response.text.strip()

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            data = {
                "category": context_tag,
                "law_reference": "Indian Penal Code, 1860",
                "section": default_section,
                "remedy_type": "Criminal Complaint",
                "right_tag": "Right to Safety and Justice",
                "authority_reference": "Nearest Police Station / Magistrate",
                "detailed_case_summary": text,
                "solution_steps": ["File FIR under appropriate IPC section."],
                "reference_links": [
                    "https://www.indiacode.nic.in/",
                    "https://nalsa.gov.in/"
                ],
                "disclaimer": "This is educational and not a substitute for professional legal advice.",
                "source": "Gemini Fallback"
            }

        data["source"] = "Gemini Fallback"
        return data

    except Exception as e:
        return {
            "category": context_tag,
            "law_reference": "N/A",
            "section": default_section,
            "remedy_type": "Advisory",
            "right_tag": "Right to Legal Awareness",
            "authority_reference": "Police / Legal Aid Office",
            "detailed_case_summary": "Unable to generate structured legal guidance at this time.",
            "solution_steps": ["Please try again or contact a legal expert."],
            "reference_links": ["https://www.indiacode.nic.in/"],
            "disclaimer": "This is educational and not a substitute for professional legal advice.",
            "source": "Gemini Error"
        }

class LegalAdvisorPro:
    def __init__(self, dataset_path=DATASET_PATH, embedding_cache=EMBEDDING_CACHE):
        self.dataset_path = dataset_path
        self.embedding_cache = embedding_cache
        self.df = None
        self.classifier_model = None
        self.sbert = None
        self.lemmatizer = WordNetLemmatizer()
        self._load_dataset()
        self._prepare_data()
        self._train_classifier()
        self._load_sbert()
        self._get_or_create_embeddings()

    def _load_dataset(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"❌ Dataset not found: {self.dataset_path}")
        self.df = pd.read_csv(self.dataset_path)

    def _prepare_data(self):
        required_cols = [
            "user_query", "category", "law_reference", "section",
            "intent_phrase", "remedy_type", "right_tag", "solution_steps",
            "detailed_case_summary", "authority_reference"
        ]
        missing = [c for c in required_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"❌ Missing columns: {missing}")

        self.df.dropna(subset=["user_query", "category"], inplace=True)
        self.df["context"] = (
            self.df["user_query"].astype(str) + " " +
            self.df["intent_phrase"].astype(str)
        )
        self.df["clean_context"] = self.df["context"].apply(self._clean_and_lemmatize)

    def _clean_and_lemmatize(self, text):
        text = str(text).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return " ".join([self.lemmatizer.lemmatize(t) for t in text.split()])

    def _train_classifier(self):
        X, y = self.df["clean_context"], self.df["category"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)
        self.classifier_model = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 3), stop_words="english")),
            ("clf", LogisticRegression(max_iter=2500, class_weight="balanced", solver="saga")),
        ])
        self.classifier_model.fit(X_train, y_train)

    def _load_sbert(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sbert = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    def _get_or_create_embeddings(self):
        regenerate = True
        if os.path.exists(self.embedding_cache):
            try:
                with open(self.embedding_cache, "rb") as f:
                    cached = pickle.load(f)
                if len(cached) == len(self.df):
                    self.df["embeddings"] = [torch.tensor(e) for e in cached]
                    regenerate = False
            except Exception:
                pass
        if regenerate:
            embs = self.sbert.encode(self.df["clean_context"].tolist(), convert_to_tensor=True, show_progress_bar=False)
            self.df["embeddings"] = [e.detach().clone() for e in embs]
            with open(self.embedding_cache, "wb") as f:
                pickle.dump([e.tolist() for e in embs], f)

    def _semantic_match(self, query, subset):
        if subset.empty:
            return None, 0.0
        clean_q = self._clean_and_lemmatize(query)
        q_emb = self.sbert.encode(clean_q, convert_to_tensor=True)
        sims = util.cos_sim(q_emb, torch.stack(list(subset["embeddings"])))[0].cpu().tolist()
        q_tokens = set(clean_q.split())
        hybrid_scores = []
        for sim_val, (_, row) in zip(sims, subset.iterrows()):
            row_tokens = set(str(row["intent_phrase"]).lower().split())
            kw_score = len(q_tokens & row_tokens) / max(len(q_tokens | row_tokens), 1)
            hybrid_scores.append(0.6 * sim_val + 0.4 * kw_score)
        best_idx = int(pd.Series(hybrid_scores, index=subset.index).idxmax())
        return subset.loc[best_idx], float(max(hybrid_scores))

    def get_response(self, query):
        """Get legal advice response for the given query."""
        clean_q = self._clean_and_lemmatize(query)
        pred_cat = self.classifier_model.predict([clean_q])[0]
        subset = self.df[self.df["category"].str.lower() == pred_cat.lower()]
        best, score = self._semantic_match(clean_q, subset)

        if best is None or score < CONFIDENCE_THRESHOLD:
            return gemini_fallback_response(query)

        result = {
            "query": query,
            "category": best.get("category", "N/A"),
            "law_reference": best.get("law_reference", "N/A"),
            "section": best.get("section", "N/A"),
            "remedy_type": best.get("remedy_type", "N/A"),
            "right_tag": best.get("right_tag", "N/A"),
            "authority_reference": best.get("authority_reference", "N/A"),
            "detailed_case_summary": best.get("detailed_case_summary", "N/A"),
            "solution_steps": [s.strip() for s in str(best.get("solution_steps", "")).split("\n") if s.strip()],
            "reference_links": get_reference_links(best.get("category", "")),
            "confidence": round(score, 3),
            "disclaimer": "This is educational and not a substitute for professional legal advice.",
            "source": "Dataset"
        }

        return result
