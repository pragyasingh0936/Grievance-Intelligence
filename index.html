import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class GrievanceIntelligenceEngine:
    def __init__(self, similarity_threshold: float = 0.35):
        self.similarity_threshold = similarity_threshold
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))

    def classify_department(self, text: str) -> str:
        text_lower = text.lower()
        department_keywords = {
            "Water Supply": ["water", "pipe", "leak", "tap", "drainage", "sewage", "supply", "muddy"],
            "Electricity": ["power", "electricity", "voltage", "transformer", "light", "blackout", "wire", "meter"],
            "Roads & Transport": ["road", "pothole", "traffic", "street", "bridge", "signal", "footpath"],
            "Sanitation & Waste": ["garbage", "trash", "waste", "clean", "sanitation", "smell", "dustbin", "sweeper"],
            "Public Health": ["hospital", "clinic", "medicine", "doctor", "mosquito", "dengue", "malaria"],
        }
        for dept, keywords in department_keywords.items():
            if any(word in text_lower for word in keywords):
                return dept
        return "General Administration"

    def detect_urgency(self, text: str) -> str:
        text_lower = text.lower()
        high_keywords = [
            "accident", "danger", "spark", "fire", "sewage", "disease",
            "days", "week", "emergency", "hospital", "broken main", "dirty"
        ]
        medium_keywords = [
            "fluctuation", "delay", "pothole", "garbage", "smell", "traffic", "slow", "cut"
        ]
        if any(word in text_lower for word in high_keywords):
            return "High"
        elif any(word in text_lower for word in medium_keywords):
            return "Medium"
        return "Low"

    def infer_root_cause(self, department: str, text: str) -> str:
        text_lower = text.lower()
        if department == "Water Supply":
            if any(w in text_lower for w in ["pipe", "leak", "burst", "broken"]):
                return "Aging / Damaged Pipeline Infrastructure"
            if any(w in text_lower for w in ["dirty", "muddy", "smell"]):
                return "Cross-Contamination in Supply Line"
            return "Distribution Valve / Pressure Scheduling Failure"

        if department == "Electricity":
            if any(w in text_lower for w in ["voltage", "fluctuation", "transformer"]):
                return "Local Transformer Overload"
            if any(w in text_lower for w in ["wire", "pole", "spark"]):
                return "Exposed / Damaged Overhead Wiring"
            return "Grid Maintenance & Load Balancing Delay"

        if department == "Roads & Transport":
            if "pothole" in text_lower or "broken" in text_lower:
                return "Substandard Road Patchwork & Drainage"
            if "signal" in text_lower or "traffic" in text_lower:
                return "Signal Synchronization / Encroachment Issue"
            return "Delayed Civic Road Inspection"

        if department == "Sanitation & Waste":
            if "truck" in text_lower or "days" in text_lower or "week" in text_lower:
                return "Collection Vehicle Route Scheduling Failure"
            return "Inadequate Local Waste Bin Capacity"

        if department == "Public Health":
            if "mosquito" in text_lower or "dengue" in text_lower:
                return "Lack of Regular Fogging & Stagnant Water"
            return "Primary Healthcare Resource Bottleneck"

        return "Administrative Workflow Bottleneck"

    def recommend_preventive_action(self, root_cause: str) -> str:
        actions = {
            "Aging / Damaged Pipeline Infrastructure": "Schedule preventive pipeline replacement & pressure audit in affected ward.",
            "Cross-Contamination in Supply Line": "Flush main water line immediately and conduct water quality testing.",
            "Distribution Valve / Pressure Scheduling Failure": "Calibrate zonal supply valves and publish fixed water timings.",
            "Local Transformer Overload": "Upgrade transformer capacity or redistribute peak load across feeders.",
            "Exposed / Damaged Overhead Wiring": "Dispatch rapid electrical safety team for insulation and pole repair.",
            "Grid Maintenance & Load Balancing Delay": "Conduct scheduled feeder maintenance before peak evening hours.",
            "Substandard Road Patchwork & Drainage": "Audit contractor material quality and clear roadside storm drains.",
            "Signal Synchronization / Encroachment Issue": "Deploy traffic marshals and recalibrate intersection signal timers.",
            "Delayed Civic Road Inspection": "Mandate bi-weekly ward-level road condition audits.",
            "Collection Vehicle Route Scheduling Failure": "Enable GPS route tracking and assign backup garbage collection vehicle.",
            "Inadequate Local Waste Bin Capacity": "Install high-capacity covered bins and increase pickup frequency.",
            "Lack of Regular Fogging & Stagnant Water": "Initiate ward-wide anti-larval spraying and drain clearance.",
            "Primary Healthcare Resource Bottleneck": "Reallocate medical staff and replenish essential medicine stock.",
        }
        return actions.get(root_cause, "Assign nodal officer for systemic process review within 48 hours.")

    def check_repeat_complaint(self, new_text: str, existing_df: pd.DataFrame):
        if existing_df.empty or "Complaint" not in existing_df.columns:
            return False, None, 0.0

        corpus = existing_df["Complaint"].astype(str).tolist() + [new_text]
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

        max_idx = int(np.argmax(similarities))
        max_score = float(similarities[max_idx])
        similarity_pct = round(max_score * 100, 1)

        if max_score >= self.similarity_threshold:
            matched_id = existing_df.iloc[max_idx]["ID"]
            return True, matched_id, similarity_pct
        return False, None, similarity_pct
