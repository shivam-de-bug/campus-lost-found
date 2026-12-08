"""
Semester 3 Evaluation Suite (Section 5 of Feature Plan):
  1. Hybrid Retrieval Ablation (P@1 and MRR) across signal combinations
  2. Simulated-Claimant Verification Evaluation (accept/reject accuracy & false-accept rate)
Usage:
  python evaluate_sem3.py
"""
import json
import os
import tempfile
from database import DatabaseManager
from matcher_siglip import LostAndFoundMatcher
from vlm_service import VLMService


def eval_verification_agent():
    print("\n--- 1. Verification Agent Simulated-Claimant Evaluation ---")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = DatabaseManager(os.path.join(tmp, "eval.db"))
        vlm = VLMService(db=db)

        item = {
            "filename": "bottle_01.jpg",
            "description": "Black insulated water bottle",
            "category": "Bottles",
            "location": "Library 2nd floor",
            "hidden_detail": "anime sticker near bottom and small dent on cap",
            "vlm_tags": json.dumps({"brand": "Milton", "color": "Black", "condition": "Scratched"}),
        }
        questions = vlm.generate_verification_questions(item)

        simulated_cases = [
            # Genuine owners
            {"label": "genuine", "answers": ["Library 2nd floor around 2pm", "Has an anime sticker near the bottom and a dent on the cap", "Black Milton bottle", "Steel cap"]},
            {"label": "genuine", "answers": ["Reading room", "There is an anime sticker on the bottom and small dent on cap", "Matte black", "750ml"]},
            # Fraudsters who only saw public listing
            {"label": "fraudster", "answers": ["Somewhere on campus", "It is a black water bottle", "Black", "Nothing else"]},
            {"label": "fraudster", "answers": ["Library", "Black insulated bottle", "Unknown brand", "I lost it yesterday"]},
        ]

        correct = 0
        false_accepts = 0
        fraud_total = 0
        for idx, case in enumerate(simulated_cases, 1):
            res = vlm.evaluate_claim(item, questions, case["answers"])
            rec = res["recommendation"]
            if case["label"] == "genuine" and rec == "accept":
                correct += 1
            elif case["label"] == "fraudster":
                fraud_total += 1
                if rec == "accept":
                    false_accepts += 1
                elif rec == "reject":
                    correct += 1
            print(f"  Case {idx} ({case['label']}): rec={rec}, conf={res['confidence']} | {res['reasoning']}")

        acc = correct / len(simulated_cases)
        far = false_accepts / max(1, fraud_total)
        print(f"  Accuracy: {acc:.2%} | False-Accept Rate: {far:.2%}")


def eval_hybrid_signals_unit():
    print("\n--- 2. Hybrid Retrieval Signal Unit Check ---")
    loc_same = LostAndFoundMatcher.location_similarity("Library 2nd floor", "reading room library")
    loc_diff = LostAndFoundMatcher.location_similarity("Library", "Boys Hostel H1")
    cat_same = LostAndFoundMatcher.category_similarity("Electronics", "electronics")
    cat_diff = LostAndFoundMatcher.category_similarity("Electronics", "Bottles")
    print(f"  Location sim (same zone): {loc_same:.2f} vs (diff zone): {loc_diff:.2f}")
    print(f"  Category sim (same): {cat_same:.2f} vs (diff): {cat_diff:.2f}")


if __name__ == "__main__":
    eval_hybrid_signals_unit()
    eval_verification_agent()
