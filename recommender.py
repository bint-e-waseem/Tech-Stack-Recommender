"""
==============================================================
 PROJECT 3: AI RECOMMENDATION LOGIC
 Tech Stack Recommender — Content-Based Filtering Engine
 DecodeLabs | Artificial Intelligence Track | Batch 2026
==============================================================

GOAL
----
Build a content-based recommendation engine that maps a user's
raw technical skills to the most relevant career / job roles,
using TF-IDF vectorization and Cosine Similarity — the same
mathematical backbone used by real-world engines like Netflix
and Amazon.

ARCHITECTURE (Input -> Process -> Output)
------------------------------------------
 INPUT   : User's skill list (e.g. ["Python", "Cloud", "Automation"])
 PROCESS : TF-IDF weighting + Cosine Similarity scoring
 OUTPUT  : Top-N ranked job roles (sorted, filtered list)

PIPELINE (4 steps)
-------------------
 1. Ingestion  -> capture user skills (minimum 3 inputs)
 2. Scoring    -> compute Cosine Similarity vs every job role
 3. Sorting    -> rank roles by descending similarity score
 4. Filtering  -> truncate to Top-N results
"""

import csv
import math
from collections import Counter


# --------------------------------------------------------------
# STEP 0: DATA LOADING
# --------------------------------------------------------------
def load_dataset(filepath: str) -> dict:
    """
    Loads job roles and their associated skill sets from a CSV file.
    Returns a dict: {job_role: [skill1, skill2, ...]}
    """
    dataset = {}
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            role = row["job_role"].strip()
            skills = [s.strip().lower() for s in row["skills"].split(",")]
            dataset[role] = skills
    return dataset


# --------------------------------------------------------------
# STEP 1: FEATURE EXTRACTION (TF-IDF)
# --------------------------------------------------------------
def compute_tf(skill_list: list) -> dict:
    """
    Term Frequency: how often each skill appears relative to the
    total number of skills in that document (job role or user profile).
    """
    total = len(skill_list)
    counts = Counter(skill_list)
    return {skill: count / total for skill, count in counts.items()}


def compute_idf(all_documents: list) -> dict:
    """
    Inverse Document Frequency: penalizes skills that appear across
    many job roles (generic) and rewards skills unique to a few (specific).
    IDF = log(Total Documents / Documents containing term t)
    """
    total_docs = len(all_documents)
    idf = {}
    vocabulary = set(skill for doc in all_documents for skill in doc)

    for skill in vocabulary:
        docs_with_skill = sum(1 for doc in all_documents if skill in doc)
        idf[skill] = math.log(total_docs / docs_with_skill) + 1  # +1 avoids zero-weighting

    return idf


def compute_tfidf_vector(skill_list: list, idf: dict, vocabulary: list) -> list:
    """
    Combines TF and IDF into a single weighted vector, mapped to a
    shared vocabulary space so every vector has the same dimensions.
    """
    tf = compute_tf(skill_list)
    return [tf.get(term, 0) * idf.get(term, 0) for term in vocabulary]


# --------------------------------------------------------------
# STEP 2: SIMILARITY ENGINE (Cosine Similarity)
# --------------------------------------------------------------
def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """
    Measures the angle between two vectors — invariant to magnitude,
    focused purely on orientation (alignment of preferences).

        cos(theta) = (A . B) / (||A|| * ||B||)
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a ** 2 for a in vec_a))
    magnitude_b = math.sqrt(sum(b ** 2 for b in vec_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0  # Cold Start case — no shared signal to score

    return dot_product / (magnitude_a * magnitude_b)


# --------------------------------------------------------------
# STEP 3 & 4: RECOMMENDATION PIPELINE (Score -> Sort -> Filter)
# --------------------------------------------------------------
def recommend(user_skills: list, dataset: dict, top_n: int = 3) -> list:
    """
    Runs the full 4-step pipeline:
      1. Ingestion : normalize user skills
      2. Scoring   : cosine similarity of user vs every job role
      3. Sorting   : descending order by score
      4. Filtering : truncate to top_n results
    """
    if len(user_skills) < 3:
        raise ValueError("Please provide at least 3 skills for accurate matching.")

    user_skills = [s.strip().lower() for s in user_skills]

    # Build shared vocabulary space (job roles + user profile)
    all_documents = list(dataset.values()) + [user_skills]
    vocabulary = sorted(set(skill for doc in all_documents for skill in doc))

    # Compute IDF once across the full corpus
    idf = compute_idf(all_documents)

    # Vectorize user profile
    user_vector = compute_tfidf_vector(user_skills, idf, vocabulary)

    # Score every job role
    scores = []
    for role, skills in dataset.items():
        role_vector = compute_tfidf_vector(skills, idf, vocabulary)
        similarity = cosine_similarity(user_vector, role_vector)
        scores.append((role, round(similarity, 4)))

    # Sort descending, then filter to Top-N
    ranked = sorted(scores, key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


# --------------------------------------------------------------
# DEMO / CLI ENTRY POINT
# --------------------------------------------------------------
def main():
    dataset = load_dataset("raw_skills.csv")

    print("=" * 60)
    print("  TECH STACK RECOMMENDER — DecodeLabs AI Engine")
    print("=" * 60)

    # Example run (Ingestion step)
    sample_user_skills = ["Python", "Cloud Computing", "Automation"]
    print(f"\nUser Input Skills: {sample_user_skills}\n")

    results = recommend(sample_user_skills, dataset, top_n=3)

    print("Top 3 Recommended Career Paths:")
    print("-" * 60)
    for rank, (role, score) in enumerate(results, start=1):
        match_pct = round(score * 100, 1)
        print(f"  {rank}. {role:<25} Match Score: {match_pct}%")
    print("-" * 60)

    # Interactive mode
    print("\nTry your own skills (comma-separated), or press Enter to exit.")
    user_input = input("Enter at least 3 skills: ").strip()
    if user_input:
        skills = [s.strip() for s in user_input.split(",")]
        try:
            results = recommend(skills, dataset, top_n=3)
            print("\nYour Top 3 Recommended Career Paths:")
            print("-" * 60)
            for rank, (role, score) in enumerate(results, start=1):
                print(f"  {rank}. {role:<25} Match Score: {round(score * 100, 1)}%")
        except ValueError as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
