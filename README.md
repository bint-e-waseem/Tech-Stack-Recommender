# Tech-Stack-Recommender
Tech Stack Recommender

A content-based recommendation engine built with TF-IDF and Cosine Similarity

Project 3 — AI Recommendation Logic | DecodeLabs AI Engineering Track (2026)

Overview

This project maps a user's raw technical skills to their most relevant career paths, using the same core mathematical principles that power real-world recommendation systems at companies like Netflix and Amazon.

Rather than relying on collaborative filtering (which needs large historical user datasets), this engine uses content-based filtering — matching user input directly to item attributes through pure similarity logic. That makes it accurate from the very first interaction, with no "cold start" delay.

Example: A user inputs ["Python", "Cloud Computing", "Automation"] and the engine returns a ranked, percentage-scored list of the job roles that most closely align with those skills.

How It Works

The system follows a strict Input → Process → Output architecture:

Stage	What Happens
Input	User provides 3+ skills (explicit preferences)
Process	Skills and job roles are converted into weighted numerical vectors, then compared mathematically
Output	A ranked, filtered Top-N list of the best-matching roles
The 4-Step Pipeline
Ingestion — Capture and normalize the user's skill input
Scoring — Calculate a Cosine Similarity score between the user's profile and every job role in the dataset
Sorting — Rank all roles from highest to lowest similarity score
Filtering — Truncate the list to the Top 3 matches, preventing choice overload
The Math
TF-IDF (Term Frequency – Inverse Document Frequency)

Machines don't understand words like "Python" or "Cloud" — they understand numbers. TF-IDF converts each skill list into a weighted vector:

Term Frequency (TF): How often a skill appears within a given role's profile
Inverse Document Frequency (IDF): Penalizes skills that appear across many roles (generic, low-signal) and rewards skills that are unique to just a few (specific, high-signal)
TF  = (Count of term t in document d) / (Total terms in document d)
IDF = log(Total Documents / Documents containing term t)

This ensures a rare, descriptive skill like Kubernetes carries more weight than a common one like Python, which appears across nearly every technical role.

Cosine Similarity

Once every skill list is a vector, the engine measures the angle between the user's vector and each job role's vector — not the raw distance. This makes it robust to differences in profile size (e.g., a user with 3 skills vs. a role with 7 listed skills).

cos(θ) = (A · B) / (‖A‖ × ‖B‖)
Score	Meaning
1.0	Perfectly aligned — identical skill orientation
0.0	No shared characteristics (orthogonal)
< 0	Not applicable here (TF-IDF values are non-negative)
Project Structure
tech-stack-recommender/
├── recommender.py     # Core engine: TF-IDF + Cosine Similarity pipeline
├── raw_skills.csv      # Dataset: 12 job roles mapped to required skills
└── README.md           # Project documentation (this file)
Running the Project

Requirements: Python 3.7+ (no external libraries — pure standard library implementation)

bash
python3 recommender.py

The script will:

Run a built-in demo using sample skills (Python, Cloud Computing, Automation)
Prompt you to enter your own comma-separated skills for a live, personalized recommendation

Sample Output:

User Input Skills: ['Python', 'Cloud Computing', 'Automation']

Top 3 Recommended Career Paths:
------------------------------------------------------------
  1. Security Engineer         Match Score: 50.4%
  2. Cloud Architect           Match Score: 38.0%
  3. Systems Administrator     Match Score: 36.7%
------------------------------------------------------------
Design Decisions

Why content-based filtering, not collaborative filtering? Collaborative filtering requires large volumes of historical interaction data ("users who picked X also picked Y"). Content-based filtering maps user input directly to item attributes, so it works accurately from day one — no cold start required for new items, and minimal setup for new users.

Why Cosine Similarity over Euclidean Distance? Euclidean distance is sensitive to vector magnitude — a job role with a longer skill list would appear artificially "farther" from the user even with identical relevant skills. Cosine similarity measures orientation instead, making it the industry standard for text and preference-based matching.

Handling the Cold Start Problem A brand-new user with no history produces a zero-vector, which yields a similarity score of zero against everything. This engine mitigates that by requiring a minimum of 3 explicit skill inputs at ingestion — effectively an onboarding step that bootstraps a usable baseline vector immediately.

Key Skills Demonstrated
Vector space modeling & feature extraction
Statistical weighting (TF-IDF)
Similarity/distance metrics (Cosine Similarity)
Algorithm design (4-stage ranking pipeline)
Clean, documented, dependency-free Python
Author

Built as part of the DecodeLabs Artificial Intelligence Training Kit, Batch 2026.
