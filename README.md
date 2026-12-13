# AI Scholarship Recommendation System

- **Task ID:** AI-EI-009
- **Domain:** Educational Institution Solutions (Machine Learning)
- **Internship:** Data Alcott Systems

## Overview
A scholarship recommendation system built with **Python**, **Pandas**, and **Scikit-learn** that filters scholarships by eligibility criteria and ranks matches using content-based filtering (`TfidfVectorizer` and cosine similarity) with a CSV dataset (no database required).

## Project Structure
- `data/scholarships.csv` — Scholarship dataset
- `src/recommender.py` — Eligibility filtering and recommendation engine
- `requirements.txt` — Python package dependencies

## Setup and Run
```bash
pip install -r requirements.txt
python src/recommender.py
