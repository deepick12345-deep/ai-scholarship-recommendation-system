import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_scholarships(csv_path: str = "data/scholarships.csv") -> pd.DataFrame:
    """Load scholarship records from a CSV file using Pandas."""
    return pd.read_csv(csv_path)


def filter_eligible_scholarships(df: pd.DataFrame, student_profile: dict) -> pd.DataFrame:
    """Filter scholarships using basic eligibility rules (GPA and country)."""
    filtered_df = df.copy()

    if "gpa" in student_profile and "min_gpa" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["min_gpa"] <= float(student_profile["gpa"])]

    if student_profile.get("country") and "country" in filtered_df.columns:
        country = str(student_profile["country"]).strip().lower()
        country_matches = filtered_df[
            filtered_df["country"].fillna("").str.lower().isin([country, "global", "all"])
        ]
        if not country_matches.empty:
            filtered_df = country_matches

    return filtered_df


def recommend_scholarships(
    student_profile: dict,
    csv_path: str = "data/scholarships.csv",
    top_n: int = 5,
) -> pd.DataFrame:
    """Recommend scholarships using eligibility filtering and TF-IDF cosine similarity."""
    df = load_scholarships(csv_path)
    eligible_df = filter_eligible_scholarships(df, student_profile)

    if eligible_df.empty:
        return eligible_df

    text_columns = [col for col in ["title", "field", "country", "description"] if col in eligible_df.columns]
    scholarship_texts = eligible_df[text_columns].fillna("").agg(" ".join, axis=1).tolist()

    student_query = " ".join(
        str(student_profile.get(key, ""))
        for key in ["field", "interests", "country", "degree"]
    ).strip()

    if not student_query:
        result = eligible_df.copy()
        result["similarity_score"] = 1.0
        return result.head(top_n)

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(scholarship_texts + [student_query])

    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    ranked_df = eligible_df.copy()
    ranked_df["similarity_score"] = scores.round(4)

    return ranked_df.sort_values(by="similarity_score", ascending=False).head(top_n)


if __name__ == "__main__":
    sample_student = {
        "gpa": 3.6,
        "field": "Computer Science AI",
        "country": "India",
        "interests": "machine learning data science python",
    }
    recommendations = recommend_scholarships(sample_student)
    print(recommendations[["scholarship_id", "title", "field", "similarity_score"]])
  
