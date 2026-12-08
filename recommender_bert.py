import sqlite3
import pandas as pd
import numpy as np
import ast
import torch
from llm_explainer import print_explanation
from transformers import BertTokenizer, BertModel

# Load BERT model and tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

def get_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].squeeze().numpy()

# Load dataset
file_path = "./outfits.csv"
df = pd.read_csv(file_path, encoding="ISO-8859-1")

df["name"] = df["name"].str.strip().str.lower()
df["outfit_tags"] = df["outfit_tags"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
df["outfit_tags"] = df["outfit_tags"].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)
df["description"] = df["description"].astype(str).str.lower().fillna("")
df["outfit_tags"] = df["outfit_tags"].astype(str).str.lower().fillna("")

# Filter out unavailable items
unavailable_keywords = ["out of stock", "not available", "sold", "oos"]
df = df[~df["name"].str.contains("|".join(unavailable_keywords), case=False, na=False)]

df["retailPrice"] = pd.to_numeric(df["retailPrice"], errors='coerce').fillna(df["retailPrice"].mean())

# Generate separate embeddings for tags and descriptions
df["description_embedding"] = df["description"].apply(get_embedding)
df["tags_embedding"] = df["outfit_tags"].apply(get_embedding)

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def knn(input_embedding, embeddings, k=10):
    distances = [(idx, euclidean_distance(input_embedding, emb)) for idx, emb in enumerate(embeddings)]
    distances.sort(key=lambda x: x[1])
    return [idx for idx, _ in distances[:k]]

def recommend_outfits(outfit_name=None, n=10, price_sensitivity=0.5, description_weight=0.5, tags_weight=0.5):
    if outfit_name:
        outfit_name = outfit_name.strip().lower()
        outfit_row = df[df["name"].str.contains(outfit_name, case=False, na=False)]
        if outfit_row.empty:
            print("❌ Outfit not found. Try a different name.")
            return

        outfit_idx = outfit_row.index[0]
        input_desc_emb = df.loc[outfit_idx, "description_embedding"]
        input_tags_emb = df.loc[outfit_idx, "tags_embedding"]
        input_price = df.loc[outfit_idx, "retailPrice"]

        if outfit_idx not in user_history:
            user_history.append(outfit_idx)
    
    valid_history = [i for i in user_history if i in df.index]
    if not valid_history:
        print("❌ No valid outfit history found.")
        return

    desc_embeddings = df["description_embedding"].tolist()
    tags_embeddings = df["tags_embedding"].tolist()

    history_desc_emb = np.mean([desc_embeddings[i] for i in valid_history], axis=0)
    history_tags_emb = np.mean([tags_embeddings[i] for i in valid_history], axis=0)
    history_price = np.mean([df.loc[i, "retailPrice"] for i in valid_history])

    desc_neighbors = knn(history_desc_emb, desc_embeddings, k=n*2)
    tags_neighbors = knn(history_tags_emb, tags_embeddings, k=n*2)

    combined_scores = {}
    for i in desc_neighbors:
        combined_scores[i] = description_weight * (1 / (1 + euclidean_distance(history_desc_emb, desc_embeddings[i])))
    for i in tags_neighbors:
        combined_scores[i] = combined_scores.get(i, 0) + tags_weight * (1 / (1 + euclidean_distance(history_tags_emb, tags_embeddings[i])))

    sorted_indices = sorted(combined_scores, key=combined_scores.get, reverse=True)[:n*2]

    prices = df.loc[sorted_indices, "retailPrice"].values
    price_diffs = np.abs(prices - history_price)
    price_scores = np.exp(-price_diffs**2 / (2 * (price_sensitivity * np.std(df["retailPrice"]))**2))

    sorted_indices = [sorted_indices[i] for i in np.argsort(-price_scores)[:n]]
    recommendations = df.iloc[sorted_indices][["name", "retailPrice", "outfit_tags"]]
    recommendations = recommendations.sort_values(by="retailPrice", ascending=True)
    recommendations["retailPrice"] = recommendations["retailPrice"].apply(lambda x: f"${x:,.2f}")
    return recommendations

# Example usage
user_history = []
previous_recommendations = []

while True:
    user_input = input("Enter outfit name (type 'done' to finish searching): ")
    if user_input.lower() == 'done':
        break
    recommendations = recommend_outfits(user_input, n=10, price_sensitivity=0.5)
    if recommendations is not None:
        print(recommendations)

final_recommendation_count = int(input("Number of final recommendations: "))
final_recommendations = recommend_outfits(n=final_recommendation_count, price_sensitivity=0.5)
print(final_recommendations)
print_explanation([df.loc[i, "name"] for i in user_history if i in df.index], final_recommendations)
