import sqlite3
import pandas as pd
import numpy as np
import ast
import random
from llm_explainer import print_explanation
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer

file_path = "./outfits.csv"
try:
    df = pd.read_csv(file_path, encoding="ISO-8859-1")
except FileNotFoundError:
    print("❌ File not found. Please ensure the file path is correct.")
    exit()

df["name"] = df["name"].str.strip().str.lower()
df["outfit_tags"] = df["outfit_tags"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
df["outfit_tags"] = df["outfit_tags"].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)

unavailable_keywords = ["out of stock", "not available", "sold", "oos"]
df = df[~df["name"].str.contains("|".join(unavailable_keywords), case=False, na=False)]

db_path = "./outfits.db"
conn = sqlite3.connect(db_path)
df.to_sql("vibrent_clothes", conn, if_exists="replace", index=False)
conn.execute("CREATE INDEX IF NOT EXISTS idx_name ON vibrent_clothes (name);")

mlb = MultiLabelBinarizer()
tags_encoded = mlb.fit_transform(df["outfit_tags"].apply(lambda x: x.split(", ") if isinstance(x, str) else []))
tags_df = pd.DataFrame(tags_encoded, columns=mlb.classes_)

price_columns = ["retailPrice", "pricePerWeek", "pricePerMonth"]
for col in price_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=price_columns).reset_index(drop=True)

numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

numeric_imputer = SimpleImputer(strategy='mean')
categorical_imputer = SimpleImputer(strategy='most_frequent')

df[numeric_cols] = numeric_imputer.fit_transform(df[numeric_cols])
df[categorical_cols] = categorical_imputer.fit_transform(df[categorical_cols])

scaler = StandardScaler()
df_encoded = pd.concat([df[price_columns], tags_df], axis=1)
df_encoded_scaled = scaler.fit_transform(df_encoded)

if np.isnan(df_encoded_scaled).any():
    print("NaN values found. Replacing with mean...")
    imputer = SimpleImputer(strategy='mean')
    df_encoded_scaled_imputed = imputer.fit_transform(df_encoded_scaled)
else:
    df_encoded_scaled_imputed = df_encoded_scaled

if np.isinf(df_encoded_scaled_imputed).any():
    print("Infinite values found. Replacing with finite numbers...")
    df_encoded_scaled_imputed = np.nan_to_num(df_encoded_scaled_imputed, posinf=1e10, neginf=-1e10)

pca = PCA(n_components=min(50, df_encoded.shape[1]))
df_encoded_pca = pca.fit_transform(df_encoded_scaled_imputed)

knn = NearestNeighbors(n_neighbors=min(50, len(df_encoded_pca)), algorithm="brute", metric="cosine")
knn.fit(df_encoded_pca)

user_history = []
previous_recommendations = []

def valid_outfit_index(index):
    return 0 <= index < len(df)

def recommend_outfits(outfit_name=None, n=10, price_sensitivity=0.7, tag_sensitivity=0.3):
    global previous_recommendations
    
    outfit_tags = []
    
    if outfit_name:
        outfit_name = outfit_name.strip().lower()
        query = "SELECT rowid, outfit_tags, retailPrice FROM vibrent_clothes WHERE name LIKE ? LIMIT 1"
        result = conn.execute(query, (f"%{outfit_name}%",)).fetchone()
        
        if not result:
            print("❌ Outfit not found. Try a different name.")
            return
        
        outfit_index = result[0] - 1
        if not valid_outfit_index(outfit_index):
            print("❌ Outfit index out of range. Try another search.")
            return

        outfit_tags = result[1].split(", ") if result[1] else []
        target_price = result[2]

        if outfit_index not in user_history:
            user_history.append(outfit_index)
    
    valid_history = [i for i in user_history if valid_outfit_index(i)]
    if not valid_history:
        print("❌ No valid outfit history found.")
        return

    history_vectors = np.array([df_encoded_pca[i] for i in valid_history])
    weights = np.linspace(1, 2, len(valid_history))
    weighted_avg_vector = np.average(history_vectors, axis=0, weights=weights).reshape(1, -1)

    distances, indices = knn.kneighbors(weighted_avg_vector, n_neighbors=min(30, len(df)))  
    candidate_indices = [i for i in indices[0] if valid_outfit_index(i)]

    if outfit_name:
        # Calculate tag similarity
        target_tags = tags_df.iloc[outfit_index]
        tag_similarities = np.dot(tags_df.iloc[candidate_indices], target_tags) / (np.linalg.norm(tags_df.iloc[candidate_indices], axis=1) * np.linalg.norm(target_tags))
        
        # Calculate price differences
        price_diffs = np.abs(df.iloc[candidate_indices]["retailPrice"] - target_price)
        price_scores = np.exp(-price_diffs**2 / (2 * (price_sensitivity * np.std(df["retailPrice"]))**2))
        
        # Combine tag and price scores
        combined_scores = (1 - price_sensitivity - tag_sensitivity) * distances[0][:len(candidate_indices)] + price_sensitivity * (1 - price_scores) + tag_sensitivity * tag_similarities
        
        sorted_indices = [candidate_indices[i] for i in np.argsort(combined_scores)]
    else:
        sorted_indices = candidate_indices

    combined_indices = list(set(sorted_indices + previous_recommendations))
    random.shuffle(combined_indices)
    
    final_indices = [i for i in combined_indices if valid_outfit_index(i)][:n]
    previous_recommendations = final_indices[:n]

    recommendations = df.iloc[final_indices][["name", "retailPrice", "outfit_tags"]]
    recommendations = recommendations.sort_values(by="retailPrice", ascending=True, inplace=False)
    
    recommendations["retailPrice"] = recommendations["retailPrice"].apply(lambda x: f"${x:,.2f}")

    return recommendations

while True:
    user_input = input("Enter outfit name (type 'done' to finish searching): ")
    if user_input.lower() == 'done':
        break
    print(recommend_outfits(user_input, price_sensitivity=0.5, tag_sensitivity=1))

final_recommendation_count = int(input("Number of final recommendations: "))
final_recommendations = recommend_outfits(n=final_recommendation_count, price_sensitivity=0.5, tag_sensitivity=1)
print(final_recommendations)
print_explanation([df.iloc[i]["name"] for i in user_history if valid_outfit_index(i)], final_recommendations)

conn.close()