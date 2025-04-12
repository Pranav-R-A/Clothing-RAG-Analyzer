import sqlite3
import pandas as pd
import numpy as np
import ast
import random
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import BallTree
from sklearn.impute import SimpleImputer
from transformers import AutoModel, AutoTokenizer
import torch
from numba import njit
import multiprocessing
from joblib import Parallel, delayed

# Load dataset
file_path = "./outfits.csv"
try:
    df = pd.read_csv(file_path, encoding="ISO-8859-1")
except FileNotFoundError:
    print("❌ File not found. Please ensure the file path is correct.")
    exit()

# Normalize outfit names and tags
df["name"] = df["name"].str.strip().str.lower()
df["outfit_tags"] = df["outfit_tags"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
df["outfit_tags"] = df["outfit_tags"].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)

# Remove out-of-stock items
unavailable_keywords = ["out of stock", "not available", "sold", "oos"]
df = df[~df["name"].str.contains("|".join(unavailable_keywords), case=False, na=False)]

# Save to SQLite database
db_path = "./outfits.db"
conn = sqlite3.connect(db_path)
df.to_sql("vibrent_clothes", conn, if_exists="replace", index=False)
conn.execute("CREATE INDEX IF NOT EXISTS idx_name ON vibrent_clothes (name);")
conn.execute("CREATE INDEX IF NOT EXISTS idx_retailPrice ON vibrent_clothes (retailPrice);")

# Encode outfit tags
mlb = MultiLabelBinarizer()
tags_encoded = mlb.fit_transform(df["outfit_tags"].apply(lambda x: x.split(", ") if isinstance(x, str) else []))
tags_df = pd.DataFrame(tags_encoded, columns=mlb.classes_)

# Convert price columns to numeric
price_columns = ["retailPrice", "pricePerWeek", "pricePerMonth"]
for col in price_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop all rows with NaN values in price columns
df = df.dropna(subset=price_columns).reset_index(drop=True)

# Separate numeric and categorical columns
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

# Create imputers
numeric_imputer = SimpleImputer(strategy='mean')
categorical_imputer = SimpleImputer(strategy='most_frequent')

# Apply imputers
df[numeric_cols] = numeric_imputer.fit_transform(df[numeric_cols])
df[categorical_cols] = categorical_imputer.fit_transform(df[categorical_cols])

# Standardize and encode data
scaler = StandardScaler()
df_encoded = pd.concat([df[price_columns], tags_df], axis=1)
df_encoded_scaled = scaler.fit_transform(df_encoded)

# Check for NaN and infinite values
if np.isnan(df_encoded_scaled).any():
    print("NaN values found. Replacing with mean...")
    imputer = SimpleImputer(strategy='mean')
    df_encoded_scaled_imputed = imputer.fit_transform(df_encoded_scaled)
else:
    df_encoded_scaled_imputed = df_encoded_scaled

if np.isinf(df_encoded_scaled_imputed).any():
    print("Infinite values found. Replacing with finite numbers...")
    df_encoded_scaled_imputed = np.nan_to_num(df_encoded_scaled_imputed, posinf=1e10, neginf=-1e10)

# Apply PCA
pca = PCA(n_components=min(50, df_encoded.shape[1]))
df_encoded_pca = pca.fit_transform(df_encoded_scaled_imputed)

# NLP Integration for Outfit Names
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")

def get_name_embeddings(names):
    inputs = tokenizer(names, return_tensors="pt", padding=True, truncation=True)
    outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0, :]  # Use the embedding of the first token (CLS)
    return embeddings.detach().numpy()

# Generate name embeddings
name_embeddings = get_name_embeddings(df["name"].tolist())

# Combine PCA features with name embeddings
combined_features = np.concatenate((df_encoded_pca, name_embeddings), axis=1)

# Train BallTree model
ball_tree = BallTree(combined_features, leaf_size=40)

# User history and recommendation tracking
user_history = []
previous_recommendations = []

def valid_outfit_index(index):
    return 0 <= index < len(df)

def parallel_task(index):
    # Perform some task here
    distances, indices = ball_tree.query(combined_features[index], k=30)
    return indices

def recommend_outfits(outfit_name=None, n=10, price_sensitivity=0.7, tag_sensitivity=0.3):
    global previous_recommendations
    
    outfit_tags = []
    
    if outfit_name:
        outfit_name = outfit_name.strip().lower()
        
        # Generate embedding for user input
        user_input_embedding = get_name_embeddings([outfit_name])[0]
        
        # Find closest matching outfit names
        name_embeddings = name_embeddings
        similarities = np.dot(name_embeddings, user_input_embedding) / (np.linalg.norm(name_embeddings, axis=1) * np.linalg.norm(user_input_embedding))
        closest_indices = np.argsort(-similarities)[:5]  # Get indices of top 5 closest matches
        
        # Query database for closest matching outfits
        closest_outfits = []
        for index in closest_indices:
            query = "SELECT rowid, outfit_tags, retailPrice FROM vibrent_clothes WHERE rowid = ?"
            result = conn.execute(query, (index + 1,)).fetchone()
            if result:
                closest_outfits.append({
                    "rowid": result[0],
                    "outfit_tags": result[1],
                    "retailPrice": result[2]
                })
        
        if not closest_outfits:
            print("❌ No matching outfits found.")
            return
        
        # Use the first closest match for further processing
        closest_outfit = closest_outfits[0]
        outfit_index = closest_outfit["rowid"] - 1
        if not valid_outfit_index(outfit_index):
            print("❌ Outfit index out of range. Try another search.")
            return

        outfit_tags = closest_outfit["outfit_tags"].split(", ") if closest_outfit["outfit_tags"] else []
        target_price = closest_outfit["retailPrice"]

        if outfit_index not in user_history:
            user_history.append(outfit_index)
    
    valid_history = [i for i in user_history if valid_outfit_index(i)]
    if not valid_history:
        print("❌ No valid outfit history found.")
        return

    # Parallelize nearest neighbors query
    with multiprocessing.Pool() as pool:
        indices_list = pool.map(parallel_task, valid_history)
    
    # Combine indices
    candidate_indices = set()
    for indices in indices_list:
        candidate_indices.update(indices)
    
    candidate_indices = list(candidate_indices)
    
    if outfit_name:
        # Calculate tag similarity using tags from the searched outfit
        target_tags = [tag for tag in outfit_tags if tag]
        tag_similarities = []
        for index in candidate_indices:
            candidate_tags = df.iloc[index]["outfit_tags"].split(", ")
            common_tags = set(target_tags) & set(candidate_tags)
            similarity = len(common_tags) / max(len(target_tags), len(candidate_tags))
            tag_similarities.append(similarity)
        
        # Calculate price differences
        price_diffs = np.abs(df.iloc[candidate_indices]["retailPrice"] - target_price)
        price_scores = np.exp(-price_diffs**2 / (2 * (price_sensitivity * np.std(df["retailPrice"]))**2))
        
        # Combine tag and price scores
        combined_scores = (1 - price_sensitivity - tag_sensitivity) * np.array([np.linalg.norm(combined_features[i] - combined_features[outfit_index]) for i in candidate_indices]) + price_sensitivity * (1 - price_scores) + tag_sensitivity * np.array(tag_similarities)
        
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
    print(recommend_outfits(user_input, price_sensitivity=0.7, tag_sensitivity=0.3))

final_recommendation_count = int(input("Number of final recommendations: "))
print(recommend_outfits(n=final_recommendation_count, price_sensitivity=0.9, tag_sensitivity=0.1))

conn.close()