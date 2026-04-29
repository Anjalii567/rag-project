import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests


# 🔹 Step 1: Embedding generate function
def create_embedding(text_list):
    try:
        r = requests.post(
            "http://localhost:11434/api/embed",
            json={
                "model": "bge-m3",
                "input": text_list
            }
        )
        r.raise_for_status()  # error check
        return r.json()["embeddings"]
    except Exception as e:
        print("Embedding Error:", e)
        return None


# 🔹 Step 2: LLM response function
def inference(prompt):
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False
            }
        )
        r.raise_for_status()
        return r.json()["response"]
    except Exception as e:
        print("Inference Error:", e)
        return None


# 🔹 Step 3: Load saved embeddings
try:
    df = joblib.load('embeddings.joblib')
except:
    print("embeddings.joblib file nahi mili ❌")
    exit()


# 🔹 Step 4: User input
incoming_query = input("Ask a Question: ")

# 🔹 Step 5: Query embedding
embedding_result = create_embedding([incoming_query])

if embedding_result is None:
    print("Embedding generate nahi hua ❌")
    exit()

question_embedding = embedding_result[0]


# 🔹 Step 6: Similarity calculate
similarities = cosine_similarity(
    np.vstack(df['embedding'].values),
    [question_embedding]
).flatten()

top_results = 5
max_index = similarities.argsort()[::-1][:top_results]

new_df = df.iloc[max_index]


# 🔹 Step 7: Prompt banana
prompt = f"""
I am teaching web development in my Sigma web development course.

Here are video subtitle chunks:
{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}

---------------------------------

User Question: "{incoming_query}"

Instructions:
- Answer in simple human way
- Batao kis video me aur kis timestamp pe answer milega
- Agar question unrelated hai to mana kar do
"""


# 🔹 Step 8: Save prompt (optional)
with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)


# 🔹 Step 9: Model se response
response = inference(prompt)

if response:
    print("\n🤖 Answer:\n", response)

    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(response)
else:
    print("Response nahi aaya ❌")