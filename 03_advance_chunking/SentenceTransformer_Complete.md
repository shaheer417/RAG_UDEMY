## 1. SentenceTransformer

```python
from sentence_transformers import SentenceTransformer
```

- `sentence_transformers` is a Python library used to convert text into numerical vectors (embeddings).
- `SentenceTransformer` is a class that allows us to load a pre-trained embedding model and generate embeddings.

**Example:**

```python
model = SentenceTransformer("all-MiniLM-L6-v2")

sentence = "LangChain is a framework for building LLM applications."

embedding = model.encode(sentence)
```

The `encode()` method converts the sentence into a numerical vector containing 384 dimensions for this particular model.

```text
"LangChain is a framework for building LLM applications."
                         ↓
                SentenceTransformer
                 all-MiniLM-L6-v2
                         ↓
         [0.024, -0.135, 0.087, ..., 0.056]
          Illustrative 384-dimensional embedding
```

## 2. cosine_similarity

```python
from sklearn.metrics.pairwise import cosine_similarity
```

- `sklearn` is a Python machine learning library called Scikit-learn.
- `metrics.pairwise` is a module containing functions for comparing vectors.
- `cosine_similarity` is a function that measures similarity between two vectors based on their direction.

**Example:**

```python
sentence1 = "I love programming."
sentence2 = "I enjoy coding."

embedding1 = model.encode([sentence1])
embedding2 = model.encode([sentence2])

similarity = cosine_similarity(embedding1, embedding2)

print(similarity)
```

Suppose the output is:

```python
[[0.89]]
```

This indicates high similarity between the sentence embeddings.

```text
     Similar          Orthogonal          Opposite

        ↗ ↗                ↑                  ↗
       •                   • →               •
                                            ↙

     Near 1             Near 0             Near -1
```

Cosine similarity compares the direction of two vectors.

| Cosine similarity | Meaning |
|---|---|
| 1.0 | Same vector direction |
| 0.9 | Highly similar |
| 0.7 | Relatively similar |
| 0.0 | No directional similarity |
| -1.0 | Opposite vector directions |

## 3. Role in Semantic Chunking

Both imports work together in your notebook.

```text
Original text
Split text into individual sentences
                ↓
SentenceTransformer
Convert sentences into embeddings
                ↓
cosine_similarity
Compare consecutive sentence embeddings
                ↓
Threshold comparison (0.7)
Decide whether to group or separate sentences
                ↓
Semantic chunks
Group semantically related sentences
```

**Simply remember:**

- `SentenceTransformer` → Converts text into embeddings.
- `cosine_similarity` → Compares those embeddings to measure semantic similarity.

Together, they form the foundation of your manual semantic chunking implementation.

---
---
---
---
---
---
---



