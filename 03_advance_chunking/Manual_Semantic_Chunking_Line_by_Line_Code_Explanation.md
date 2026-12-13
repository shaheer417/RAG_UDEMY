# Manual Semantic Chunking — Line-by-Line Code Explanation

This code implements **Semantic Chunking from scratch using Python**, without using LangChain's built-in `SemanticChunker` class.

The main purpose of this code is to divide a large piece of text into smaller, meaningful chunks by comparing the semantic similarity between consecutive sentences.

Unlike traditional chunking, which divides text based on a fixed number of characters or tokens, semantic chunking divides text based on its meaning.

## 1. Understanding the overall workflow

Before understanding each line of code, let's understand what the complete code is trying to achieve.

```text
Original Text
Contains five sentences
        ↓
Split into Sentences
Using Python list comprehension
        ↓
Generate Embeddings
Using SentenceTransformer
        ↓
Compare Consecutive Sentences
Using cosine_similarity
        ↓
Check Similarity Threshold
Threshold = 0.7
        ↓
Similarity ≥ 0.7                 Similarity < 0.7
        ↓                               ↓
Add sentence to current chunk   Save current chunk and start a new chunk
        ↓                               ↓
                 Final Semantic Chunks
```

# 2. Initialize the embedding model

```python
## Initialize the model
model = SentenceTransformer('all-MiniLM-L6-v2')
```

### Explanation

`SentenceTransformer` is a class that allows us to load a pre-trained embedding model.

`all-MiniLM-L6-v2` is the name of the pre-trained embedding model that we want to use.

`model` is a variable that stores the instance (object) of the `SentenceTransformer` class.

Whenever we want to convert text into embeddings, we can use this object.

For example:

```python
embedding = model.encode("I love Python programming.")
```

This model converts the sentence into a numerical vector containing **384 dimensions**.

### Mental diagram

```text
"I love Python programming."
        ↓
model.encode()
all-MiniLM-L6-v2
        ↓
[0.12, -0.35, 0.67, ..., 0.23]
Illustrative 384-dimensional embedding
```

At this stage, we have only initialized the embedding model. We have not yet generated embeddings for our sample text.

# 3. Define the sample text

```python
## Sample text
text = """
LangChain is a framework for building applications with LLMs.
Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.
You can create chains, agents, memory, and retrievers.
The Eiffel Tower is located in Paris.
France is a popular tourist destination.
"""
```

### Explanation

`text` is a variable that stores a string.

The triple quotation marks `"""` allow us to create a multiline string in Python.

Our sample text contains five sentences discussing two broad topics.

| Sentence | Topic |
|---|---|
| Sentence 1 | LangChain framework |
| Sentence 2 | LangChain modular abstractions |
| Sentence 3 | Chains, agents, memory and retrievers |
| Sentence 4 | Eiffel Tower and Paris |
| Sentence 5 | France and tourism |

The purpose of semantic chunking is to identify related sentences automatically based on their meaning.

We are not manually telling the model which sentences belong to which topic.

# 4. Step 1 — Split text into individual sentences

```python
sentences = [s.strip() for s in text.split("\n") if s.strip()]
```
This line of code is a **Python list comprehension** when enclosed in square brackets.

```python
sentences = [s.strip() for s in text.split("\n") if s.strip()]
```

The main purpose of this code is to split the text into individual lines, remove unnecessary whitespace, and eliminate empty strings.

## 1. Understanding each part

| Code | Responsibility |
|---|---|
| `text.split("\n")` | Splits the text wherever a newline occurs. |
| `for s in text.split("\n")` | Iterates through each element of the resulting list. |
| `if s.strip()` | Checks whether the string is non-empty after removing whitespace. |
| `s.strip()` | Removes whitespace from the beginning and end of the string and adds the cleaned string to the new list. |

## 2. Understanding with an example

```python
text = "\n  Python  \nLangChain\n   \nFastAPI\n"
```

First, `text.split("\n")` produces:

```python
['', '  Python  ', 'LangChain', '   ', 'FastAPI', '']
```

Now, let's understand each iteration.

| Iteration | Value of `s` | `s.strip()` | `if s.strip()` | Action |
|---|---|---|---|---|
| 1 | `''` | `''` | False | Ignore |
| 2 | `'  Python  '` | `'Python'` | True | Add |
| 3 | `'LangChain'` | `'LangChain'` | True | Add |
| 4 | `'   '` | `''` | False | Ignore |
| 5 | `'FastAPI'` | `'FastAPI'` | True | Add |
| 6 | `''` | `''` | False | Ignore |

**Final output:**

```python
['Python', 'LangChain', 'FastAPI']
```

## 3. Order of execution

```text
Step 1: text.split("\n")
Split text into a list
          |
          v
Step 2: for s in ...
Pick one element at a time
          |
          v
Step 3: if s.strip()
Is the cleaned string non-empty?
          |
     +----+----+
     |         |
   True       False
     |         |
     v         v
Execute       Skip the current
s.strip()     element
and add to
 the list
     |         |
     +----+----+
          |
          v
Repeat for every element
```

## 4. Equivalent traditional for loop

We can write exactly the same logic without list comprehension.

```python
sentences = []

for s in text.split("\n"):

    if s.strip():

        sentences.append(s.strip())
```

## 5. Why are we using `s.strip()` twice?

```python
[s.strip() for s in text.split("\n") if s.strip()]
```

Both have different responsibilities.

- **First `s.strip()`** — Cleans the string before adding it to the list.
- **Second `s.strip()`** — Checks whether the cleaned string is empty or non-empty.

Simply remember the general structure of list comprehension:

```python
[expression for variable in iterable if condition]
```

Although the expression is written first, Python evaluates the condition before executing the expression for each element.

---

Yes, your understanding is correct. **Our requirement is to convert the entire multiline string into a Python list in which each individual sentence is stored as a separate string.**

Let's understand how our list comprehension achieves this requirement using your actual paragraph.

## 1. Original text

```python
text = """
LangChain is a framework for building applications with LLMs.
Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.
You can create chains, agents, memory, and retrievers.
The Eiffel Tower is located in Paris.
France is a popular tourist destination.
"""
```

Currently, `text` is a single multiline string, not a list.

```python
print(type(text))
```

Output:

```python
<class 'str'>
```

## 2. Understanding the newline characters

Although we cannot normally see them, Python stores a newline character `\n` wherever a new line begins in this string.

Internally, our string contains:

**`\n`**

LangChain is a framework for building applications with LLMs. **`\n`**

Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone. **`\n`**

You can create chains, agents, memory, and retrievers. **`\n`**

The Eiffel Tower is located in Paris. **`\n`**

France is a popular tourist destination. **`\n`**

*Highlighted \n represents a newline character.*

You can verify these newline characters in your Jupyter Notebook by executing:

```python
print(repr(text))
```

The `repr()` function shows the string representation, including newline characters.

## 3. Step 1 — Execute `text.split("\n")`

```python
text.split("\n")
```

Whenever Python encounters a `\n` character, it splits the string at that position.

The result will be:

```python
[
    '',
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.',
    'France is a popular tourist destination.',
    ''
]
```

Now our single multiline string has been converted into a list containing seven string elements.

However, we have one problem: the first and last elements are empty strings.

```text
[0] ''                                                                                           ✗
[1] LangChain is a framework for building applications with LLMs.                                 ✓
[2] Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.   ✓
[3] You can create chains, agents, memory, and retrievers.                                        ✓
[4] The Eiffel Tower is located in Paris.                                                        ✓
[5] France is a popular tourist destination.                                                     ✓
[6] ''                                                                                           ✗
```

Total elements: 7 | Actual sentences: 5 | Empty strings: 2

## 4. Step 2 — Apply the list comprehension

```python
sentences = [s.strip() for s in text.split("\n") if s.strip()]
```

Now Python iterates through each of these seven elements and checks the `if s.strip()` condition.

| Iteration | Value of `s` | `if s.strip()` | Action |
|---|---|---|---|
| 1 | Empty string | False | Ignore |
| 2 | LangChain is a framework... | True | Append |
| 3 | Langchain provides modular abstractions... | True | Append |
| 4 | You can create chains... | True | Append |
| 5 | The Eiffel Tower is located in Paris. | True | Append |
| 6 | France is a popular tourist destination. | True | Append |
| 7 | Empty string | False | Ignore |

### Interactive execution of list comprehension

#### Iteration 1 of 7

`s = element [0]`

**Current value of s**

```python
''
```

`if s.strip()` — False

Skip the empty string. Nothing is appended to the new list.

**Current state of `sentences`**

```python
[]
```

Total sentences collected: 0

#### Iteration 2 of 7

`s = element [1]`

**Current value of s**

```python
'LangChain is a framework for building applications with LLMs.'
```

`if s.strip()` — True

Execute `s.strip()` and append the sentence to the new list.

**Current state of `sentences`**

```python
[
    'LangChain is a framework for building applications with LLMs.'
]
```

Total sentences collected: 1

#### Iteration 3 of 7

`s = element [2]`

**Current value of s**

```python
'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.'
```

`if s.strip()` — True

Execute `s.strip()` and append the sentence to the new list.

**Current state of `sentences`**

```python
[
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.'
]
```

Total sentences collected: 2

#### Iteration 4 of 7

`s = element [3]`

**Current value of s**

```python
'You can create chains, agents, memory, and retrievers.'
```

`if s.strip()` — True

Execute `s.strip()` and append the sentence to the new list.

**Current state of `sentences`**

```python
[
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.'
]
```

Total sentences collected: 3

#### Iteration 5 of 7

`s = element [4]`

**Current value of s**

```python
'The Eiffel Tower is located in Paris.'
```

`if s.strip()` — True

Execute `s.strip()` and append the sentence to the new list.

**Current state of `sentences`**

```python
[
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.'
]
```

Total sentences collected: 4

#### Iteration 6 of 7

`s = element [5]`

**Current value of s**

```python
'France is a popular tourist destination.'
```

`if s.strip()` — True

Execute `s.strip()` and append the sentence to the new list.

**Current state of `sentences`**

```python
[
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.',
    'France is a popular tourist destination.'
]
```

Total sentences collected: 5

#### Iteration 7 of 7

`s = element [6]`

**Current value of s**

```python
''
```

`if s.strip()` — False

Skip the empty string. Nothing is appended to the new list.

**Current state of `sentences`**

```python
[
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.',
    'France is a popular tourist destination.'
]
```

Total sentences collected: 5

## 5. Final output

After completing all seven iterations, the final value of `sentences` will be:

```python
sentences = [
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.',
    'France is a popular tourist destination.'
]
```

Now we have successfully achieved our requirement.

```python
print(type(sentences))
print(len(sentences))
print(type(sentences[0]))
```

Output:

```python
<class 'list'>
5
<class 'str'>
```

This means we have a Python list containing five elements, where each element is an individual sentence of string data type.

## 6. Complete mental diagram

```text
Original multiline string
Data type: str
          |
          v
text.split("\n")
Split the string at newline characters
          |
          v
['', S1, S2, S3, S4, S5, '']
List containing seven string elements
          |
          v
if s.strip()
Filter out empty strings
          |
          v
s.strip()
Clean and collect each valid sentence
          |
          v
Final list of sentences
[S1, S2, S3, S4, S5]
Data type: list[str]
          |
          v
model.encode(sentences)
Ready for embedding generation
```

## 7. One very important conceptual point

Our code is splitting the text based on **newline characters, not full stops or sentence boundaries.**

It works successfully in our semantic chunking implementation because every sentence is written on a separate line.

However, suppose our paragraph is written like this:

```python
text = """
I love Python. I am learning FastAPI. I am also learning LangChain.
"""
```

If we execute the same list comprehension:

```python
sentences = [s.strip() for s in text.split("\n") if s.strip()]
```

The output will be:

```python
[
    'I love Python. I am learning FastAPI. I am also learning LangChain.'
]
```

We will get only one element instead of three because there are no newline characters between these sentences.

For this simple example, we could use:

```python
sentences = [s.strip() for s in text.split(".") if s.strip()]
```

Output:

```python
[
    'I love Python',
    'I am learning FastAPI',
    'I am also learning LangChain'
]
```

However, splitting on full stops also has limitations, such as abbreviations and decimal numbers.

**Simply remember:** in our current semantic chunking implementation, we are treating each individual line as a sentence because our sample text is deliberately structured in that format.

---
---
---
This line uses **Python list comprehension**.

The purpose of this line is to perform three operations:

- Split the original text into individual lines.
- Remove unnecessary whitespace from each line.
- Remove empty strings.

Let's understand each part separately.

## 4.1. `text.split("\n")`

```python
text.split("\n")
```

The `split()` method divides a string into multiple parts based on a specified separator.

`\n` represents a newline character.

Whenever Python encounters a newline character, it splits the text at that position.

Example:

```python
text = "Python\nFastAPI\nLangChain"

print(text.split("\n"))
```

Output:

```python
['Python', 'FastAPI', 'LangChain']
```

In our original code, the result of `text.split("\n")` will be:

```python
[
    '',
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.',
    'France is a popular tourist destination.',
    ''
]
```

Notice that there are empty strings at the beginning and end of the list because of the newline characters inside our triple quotation marks.

Also remember that this implementation splits text based on newlines, not grammatical sentence boundaries. It works here because every sentence is written on a separate line.

## 4.2. `for s in text.split("\n")`

```python
for s in text.split("\n")
```

This part iterates through every element of the list returned by the `split()` method.

`s` is a temporary variable that stores one element at a time during each iteration.

| Iteration | Value of `s` |
|---|---|
| 1 | `''` |
| 2 | LangChain is a framework... |
| 3 | Langchain provides modular abstractions... |
| 4 | You can create chains... |
| 5 | The Eiffel Tower is located in Paris. |
| 6 | France is a popular tourist destination. |
| 7 | `''` |

## 4.3. `s.strip()`

The `strip()` method removes unnecessary whitespace from the beginning and end of a string.

Example:

```python
s = "    Learn Python    "

print(s.strip())
```

Output:

```python
Learn Python
```

It does not remove the spaces between words.

## 4.4. `if s.strip()`

```python
if s.strip()
```

This condition checks whether the string contains any content after removing whitespace.

In Python:

```python
bool("")
```

Output:

```python
False
```

Similarly:

```python
bool("LangChain")
```

Output:

```python
True
```

An empty string is considered `False`, whereas a non-empty string is considered `True`.

| Original `s` | `s.strip()` | Condition | Action |
|---|---|---|---|
| `""` | `""` | False | Ignore |
| `"   "` | `""` | False | Ignore |
| `"Python"` | `"Python"` | True | Include |
| `"  LangChain  "` | `"LangChain"` | True | Include |

## 4.5. Understanding the complete list comprehension

```python
sentences = [s.strip() for s in text.split("\n") if s.strip()]
```

The general structure of list comprehension is:

```python
[expression for variable in iterable if condition]
```

| Component | Our code |
|---|---|
| Expression | `s.strip()` |
| Variable | `s` |
| Iterable | `text.split("\n")` |
| Condition | `if s.strip()` |

We can also write the same logic using a traditional `for` loop.

```python
sentences = []

for s in text.split("\n"):

    if s.strip():

        sentences.append(s.strip())
```

Both implementations perform exactly the same operation.

### Final value of `sentences`

```python
[
    'LangChain is a framework for building applications with LLMs.',
    'Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.',
    'You can create chains, agents, memory, and retrievers.',
    'The Eiffel Tower is located in Paris.',
    'France is a popular tourist destination.'
]
```

Now we have a Python list containing five individual sentences.

Each sentence has its own index position.

| Index | Sentence |
|---|---|
| 0 | LangChain is a framework... |
| 1 | Langchain provides modular abstractions... |
| 2 | You can create chains... |
| 3 | The Eiffel Tower is located in Paris. |
| 4 | France is a popular tourist destination. |

# 5. Step 2 — Generate embeddings for each sentence

```python
### sstep 2: Embed each setence
embeddings = model.encode(sentences)
```

### Explanation

The `encode()` method converts each sentence in the `sentences` list into a numerical vector.

Previously, we initialized our model:

```python
model = SentenceTransformer('all-MiniLM-L6-v2')
```

Now we are using that model to generate embeddings.

Instead of passing a single sentence, we are passing the complete list of five sentences to the `encode()` method.

Therefore, the model will generate five separate embeddings.

| Sentence | → | Embedding |
|---|---|---|
| **sentences[0]** — LangChain is a framework... | → | **embeddings[0]** — `[0.12, -0.34, ..., 0.56]` |
| **sentences[1]** — Langchain provides modular... | → | **embeddings[1]** — `[0.15, -0.31, ..., 0.52]` |
| **sentences[2]** — You can create chains... | → | **embeddings[2]** — `[0.23, 0.45, ..., 0.19]` |
| **sentences[3]** — The Eiffel Tower... | → | **embeddings[3]** — `[-0.45, 0.78, ..., 0.21]` |
| **sentences[4]** — France is a popular... | → | **embeddings[4]** — `[-0.31, 0.65, ..., 0.25]` |

*Illustrative embedding values. Each actual embedding contains 384 dimensions.*

## 5.1. Understanding the shape of embeddings

You can execute the following code in your Jupyter Notebook to understand the embeddings.

```python
print(type(embeddings))
```

Expected output:

```python
<class 'numpy.ndarray'>
```

Now check the shape:

```python
print(embeddings.shape)
```

Expected output:

```python
(5, 384)
```

What does `(5, 384)` mean?

- `5` represents the number of sentences.
- `384` represents the number of dimensions in each embedding.

```text
                 384 dimensions
          ┌─────────────────────────────┐
Sentence 1  [ ■ ■ ■ ■ ■ ■ ... ■ ■ ■ ■ ]  ┐
Sentence 2  [ ■ ■ ■ ■ ■ ■ ... ■ ■ ■ ■ ]  │
Sentence 3  [ ■ ■ ■ ■ ■ ■ ... ■ ■ ■ ■ ]  ├─ 5 sentences
Sentence 4  [ ■ ■ ■ ■ ■ ■ ... ■ ■ ■ ■ ]  │
Sentence 5  [ ■ ■ ■ ■ ■ ■ ... ■ ■ ■ ■ ]  ┘

                 Shape: (5, 384)
```

*Simplified representation of the two-dimensional NumPy array.*

You can access the embedding of any individual sentence using its index.

```python
print(embeddings[0])
```

This will print the embedding of the first sentence.

```python
print(embeddings[0].shape)
```

Output:

```python
(384,)
```

The important thing to understand is that the index of each sentence corresponds to the index of its embedding.

```python
sentences[0]  # First sentence
embeddings[0] # Embedding of the first sentence

sentences[1]  # Second sentence
embeddings[1] # Embedding of the second sentence
```

This relationship will become very important when we start comparing consecutive sentences.

# 6. Step 3 — Initialize parameters

```python
threshold = 0.7  # control chunk tightness
chunks = []
current_chunk = [sentences[0]]
```

We are initializing three different variables before starting our semantic grouping process.

## 6.1. `threshold = 0.7`

```python
threshold = 0.7
```

The `threshold` variable defines the minimum cosine similarity required to group two consecutive sentences together.

Our condition will be:

```python
if sim >= threshold:
```

Suppose the cosine similarity between two consecutive sentences is `0.85`.

```python
0.85 >= 0.7
```

The result is `True`. Therefore, both sentences can belong to the same chunk.

However, suppose the similarity is `0.45`.

```python
0.45 >= 0.7
```

The result is `False`. Therefore, we will create a new chunk.

| Cosine similarity | Threshold | Condition | Action |
|---|---|---|---|
| 0.95 | 0.7 | True | Same chunk |
| 0.85 | 0.7 | True | Same chunk |
| 0.70 | 0.7 | True | Same chunk |
| 0.69 | 0.7 | False | New chunk |
| 0.45 | 0.7 | False | New chunk |
| 0.10 | 0.7 | False | New chunk |

### What does chunk tightness mean?

A higher threshold requires sentences to have greater semantic similarity before they can be grouped together.

A lower threshold allows sentences with weaker semantic similarity to be grouped together.

| Threshold | Strictness | Expected result |
|---|---|---|
| 0.3 | Low | Fewer, larger chunks |
| 0.5 | Moderate | Moderately grouped chunks |
| 0.7 | High | More selective grouping |
| 0.9 | Very high | More, smaller chunks |

These are general tendencies, not guaranteed chunk sizes.

### Experiment with the similarity threshold

```text
Threshold: 0.70
Range: 0.0 — 1.0 (step: 0.01)

 S1 ── 0.82 ── S2 ── 0.58 ── S3 ── 0.12 ── S4 ── 0.55 ── S5
      Same chunk      New chunk      New chunk      New chunk

Generated chunks

Chunk 1: S1 + S2
Chunk 2: S3
Chunk 3: S4
Chunk 4: S5

Total chunks: 4
```

| Threshold | Generated chunks | Total chunks |
|---|---|---:|
| 0.00 | S1 + S2 + S3 + S4 + S5 | 1 |
| 0.30 | S1 + S2 + S3; S4 + S5 | 2 |
| 0.50 | S1 + S2 + S3; S4 + S5 | 2 |
| 0.70 (Reset) | S1 + S2; S3; S4; S5 | 4 |
| 0.90 | S1; S2; S3; S4; S5 | 5 |
| 1.00 | S1; S2; S3; S4; S5 | 5 |

*Uses illustrative similarity scores, not measured model output. See the threshold table to see how the same sentences can produce different chunks.*

There is no universal best threshold. It depends on the embedding model, the type of documents, and the required level of semantic similarity.

## 6.2. `chunks = []`

```python
chunks = []
```

This line initializes an empty Python list.

The purpose of this list is to store all the finalized semantic chunks.

Initially:

```python
chunks = []
```

During the execution of our code, completed chunks will be added to this list.

For example:

```python
chunks = [
    "Sentence 1. Sentence 2.",
    "Sentence 3.",
    "Sentence 4.",
    "Sentence 5."
]
```

## 6.3. `current_chunk = [sentences[0]]`

```python
current_chunk = [sentences[0]]
```

This line creates a new list containing the first sentence.

We know that:

```python
sentences[0]
```

Returns:

```python
'LangChain is a framework for building applications with LLMs.'
```

Therefore:

```python
current_chunk = [
    'LangChain is a framework for building applications with LLMs.'
]
```

### Why are we using square brackets?

Without square brackets:

```python
current_chunk = sentences[0]
```

`current_chunk` would be a string.

With square brackets:

```python
current_chunk = [sentences[0]]
```

`current_chunk` becomes a list.

We need a list because we will potentially add more sentences using the `append()` method.

### Why are we adding the first sentence before the loop?

Because the first sentence does not have a previous sentence to compare itself with.

Therefore, we automatically consider the first sentence as the starting point of our first chunk.

### Difference between `chunks` and `current_chunk`

| **chunks** | **current_chunk** |
|---|---|
| Finalized chunks | Chunk under construction |
| `[]` | `[Sentence 1]` |
| Stores all completed chunks. | Stores sentences that are currently being grouped. |

Think of `current_chunk` as a temporary container, whereas `chunks` is the final storage container.

# 7. Step 4 — Semantic grouping based on threshold

This is the most important part of the entire code because it contains the core Python logic responsible for semantic chunking.

```python
for i in range(1, len(sentences)):
    sim = cosine_similarity(
        [embeddings[i - 1]],
        [embeddings[i]]
    )[0][0]

    if sim >= threshold:
        current_chunk.append(sentences[i])
    else:
        chunks.append(" ".join(current_chunk))
        current_chunk = [sentences[i]]
```

Let's understand each line individually.

## 7.1. Understanding the `for` loop

```python
for i in range(1, len(sentences)):
```

First, let's understand:

```python
len(sentences)
```

The `len()` function returns the total number of elements in a list.

Since we have five sentences:

```python
print(len(sentences))
```

Output:

```python
5
```

Therefore, our loop becomes:

```python
for i in range(1, 5):
```

The `range()` function generates numbers starting from the first argument up to, but not including, the second argument.

```python
print(list(range(1, 5)))
```

Output:

```python
[1, 2, 3, 4]
```

Therefore, our loop will execute four times.

| Iteration | Value of `i` |
|---|---|
| 1 | 1 |
| 2 | 2 |
| 3 | 3 |
| 4 | 4 |

### Why are we starting from index 1 instead of index 0?

Because we have already added the first sentence to `current_chunk`.

```python
current_chunk = [sentences[0]]
```

Now we want to compare the second sentence with the first sentence, the third sentence with the second sentence, and so on.

We will use:

```python
i - 1  # Previous sentence index
i      # Current sentence index
```

### Mental diagram

```text
Iteration 1 — i = 1
S1[0] ↔ S2[1] — S3[2] — S4[3] — S5[4]

Iteration 2 — i = 2
S1[0] — S2[1] ↔ S3[2] — S4[3] — S5[4]

Iteration 3 — i = 3
S1[0] — S2[1] — S3[2] ↔ S4[3] — S5[4]

Iteration 4 — i = 4
S1[0] — S2[1] — S3[2] — S4[3] ↔ S5[4]

Left of ↔: Previous sentence (i - 1)
Right of ↔: Current sentence (i)
```

| Iteration | `i` | `i - 1` | Previous sentence | Current sentence |
|---|---:|---:|---|---|
| 1 | 1 | 0 | Sentence 1 | Sentence 2 |
| 2 | 2 | 1 | Sentence 2 | Sentence 3 |
| 3 | 3 | 2 | Sentence 3 | Sentence 4 |
| 4 | 4 | 3 | Sentence 4 | Sentence 5 |

We are comparing only consecutive sentences, not every sentence with every other sentence.

## 7.2. Calculate cosine similarity

```python
sim = cosine_similarity(
    [embeddings[i - 1]],
    [embeddings[i]]
)[0][0]
```

This line calculates the cosine similarity between the embedding of the previous sentence and the embedding of the current sentence.

Let's break it down into smaller parts.

### Part 1 — `embeddings[i - 1]`

```python
embeddings[i - 1]
```

This retrieves the embedding of the previous sentence.

Suppose:

```python
i = 1
```

Then:

```python
embeddings[i - 1]
```

Becomes:

```python
embeddings[1 - 1]
```

Which becomes:

```python
embeddings[0]
```

This is the embedding of the first sentence.

### Part 2 — `embeddings[i]`

```python
embeddings[i]
```

This retrieves the embedding of the current sentence.

Since:

```python
i = 1
```

It becomes:

```python
embeddings[1]
```

This is the embedding of the second sentence.

### Part 3 — Why are we using additional square brackets?

```python
[embeddings[i - 1]]
```

And:

```python
[embeddings[i]]
```

This is a very important Python and machine learning concept.

The `cosine_similarity()` function expects two-dimensional array-like inputs.

Suppose we have the following simplified embeddings containing only three dimensions:

```python
embedding1 = [0.2, 0.4, 0.6]
embedding2 = [0.3, 0.5, 0.7]
```

These are one-dimensional lists.

However, if we add another pair of square brackets:

```python
[embedding1]
```

It becomes:

```python
[[0.2, 0.4, 0.6]]
```

Similarly:

```python
[embedding2]
```

Becomes:

```python
[[0.3, 0.5, 0.7]]
```

Now they represent two-dimensional inputs containing one row and three columns.

| **One-dimensional** | **Two-dimensional** |
|---|---|
| `embeddings[0]` | `[embeddings[0]]` |
| `[0.2, 0.4, 0.6]` | `[[0.2, 0.4, 0.6]]` |
| Actual embedding shape: (384,) | Effective array shape: (1, 384) |

You can verify this in your Jupyter Notebook.

```python
import numpy as np

print(embeddings[0].shape)

print(np.array([embeddings[0]]).shape)
```

Output:

```python
(384,)
(1, 384)
```

| Code | Shape | Meaning |
|---|---|---|
| `embeddings` | `(5, 384)` | All five embeddings |
| `embeddings[0]` | `(384,)` | One-dimensional embedding |
| `np.array([embeddings[0]])` | `(1, 384)` | Two-dimensional array containing one embedding |

The additional square brackets ensure that the input structure is suitable for the `cosine_similarity()` function.

### Part 4 — Understanding `cosine_similarity()`

```python
cosine_similarity(
    [embeddings[i - 1]],
    [embeddings[i]]
)
```

This function compares the two embeddings and returns a similarity score based on the direction of the vectors.

Suppose during the first iteration, the function returns:

```python
[[0.82]]
```

Notice that the function returns a two-dimensional NumPy array, not a single numerical value.

This is because `cosine_similarity()` can compare multiple vectors with multiple other vectors.

For our implementation, we are comparing one embedding with one other embedding.

Therefore, the result has the shape:

```python
(1, 1)
```

### Part 5 — Understanding `[0][0]`

```python
cosine_similarity(
    [embeddings[i - 1]],
    [embeddings[i]]
)[0][0]
```

Suppose the output of `cosine_similarity()` is:

```python
[[0.82]]
```

We only need the numerical similarity score, which is `0.82`.

Let's understand how `[0][0]` extracts this value.

```python
result = [[0.82]]
```

First:

```python
result[0]
```

Output:

```python
[0.82]
```

Then:

```python
result[0][0]
```

Output:

```python
0.82
```

### Mental diagram

```text
[[0.82]]
Two-dimensional array
        ↓
[0] — Select the first row
        ↓
[0.82]
One-dimensional array
        ↓
[0] — Select the first element
        ↓
0.82
Single numerical similarity score
```

Another simple Python example:

```python
numbers = [
    [10, 20, 30],
    [40, 50, 60]
]
```

| Code | Output |
|---|---|
| `numbers[0]` | `[10, 20, 30]` |
| `numbers[0][0]` | `10` |
| `numbers[0][1]` | `20` |
| `numbers[1]` | `[40, 50, 60]` |
| `numbers[1][0]` | `40` |
| `numbers[1][2]` | `60` |

The first index selects the row, and the second index selects the element within that row.

### Part 6 — Store the similarity score

```python
sim = cosine_similarity(
    [embeddings[i - 1]],
    [embeddings[i]]
)[0][0]
```

After extracting the numerical value, we store it in the `sim` variable.

For example:

```python
sim = 0.82
```

Now we can easily compare this numerical value with our threshold.

## 7.3. Check whether similarity meets the threshold

```python
if sim >= threshold:
```

This is a Python conditional statement.

The condition checks whether the similarity score is greater than or equal to the threshold.

Suppose:

```python
sim = 0.82
threshold = 0.7
```

Then:

```python
if 0.82 >= 0.7:
```

The condition is `True`.

Therefore, Python executes the code inside the `if` block.

If the condition is `False`, Python executes the code inside the `else` block.

## 7.4. Add the sentence to the current chunk

```python
current_chunk.append(sentences[i])
```

The `append()` method adds a new element to the end of a Python list.

Suppose:

```python
current_chunk = ["Sentence 1"]
```

And:

```python
i = 1
```

Then:

```python
current_chunk.append(sentences[1])
```

For simplicity, assume `sentences[1]` contains `"Sentence 2"`.

After executing the `append()` method:

```python
current_chunk = [
    "Sentence 1",
    "Sentence 2"
]
```

### Mental diagram

```text
Before append()
[Sentence 1]
        +
Sentence 2 (Similarity ≥ 0.7)
        ↓
After append()
[Sentence 1, Sentence 2]

Both sentences now belong to the current chunk.
```

We have not yet added anything to the final `chunks` list because we are still building the current chunk.

## 7.5. Understanding the `else` block

```python
else:
    chunks.append(" ".join(current_chunk))
    current_chunk = [sentences[i]]
```

The `else` block executes whenever the cosine similarity is less than the threshold.

For example:

```python
sim = 0.58
threshold = 0.7
```

The condition becomes:

```python
0.58 >= 0.7
```

The result is `False`.

This means that the current sentence is not sufficiently similar to the previous sentence according to our selected threshold.

Therefore, we perform two operations:

1. Finalize and save the existing chunk.
2. Start a new chunk with the current sentence.

### Part 1 — `" ".join(current_chunk)`

The `join()` method combines multiple strings into a single string.

Suppose:

```python
current_chunk = [
    "Sentence 1.",
    "Sentence 2."
]
```

Now execute:

```python
" ".join(current_chunk)
```

Output:

```python
'Sentence 1. Sentence 2.'
```

The space between the quotation marks acts as a separator.

Let's understand this with another example.

```python
words = ["Python", "FastAPI", "LangChain"]
```

| Code | Output |
|---|---|
| `" ".join(words)` | `Python FastAPI LangChain` |
| `"-".join(words)` | `Python-FastAPI-LangChain` |
| `", ".join(words)` | `Python, FastAPI, LangChain` |
| `"".join(words)` | `PythonFastAPILangChain` |

In our semantic chunking code, we use a space because we want to combine sentences into a readable paragraph.

### Part 2 — `chunks.append(" ".join(current_chunk))`

```python
chunks.append(" ".join(current_chunk))
```

This line performs two operations together.

First, it converts the list of sentences into a single string.

Second, it appends that string to the final `chunks` list.

We could also write this line as:

```python
completed_chunk = " ".join(current_chunk)

chunks.append(completed_chunk)
```

Both approaches perform exactly the same operation.

Suppose before execution:

```python
chunks = []

current_chunk = [
    "Sentence 1.",
    "Sentence 2."
]
```

After executing:

```python
chunks.append(" ".join(current_chunk))
```

The value of `chunks` becomes:

```python
chunks = [
    "Sentence 1. Sentence 2."
]
```

Notice that the first two sentences are now stored as one string representing one finalized chunk.

### Part 3 — `current_chunk = [sentences[i]]`

```python
current_chunk = [sentences[i]]
```

After saving the previous chunk, we need to start building a new chunk.

Suppose:

```python
i = 2
```

Then:

```python
current_chunk = [sentences[2]]
```

For simplicity:

```python
current_chunk = ["Sentence 3."]
```

The previous sentences have already been saved in the `chunks` list.

### Mental diagram of the complete `else` block

```text
Before executing the else block

chunks = []             current_chunk = [S1, S2]

Compare Sentence 2 with Sentence 3
0.58 < 0.7 — False condition
        ↓
chunks.append(" ".join(current_chunk))
Finalize Sentence 1 and Sentence 2
        ↓
current_chunk = [sentences[i]]
Start a new chunk with Sentence 3
        ↓
After executing the else block

chunks = ["S1 S2"]      current_chunk = [S3]
```

# 8. Complete dry run of the for loop

Now that we understand every individual line of code, let's understand how all these lines work together during each iteration.

For easier understanding, we will represent our five sentences as:

| Variable | Sentence |
|---|---|
| S1 | LangChain is a framework for building applications with LLMs. |
| S2 | Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone. |
| S3 | You can create chains, agents, memory, and retrievers. |
| S4 | The Eiffel Tower is located in Paris. |
| S5 | France is a popular tourist destination. |

For this dry run, assume the following cosine similarity scores. These are illustrative values used to explain the Python logic, not actual calculated model outputs.

| Sentence comparison | Similarity |
|---|---:|
| S1 and S2 | 0.82 |
| S2 and S3 | 0.58 |
| S3 and S4 | 0.12 |
| S4 and S5 | 0.55 |

## 8.1. Before starting the loop

```python
threshold = 0.7

chunks = []

current_chunk = [S1]
```

The following interactive diagram allows you to move through every iteration of the loop and observe how the values of the variables change.

*Markdown version: the six interactive steps are presented sequentially below.*

```text
Sentence indexes: S1[0] — S2[1] — S3[2] — S4[3] — S5[4]
```

#### Initialization — Step 1 of 6

Initialize chunks as an empty list and add the first sentence to current_chunk.

```python
current_chunk = [sentences[0]]
```

| **chunks** — Finalized chunks | **current_chunk** — Temporary list |
|---|---|
| `[]` | `[S1]` |

#### Iteration 1 — Step 2 of 6

```text
S1[0] ↔ S2[1] — S3[2] — S4[3] — S5[4]
i: 1    sim: 0.82    Condition: True
```

0.82 >= 0.7 is True. Append S2 to current_chunk.

```python
current_chunk.append(sentences[i])
```

| **chunks** — Finalized chunks | **current_chunk** — Temporary list |
|---|---|
| `[]` | `[S1, S2]` |

#### Iteration 2 — Step 3 of 6

```text
S1[0] — S2[1] ↔ S3[2] — S4[3] — S5[4]
i: 2    sim: 0.58    Condition: False
```

0.58 >= 0.7 is False. Save S1 and S2 as a finalized chunk. Start a new chunk with S3.

```python
chunks.append(" ".join(current_chunk))
current_chunk = [sentences[i]]
```

| **chunks** — Finalized chunks | **current_chunk** — Temporary list |
|---|---|
| Chunk 1: `"S1 S2"` | `[S3]` |

#### Iteration 3 — Step 4 of 6

```text
S1[0] — S2[1] — S3[2] ↔ S4[3] — S5[4]
i: 3    sim: 0.12    Condition: False
```

0.12 >= 0.7 is False. Save S3 and start a new chunk with S4.

```python
chunks.append(" ".join(current_chunk))
current_chunk = [sentences[i]]
```

| **chunks** — Finalized chunks | **current_chunk** — Temporary list |
|---|---|
| Chunk 1: `"S1 S2"`; Chunk 2: `"S3"` | `[S4]` |

#### Iteration 4 — Step 5 of 6

```text
S1[0] — S2[1] — S3[2] — S4[3] ↔ S5[4]
i: 4    sim: 0.55    Condition: False
```

0.55 >= 0.7 is False. Save S4 and start a new chunk with S5.

```python
chunks.append(" ".join(current_chunk))
current_chunk = [sentences[i]]
```

| **chunks** — Finalized chunks | **current_chunk** — Temporary list |
|---|---|
| Chunk 1: `"S1 S2"`; Chunk 2: `"S3"`; Chunk 3: `"S4"` | `[S5]` |

#### After the loop — Step 6 of 6

Append the remaining current_chunk to chunks. All sentences are now included in finalized chunks.

```python
chunks.append(" ".join(current_chunk))
```

| **chunks** — Finalized chunks | **current_chunk** — Temporary list |
|---|---|
| Chunk 1: `"S1 S2"`; Chunk 2: `"S3"`; Chunk 3: `"S4"`; Chunk 4: `"S5"` | `[S5]` |

## 8.2. First iteration — `i = 1`

```python
sim = cosine_similarity(
    [embeddings[0]],
    [embeddings[1]]
)[0][0]
```

Suppose:

```python
sim = 0.82
```

Condition:

```python
if 0.82 >= 0.7:
```

Result:

```python
True
```

Therefore:

```python
current_chunk.append(sentences[1])
```

Current state:

```python
chunks = []

current_chunk = [S1, S2]
```

## 8.3. Second iteration — `i = 2`

```python
sim = cosine_similarity(
    [embeddings[1]],
    [embeddings[2]]
)[0][0]
```

Suppose:

```python
sim = 0.58
```

Condition:

```python
if 0.58 >= 0.7:
```

Result:

```python
False
```

Therefore, the `else` block executes.

```python
chunks.append(" ".join(current_chunk))

current_chunk = [sentences[2]]
```

Current state:

```python
chunks = ["S1 S2"]

current_chunk = [S3]
```

## 8.4. Third iteration — `i = 3`

```python
sim = cosine_similarity(
    [embeddings[2]],
    [embeddings[3]]
)[0][0]
```

Suppose:

```python
sim = 0.12
```

Condition:

```python
if 0.12 >= 0.7:
```

Result:

```python
False
```

Therefore:

```python
chunks.append(" ".join(current_chunk))

current_chunk = [sentences[3]]
```

Current state:

```python
chunks = ["S1 S2", "S3"]

current_chunk = [S4]
```

## 8.5. Fourth iteration — `i = 4`

```python
sim = cosine_similarity(
    [embeddings[3]],
    [embeddings[4]]
)[0][0]
```

Suppose:

```python
sim = 0.55
```

Condition:

```python
if 0.55 >= 0.7:
```

Result:

```python
False
```

Therefore:

```python
chunks.append(" ".join(current_chunk))

current_chunk = [sentences[4]]
```

Current state:

```python
chunks = ["S1 S2", "S3", "S4"]

current_chunk = [S5]
```

### Complete iteration summary

| Iteration | Comparison | Similarity | Condition | `chunks` | `current_chunk` |
|---|---|---:|---|---|---|
| Initial | — | — | — | `[]` | `[S1]` |
| 1 | S1, S2 | 0.82 | True | `[]` | `[S1, S2]` |
| 2 | S2, S3 | 0.58 | False | `["S1 S2"]` | `[S3]` |
| 3 | S3, S4 | 0.12 | False | `["S1 S2", "S3"]` | `[S4]` |
| 4 | S4, S5 | 0.55 | False | `["S1 S2", "S3", "S4"]` | `[S5]` |

# 9. Append the last chunk

```python
# Append the last chunk
chunks.append(" ".join(current_chunk))
```

This is another very important line of code.

After the `for` loop finishes, the last chunk is still stored inside the `current_chunk` variable.

At the end of our fourth iteration:

```python
chunks = [
    "S1 S2",
    "S3",
    "S4"
]

current_chunk = [S5]
```

Notice that Sentence 5 has not yet been added to the final `chunks` list.

Why?

Because there is no next sentence available to compare with Sentence 5 and trigger another `else` block.

Therefore, we must manually append the remaining chunk after the loop finishes.

```python
chunks.append(" ".join(current_chunk))
```

### Mental diagram

```text
Before appending the last chunk

chunks                  current_chunk
["S1 S2", "S3", "S4"]   [S5]
        ↓
chunks.append(" ".join(current_chunk))
        ↓
Final chunks
Chunk 1: "S1 S2"
Chunk 2: "S3"
Chunk 3: "S4"
Chunk 4: "S5"
```

The final value of `chunks` becomes:

```python
chunks = [
    "S1 S2",
    "S3",
    "S4",
    "S5"
]
```

### What happens if we remove this line?

If we remove:

```python
chunks.append(" ".join(current_chunk))
```

The last chunk will be missing from our final output.

This applies even when multiple sentences belong to the last chunk.

**Always remember:** the `else` block saves a chunk when a new semantic boundary is detected, but the final chunk must be saved separately after the loop ends.

# 10. Display the semantic chunks

```python
# Output the chunks
print("\n📌 Semantic Chunks:")

for idx, chunk in enumerate(chunks):
    print(f"\nChunk {idx+1}:\n{chunk}")
```

## 10.1. Print the heading

```python
print("\n📌 Semantic Chunks:")
```

The `print()` function displays information on the screen.

The `\n` character creates a new line before printing the heading.

Output:

```text

📌 Semantic Chunks:
```

## 10.2. Understanding `enumerate()`

```python
for idx, chunk in enumerate(chunks):
```

The `enumerate()` function allows us to access both the index and the value of each element during a `for` loop.

Let's understand it with a simple example.

```python
languages = ["Python", "JavaScript", "Java"]

for idx, language in enumerate(languages):
    print(idx, language)
```

Output:

```text
0 Python
1 JavaScript
2 Java
```

Here:

- `idx` stores the index of each element.
- `language` stores the actual value of each element.

Without `enumerate()`, a normal `for` loop directly gives us only the value.

```python
for language in languages:
    print(language)
```

Output:

```text
Python
JavaScript
Java
```

In our original code:

```python
for idx, chunk in enumerate(chunks):
```

Python will iterate through every finalized semantic chunk.

| Iteration | `idx` | `chunk` |
|---|---:|---|
| 1 | 0 | `"S1 S2"` |
| 2 | 1 | `"S3"` |
| 3 | 2 | `"S4"` |
| 4 | 3 | `"S5"` |

## 10.3. Understanding the f-string

```python
print(f"\nChunk {idx+1}:\n{chunk}")
```

An f-string allows us to insert Python variables and expressions directly into a string using curly brackets.

Example:

```python
name = "Python"

print(f"I am learning {name}")
```

Output:

```text
I am learning Python
```

Now let's break down our original f-string.

| Component | Purpose |
|---|---|
| `f` | Indicates a formatted string |
| `\n` | Creates a new line |
| `Chunk` | Displays the word Chunk |
| `idx+1` | Displays the chunk number starting from 1 |
| `:` | Displays a colon |
| `\n` | Moves the chunk content to the next line |
| `chunk` | Displays the actual content of the chunk |

### Why are we using `idx + 1`?

Because Python indexing starts from zero.

However, for human-readable output, we want to display chunk numbers starting from one.

| `idx` | `idx + 1` | Display |
|---:|---:|---|
| 0 | 1 | Chunk 1 |
| 1 | 2 | Chunk 2 |
| 2 | 3 | Chunk 3 |
| 3 | 4 | Chunk 4 |

Alternatively, we could use:

```python
for idx, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {idx}:\n{chunk}")
```

Both approaches produce the same formatted output.

# 11. Final output

Based on the illustrative similarity scores used throughout our dry run, the final output will be:

```text
📌 Semantic Chunks:

Chunk 1:
LangChain is a framework for building applications with LLMs. Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.

Chunk 2:
You can create chains, agents, memory, and retrievers.

Chunk 3:
The Eiffel Tower is located in Paris.

Chunk 4:
France is a popular tourist destination.
```

### Visual representation of the final chunks

**Chunk 1**

*2 sentences*

LangChain is a framework for building applications with LLMs.

Langchain provides modular abstractions to combine LLMs with tools like OpenAI and Pinecone.

---

**Chunk 2**

*1 sentence*

You can create chains, agents, memory, and retrievers.

---

**Chunk 3**

*1 sentence*

The Eiffel Tower is located in Paris.

---

**Chunk 4**

*1 sentence*

France is a popular tourist destination.

---

| Original sentences | Comparisons | Semantic chunks |
|---:|---:|---:|
| 5 | 4 | 4 |

# 12. Debugging code for better practical understanding

Since you are learning this implementation in a Jupyter Notebook, you can execute the following code in a separate cell to observe the actual similarity scores between consecutive sentences.

```python
for i in range(1, len(sentences)):

    sim = cosine_similarity(
        [embeddings[i - 1]],
        [embeddings[i]]
    )[0][0]

    print(f"\nComparison {i}")

    print(f"Previous Sentence: {sentences[i - 1]}")

    print(f"Current Sentence: {sentences[i]}")

    print(f"Cosine Similarity: {sim:.4f}")

    print(f"Threshold: {threshold}")

    print(f"Same Chunk: {sim >= threshold}")

    print("-" * 70)
```

This additional code will help you understand why two particular sentences are grouped together or separated.

Notice this line:

```python
print(f"Cosine Similarity: {sim:.4f}")
```

`.4f` displays the numerical value up to four decimal places.

For example:

```python
sim = 0.823456789

print(f"{sim:.4f}")
```

Output:

```text
0.8235
```

The actual similarity scores can be obtained by executing your model. I have not executed the embedding model for this explanation.

# 13. Python concepts covered in this implementation

Apart from understanding Semantic Chunking, this code also provides practical experience with several important Python fundamentals.

| Python concept | Used in the code |
|---|---|
| Object initialization | `SentenceTransformer()` |
| Variables | `model`, `text`, `threshold`, `sim` |
| Multiline strings | Triple quotation marks |
| Lists | `chunks = []` |
| List indexing | `sentences[0]` |
| Negative offset calculation | `i - 1` |
| List comprehension | `[s.strip() for s in ...]` |
| String splitting | `text.split("\n")` |
| Whitespace removal | `s.strip()` |
| Truthy and falsy values | `if s.strip()` |
| Class methods | `model.encode()` |
| NumPy arrays | `embeddings` |
| Multidimensional indexing | `[0][0]` |
| Length function | `len(sentences)` |
| Range function | `range(1, len(sentences))` |
| For loops | `for i in range(...)` |
| Conditional statements | `if` and `else` |
| Comparison operators | `>=` |
| List append method | `current_chunk.append()` |
| String join method | `" ".join(current_chunk)` |
| Variable reassignment | `current_chunk = [sentences[i]]` |
| Enumerate function | `enumerate(chunks)` |
| Formatted strings | `f"Chunk {idx+1}"` |

# 14. Important conceptual understanding of this implementation

Although this code implements semantic chunking, it is specifically implementing **adjacent sentence, threshold-based semantic chunking**.

It is important to understand that it does not compare the current sentence with the meaning of the entire existing chunk.

For example, suppose:

```text
       0.85         0.80
[S1] ─────── [S2] ─────── [S3]
  └────────── 0.45 ────────┘
  Not checked by our algorithm
```

*Illustrative scores with a threshold of 0.7.*

**Result: One chunk containing S1, S2 and S3**

Even though Sentence 1 and Sentence 3 have a low similarity score, they can still belong to the same chunk because:

- Sentence 1 is sufficiently similar to Sentence 2.
- Sentence 2 is sufficiently similar to Sentence 3.
- Our code never directly compares Sentence 1 with Sentence 3.

This is a limitation of this particular semantic chunking algorithm.

Another limitation is that if the original text is empty, `sentences[0]` will raise an `IndexError` because there will be no first sentence. These limitations can be addressed when developing a more advanced implementation.

# 15. Complete mental model of Semantic Chunking

```text
Original Text
Multiline string
        ↓
Sentence Splitting
text.split("\n") + list comprehension
        ↓
Individual Sentences
Python list containing 5 sentences
        ↓
Embedding Generation
model.encode(sentences)
        ↓
Numerical Embeddings
NumPy array with shape (5, 384)
        ↓
For Loop
Iterate through consecutive sentences
        ↓
Cosine Similarity
Compare embeddings[i - 1] and embeddings[i]
        ↓
if sim ≥ threshold
        ↓
True                                False
  ↓                                   ↓
Add sentence to current_chunk      Save current chunk and start a new chunk
  ↓                                   ↓
          Repeat Until the Loop Finishes
                        ↓
                Append the Last Chunk
                        ↓
                 Final Semantic Chunks
        Ready for further processing in a RAG pipeline
```

## 16. Simply remember

| Component | Responsibility |
|---|---|
| `SentenceTransformer` | Load the embedding model |
| `text.split("\n")` | Split text into individual lines |
| List comprehension | Clean and filter sentences |
| `model.encode()` | Convert sentences into embeddings |
| `threshold` | Control semantic chunk tightness |
| `chunks` | Store finalized chunks |
| `current_chunk` | Store the chunk currently under construction |
| `for` loop | Compare consecutive sentences |
| `cosine_similarity()` | Calculate semantic similarity scores |
| `[0][0]` | Extract the numerical similarity score |
| `if` block | Continue building the same chunk |
| `else` block | Finalize the previous chunk and start a new chunk |
| `" ".join()` | Combine sentences into a single string |
| Final `append()` | Save the last remaining chunk |
| `enumerate()` | Display numbered chunks |

**The most important thing to understand is that SentenceTransformer and cosine_similarity help us measure semantic similarity, but the actual chunking decisions are entirely controlled by our Python logic using variables, lists, loops, conditional statements, and string methods.**

This is the foundation of manual semantic chunking, which will help you understand how more advanced semantic chunking implementations work in a RAG pipeline.
