# Understanding the complete RAG workflow using LCEL (LangChain Expression Language)

Yes, your understanding of the RAG workflow is correct. Your LCEL code follows the same fundamental RAG architecture that we previously studied using `create_retrieval_chain()` and `create_stuff_documents_chain()`.

The difference is that LCEL allows us to connect and control the individual components ourselves.

There are just two additional steps in your workflow:

- Before passing the relevant chunks to the custom prompt, we need to convert the `Document` objects into a single string using `format_docs()`.
- After the LLM generates a response, `StrOutputParser()` extracts the generated text as a string.

## 1. Complete RAG architecture

```text
                         User Question
                      What is Deep Learning
                                |
                                v
                         RunnableParallel
              Automatically created from the dictionary
                                |
               +----------------+----------------+
               |                                 |
               v                                 v
         Context branch                    Question branch
               |                                 |
               v                                 v
           Retriever                   RunnablePassthrough()
               |                                 |
               v                                 v
          Vector Store                    Original Question
            ChromaDB                    What is Deep Learning
               |                                 |
               v                                 |
        Similarity Search                        |
       Finds similar vectors                     |
               |                                 |
               v                                 |
         Relevant Chunks                         |
          list[Document]                         |
               |                                 |
               v                                 |
          format_docs()                          |
    Combines document contents                  |
               |                                 |
               v                                 v
            context                           question
     Combined document text              Unchanged question
               |                                 |
               +----------------+----------------+
                                |
                                v
                         Output Dictionary
                    {
                        "context": Combined_Text,
                        "question": User_Question
                    }
                                |
                                v
                          Custom Prompt
             Fills the context and question placeholders
                                |
                                v
                         Formatted Prompt
                 Instructions + Context + Question
                                |
                                v
                               LLM
                    Generates an AIMessage response
                                |
                                v
                        StrOutputParser()
                     Extracts the generated text
                                |
                                v
                          Final Response
                         Python string (str)
```

---

## 2. Understanding the LCEL chain

Consider your original LCEL chain:

```python
rag_chain_lcel = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | custom_prompt
    | llm
    | StrOutputParser()
)
```

We can divide this chain into four main components.

| Component | Responsibility |
|---|---|
| Dictionary — `context` and `question` | Retrieves documents, formats them and preserves the original question. |
| `custom_prompt` | Combines instructions, retrieved context and user question into a formatted prompt. |
| `llm` | Generates an answer based on the formatted prompt. |
| `StrOutputParser()` | Converts the model response into a Python string. |

At this stage, we have only constructed the RAG chain. No similarity search or answer generation has happened yet.

The actual execution begins when we call:

```python
response = rag_chain_lcel.invoke("What is Deep Learning")
```

---

## 3. Step 1 — Receiving the user question

```python
response = rag_chain_lcel.invoke("What is Deep Learning")
```

The LCEL chain receives the following string as input:

```python
"What is Deep Learning"
```

The first component of our chain is:

```python
{
    "context": retriever | format_docs,
    "question": RunnablePassthrough()
}
```

As we previously learned, LCEL automatically converts this dictionary into a `RunnableParallel` object.

Conceptually:

```python
RunnableParallel(
    context=retriever | RunnableLambda(format_docs),
    question=RunnablePassthrough()
)
```

Both branches receive the same input:

```python
"What is Deep Learning"
```

However, both branches perform different operations.

```text
              User Question
         "What is Deep Learning"
                     |
                     v
             RunnableParallel
                     |
          +----------+----------+
          |                     |
          v                     v
    context branch       question branch
          |                     |
          v                     v
retriever | format_docs  RunnablePassthrough()
```

---

## 4. Step 2 — Vector Store and Similarity Search

Let's first understand the `context` branch.

```python
"context": retriever | format_docs
```

Remember that we previously created the vector store using:

```python
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(),
    persist_directory=persist_directory,
    collection_name="rag_collection"
)
```

And then created the retriever:

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)
```

The vector store already contains the document chunks, embeddings and metadata.

When the LCEL chain executes the `retriever`, conceptually the following operation happens:

```python
retrieved_docs = retriever.invoke("What is Deep Learning")
```

The retriever performs the following operations using the vector store:

1. Receives the user's question.
2. Converts the question into a numerical vector using the embedding model.
3. Performs a similarity search in ChromaDB.
4. Finds up to three most similar document chunks.
5. Returns a list of `Document` objects.

Because our retriever uses the default similarity search strategy, this is conceptually equivalent to:

```python
retrieved_docs = vectorstore.similarity_search(
    query="What is Deep Learning",
    k=3
)
```

### Mental diagram

```text
              User Question
         "What is Deep Learning"
                     |
                     v
                 Retriever
                     |
                     v
             OpenAIEmbeddings
        Converts question into vector
                     |
                     v
             ChromaDB Vector Store
                     |
                     v
              Similarity Search
      Compares query and stored vectors
                     |
                     v
              Relevant Chunks
                     |
                     v
             List of Document Objects
```

**Important:** We do not need to explicitly call `similarity_search()` inside our LCEL chain because the retriever performs that operation for us.

---

## 5. Step 3 — Receiving and formatting the relevant chunks

After similarity search, suppose the retriever returns the following three relevant document chunks.

For simplicity, I am using illustrative document contents.

```python
from langchain_core.documents import Document

retrieved_docs = [
    Document(
        page_content="Deep learning is a subset of machine learning."
    ),
    Document(
        page_content="Deep learning uses artificial neural networks."
    ),
    Document(
        page_content="Deep learning is used in computer vision and NLP."
    )
]
```

The returned data type is:

```python
list[Document]
```

However, our custom prompt requires text that can be inserted into the `{context}` placeholder.

Therefore, we use the following function:

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

Now consider this part of the LCEL chain:

```python
retriever | format_docs
```

The pipe operator passes the output of the retriever as input to the `format_docs` function.

Conceptually:

```python
retrieved_docs = retriever.invoke("What is Deep Learning")

formatted_context = format_docs(retrieved_docs)

print(formatted_context)
```

**Output:**

```text
Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.
```

### Understanding the Python logic

The following expression:

```python
return "\n\n".join(doc.page_content for doc in docs)
```

Is equivalent to:

```python
def format_docs(docs):

    contents = []

    for doc in docs:
        contents.append(doc.page_content)

    result = "\n\n".join(contents)

    return result
```

Both implementations extract the `page_content` from each `Document` object and combine the contents into a single string.

### Mental diagram

```text
          Relevant Document Chunks
                     |
                     v
             List of Documents
                     |
                     v
          RunnableLambda(format_docs)
                     |
                     v
             format_docs(docs)
                     |
                     v
          Extract doc.page_content
                     |
                     v
       Combine contents using "\n\n"
                     |
                     v
             Single Text String
                     |
                     v
          Assigned to "context" key
```

| Before `format_docs()` | After `format_docs()` |
|---|---|
| Multiple `Document` objects | Combined document contents |
| `list[Document]` | `str` |
| Contains page content and metadata | Contains only the extracted page contents |

---

## 6. Step 4 — Preserving the original user question

Now let's understand the second branch of our dictionary.

```python
"question": RunnablePassthrough()
```

While the `context` branch retrieves and formats the relevant documents, the `question` branch preserves the original user question.

Conceptually:

```python
question = RunnablePassthrough().invoke(
    "What is Deep Learning"
)

print(question)
```

**Output:**

```text
What is Deep Learning
```

The question is passed without any modification.

### How both branches work together

```text
                            Input
                    "What is Deep Learning"
                              |
           +------------------+------------------+
           |                                     |
           v                                     v
     context branch                       question branch
           |                                     |
           v                                     v
 retriever | format_docs                RunnablePassthrough()
           |                                     |
           v                                     v
         Output                                Output
 Deep learning is a subset              What is Deep Learning
 of machine learning.

 Deep learning uses artificial
 neural networks.

 Deep learning is used in
 computer vision and NLP.
           |                                     |
           +------------------+------------------+
                              |
                              v
     RunnableParallel combines both outputs into a dictionary.
```

After both branches complete their execution, `RunnableParallel` returns the following dictionary:

```python
{
    "context": """Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.""",

    "question": "What is Deep Learning"
}
```

Notice that both dictionary values are strings.

This dictionary becomes the input to the next component, which is `custom_prompt`.

---

## 7. Step 5 — Passing the retrieved context and question to the Custom Prompt

You correctly identified that before passing the retrieved information to the LLM, we also need a custom prompt.

Your custom prompt is:

```python
custom_prompt = ChatPromptTemplate.from_template(
    """Use the following context to answer the question.
If you don't know the answer based on the context, say you don't know.
Provide specific details from the context to support your answer.

Context:
{context}

Question: {question}

Answer:"""
)
```

This prompt contains two dynamic placeholders:

| Placeholder | Receives |
|---|---|
| `{context}` | Combined contents of the retrieved document chunks. |
| `{question}` | Original user question. |

Now consider the following part of the LCEL chain:

```python
{
    "context": retriever | format_docs,
    "question": RunnablePassthrough()
}
| custom_prompt
```

The pipe operator passes the dictionary generated by `RunnableParallel` to the `custom_prompt`.

Conceptually, the following operation happens:

```python
formatted_prompt = custom_prompt.invoke({
    "context": formatted_context,
    "question": "What is Deep Learning"
})
```

LangChain matches the dictionary keys with the corresponding placeholders.

### Before and after prompt formatting

**Before formatting — Custom prompt template**

```text
Use the following context to answer the question.

If you don't know the answer based on the context, say you don't know.

Provide specific details from the context to support your answer.

Context:

{context}

Question: {question}

Answer:
```

```text
                |
                v
```

**After formatting — Actual prompt sent to the LLM**

```text
Use the following context to answer the question.

If you don't know the answer based on the context, say you don't know.

Provide specific details from the context to support your answer.

Context:

Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.

Question: What is Deep Learning

Answer:
```

Now our prompt contains all three necessary elements:

- Instructions for the LLM.
- Retrieved knowledge from ChromaDB.
- Original user question.

### Verify this in your Jupyter Notebook

You can execute the following code independently to see the formatted prompt without calling the LLM.

```python
formatted_prompt = custom_prompt.invoke({
    "context": formatted_context,
    "question": "What is Deep Learning"
})

print(formatted_prompt.to_string())
```

**Important:** The `custom_prompt` does not retrieve documents or generate an answer. Its responsibility is to prepare the formatted prompt for the LLM.

---

## 8. Step 6 — Passing the formatted prompt to the LLM

Consider the next part of our LCEL chain:

```python
| custom_prompt
| llm
```

The output of `custom_prompt` becomes the input of `llm`.

Conceptually:

```python
llm_response = llm.invoke(formatted_prompt)
```

The LLM receives the complete formatted prompt, including the instructions, relevant context and question.

It uses this information to generate an answer.

The response returned by your chat model is an `AIMessage` object.

A simplified representation of the response could be:

```python
AIMessage(
    content="Deep learning is a subset of machine learning that uses artificial neural networks to learn patterns from data. It is widely used in computer vision and natural language processing."
)
```

The LLM does not directly search the vector store. The retrieval process has already been completed before the formatted prompt reaches the LLM.

### Mental diagram

```text
           Retrieved Context
                   +
            User Question
                   +
            LLM Instructions
                   |
                   v
           Formatted Prompt
                   |
                   v
                  LLM
                   |
                   v
          Generates an Answer
                   |
                   v
           AIMessage Object
```

---

## 9. Step 7 — Extracting the final response using StrOutputParser()

The last component of your LCEL chain is:

```python
| StrOutputParser()
```

The `StrOutputParser()` receives the `AIMessage` object and extracts its generated text.

Conceptually:

```python
parser = StrOutputParser()

response = parser.invoke(llm_response)
```

**Expected output:**

```text
Deep learning is a subset of machine learning that uses artificial neural networks to learn patterns from data. It is widely used in computer vision and natural language processing.
```

| Before `StrOutputParser()` | After `StrOutputParser()` |
|---|---|
| `AIMessage` object | Python string |
| Contains content and response-related metadata | Contains generated text |

Therefore, when you execute:

```python
response = rag_chain_lcel.invoke("What is Deep Learning")

response
```

You directly receive the generated answer as a string.

Unlike our previous RAG chain, we do not need to write:

```python
response["answer"]
```

Because our LCEL chain returns a string rather than a response dictionary.

---

## 10. Understanding the data transformation throughout the LCEL chain

The following table is particularly important for understanding how data moves between LCEL components.

| Component | Input data type | Output data type |
|---|---|---|
| `rag_chain_lcel.invoke()` | `str` | Starts chain execution |
| `retriever` | `str` | `list[Document]` |
| `format_docs` | `list[Document]` | `str` |
| `RunnablePassthrough()` | `str` | `str` |
| `RunnableParallel` | `str` | `dict` |
| `custom_prompt` | `dict` | `ChatPromptValue` |
| `llm` | `ChatPromptValue` | `AIMessage` |
| `StrOutputParser()` | `AIMessage` | `str` |

### Interactive execution walkthrough

*Illustrative execution*

#### Step 1 of 7 — User Question

The original input supplied to invoke().

**Output data type:** `str`

```text
"What is Deep Learning"
```

#### Step 2 of 7 — Retriever

The retriever performs similarity search against ChromaDB.

**Output data type:** `list[Document]`

```python
[
    Document(page_content="Deep learning is a subset of machine learning."),
    Document(page_content="Deep learning uses artificial neural networks."),
    Document(page_content="Deep learning is used in computer vision and NLP.")
]
```

#### Step 3 of 7 — format_docs

The document contents are extracted and joined into a single string.

**Output data type:** `str`

```text
Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.
```

#### Step 4 of 7 — RunnableParallel

The formatted context and unchanged question are combined.

**Output data type:** `dict`

```python
{
    "context": "Deep learning is a subset of machine learning.\n\nDeep learning uses artificial neural networks.\n\nDeep learning is used in computer vision and NLP.",
    "question": "What is Deep Learning"
}
```

#### Step 5 of 7 — custom_prompt

Both placeholders are replaced with their actual values.

**Output data type:** `ChatPromptValue`

```text
Use the following context to answer the question.
If you don't know the answer based on the context, say you don't know.
Provide specific details from the context to support your answer.

Context:
Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.

Question: What is Deep Learning

Answer:
```

#### Step 6 of 7 — LLM

The LLM generates an answer using the formatted prompt.

**Output data type:** `AIMessage`

```python
AIMessage(
    content="Deep learning is a subset of machine learning that uses artificial neural networks."
)
```

#### Step 7 of 7 — StrOutputParser

The generated text is extracted from the AIMessage object.

**Output data type:** `str`

```text
Deep learning is a subset of machine learning that uses artificial neural networks.
```

---

## 11. Understanding the complete LCEL workflow using simple Python code

To understand the internal execution more easily, imagine that we did not use LCEL.

We could manually implement the same basic workflow using simple Python code.

```python
# Step 1: Receive the user's question

query = "What is Deep Learning"


# Step 2: Perform similarity search using the retriever

retrieved_docs = retriever.invoke(query)


# Step 3: Format the retrieved document chunks

formatted_context = format_docs(retrieved_docs)


# Step 4: Preserve the original question

question = query


# Step 5: Create a dictionary containing context and question

chain_data = {
    "context": formatted_context,
    "question": question
}


# Step 6: Pass the dictionary to the custom prompt

formatted_prompt = custom_prompt.invoke(chain_data)


# Step 7: Pass the formatted prompt to the LLM

llm_response = llm.invoke(formatted_prompt)


# Step 8: Extract the generated text

parser = StrOutputParser()

response = parser.invoke(llm_response)


# Step 9: Display the final answer

print(response)
```

This is a simplified manual implementation for understanding the execution logic, not an exact copy of LangChain's internal source code.

LCEL automates this entire workflow using:

```python
rag_chain_lcel = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | custom_prompt
    | llm
    | StrOutputParser()
)

response = rag_chain_lcel.invoke("What is Deep Learning")
```

---

## 12. Practical examples — Execute each component independently

You can execute the following examples in your Jupyter Notebook to strengthen your understanding.

### Example 1 — Execute only the retrieval and formatting chain

```python
context_chain = retriever | format_docs

context = context_chain.invoke("What is Deep Learning")

print(context)
print(type(context))
```

**Purpose:** Understand how the retriever performs similarity search and how `format_docs()` converts the retrieved document objects into a string.

### Example 2 — Execute only RunnableParallel

```python
parallel_chain = RunnableParallel(
    context=retriever | format_docs,
    question=RunnablePassthrough()
)

result = parallel_chain.invoke("What is Deep Learning")

print(result)
```

Now access both values independently:

```python
print(result["context"])

print(result["question"])
```

**Purpose:** Understand how the context and question keys are created before passing them to the custom prompt.

### Example 3 — Execute the chain up to the custom prompt

```python
prompt_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | custom_prompt
)

result = prompt_chain.invoke("What is Deep Learning")

print(result.to_string())
```

**Purpose:** Understand the complete formatted prompt before it is passed to the LLM.

### Example 4 — Execute the chain without StrOutputParser

```python
rag_without_parser = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | custom_prompt
    | llm
)

result = rag_without_parser.invoke("What is Deep Learning")

print(result)
print(type(result))
```

**Expected return type:**

```python
<class 'langchain_core.messages.ai.AIMessage'>
```

**Purpose:** Understand what the LLM returns before the output parser extracts the generated text.

### Example 5 — Execute the complete LCEL chain

```python
rag_chain_lcel = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | custom_prompt
    | llm
    | StrOutputParser()
)

result = rag_chain_lcel.invoke("What is Deep Learning")

print(result)
print(type(result))
```

**Expected return type:**

```python
<class 'str'>
```

**Purpose:** Understand the complete RAG pipeline, from document retrieval to final answer generation.

The example document contents and generated answers throughout this explanation are illustrative. I have not executed your notebook or made any embedding or LLM API calls.

---

## 13. Difference between our previous RAG chain and the LCEL RAG chain

Previously, we implemented the RAG chain using:

```python
document_chain = create_stuff_documents_chain(llm, prompt)

rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)
```

Now we are implementing the RAG chain using LCEL:

```python
rag_chain_lcel = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | custom_prompt
    | llm
    | StrOutputParser()
)
```

| Previous RAG chain | LCEL RAG chain |
|---|---|
| Uses predefined chain-creation functions. | Connects individual runnable components. |
| Document formatting is handled internally. | We define our own `format_docs()` function. |
| Context key is automatically created by the retrieval chain. | We explicitly define the context key. |
| User input is preserved internally. | We use `RunnablePassthrough()` to preserve the question. |
| Output parsing is handled internally by the document chain. | We explicitly use `StrOutputParser()`. |
| Accepts an input dictionary in our implementation. | Accepts a string directly in our implementation. |
| Returns a response dictionary. | Returns a string in our implementation. |
| `response["answer"]` | `response` |

Both implementations follow the same fundamental RAG architecture. LCEL gives us more explicit control over how the individual components are connected.

---

## 14. Complete execution mental diagram

```text
rag_chain_lcel.invoke("What is Deep Learning")
                         |
                         v
                 RunnableParallel
                         |
            +------------+------------+
            |                         |
            v                         v
         Retriever            RunnablePassthrough
            |                         |
            v                         |
     OpenAI Embeddings                |
            |                         |
            v                         |
    ChromaDB Vector Store             |
            |                         |
            v                         |
      Similarity Search               |
            |                         |
            v                         |
       Relevant Chunks                |
       list[Document]                 |
            |                         |
            v                         |
  RunnableLambda(format_docs)         |
            |                         |
            v                         v
     Combined Text String      Original Question
            |                         |
            +------------+------------+
                         |
                         v
             {
                 "context": Combined Text,
                 "question": Original Question
             }
                         |
                         v
                  Custom Prompt
                         |
                         v
             Replace both placeholders
                {context}
                {question}
                         |
                         v
                 Formatted Prompt
                         |
                         v
                        LLM
                         |
                         v
                  AIMessage Object
                         |
                         v
                  StrOutputParser()
                         |
                         v
                   Final Response
                        (str)
```

**The most important concept to remember:**

The vector store stores the knowledge, the retriever performs similarity search, `format_docs()` prepares the retrieved knowledge, `RunnablePassthrough()` preserves the question, the custom prompt combines the instructions, context and question, and finally the LLM generates the answer.

LCEL is the mechanism that connects all these components together and automatically passes the output of one component as the input of the next component.
