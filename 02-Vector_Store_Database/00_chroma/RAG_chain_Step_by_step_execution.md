# Understanding the complete RAG chain — Step-by-step execution

The main purpose of your code is to connect the **Retriever, Prompt Template, Document Chain and LLM** to create a complete RAG (Retrieval-Augmented Generation) pipeline.

The most important thing to understand is how the following two variables receive their values automatically:

```python
{context}
{input}
```

- `{context}` receives the contents of the relevant document chunks retrieved from ChromaDB.
- `{input}` receives the question asked by the user.

You do not need to manually pass the retrieved documents into the `system_prompt`. The combination of `create_retrieval_chain()` and `create_stuff_documents_chain()` handles this process automatically.

## 1. Understanding the complete architecture

```text
                         User Query
                    What is Deep LEarning
                              |
                              v
+--------------------------------------------------------------+
|                  RAG Chain — rag_chain                       |
|          Created using create_retrieval_chain()               |
|                                                              |
|                         Retriever                            |
|           Searches ChromaDB for relevant chunks              |
|                              |                               |
|                              v                               |
|                    Retrieved Documents                       |
|                 List of Document objects                     |
|                              |                               |
|                              v                               |
|                       Document Chain                         |
|   Combines document contents into a single text string       |
|                              |                               |
|                              v                               |
|                    ChatPromptTemplate                        |
|   +------------------------------------------------------+   |
|   | System Message                                       |   |
|   | Instructions + retrieved context                     |   |
|   +------------------------------------------------------+   |
|   | Human Message                                        |   |
|   | What is Deep LEarning                                |   |
|   +------------------------------------------------------+   |
|                              |                               |
|                              v                               |
|                             LLM                              |
|      Generates an answer using the formatted messages        |
+--------------------------------------------------------------+
                              |
                              v
                     Response Dictionary
                    input + context + answer
                              |
                              v
                     response['answer']
                  Extracts the generated answer
```

## 2. Step 1 — Creating the prompt template

```python
from langchain_core.prompts import ChatPromptTemplate

system_prompt = """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Context: {context}"""
```

Here, `system_prompt` is simply a Python multiline string containing instructions for the LLM.

The `{context}` is a placeholder that will be replaced with the retrieved document contents during execution.

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])
```

The `from_messages()` method creates a structured chat prompt using a list of tuples.

| Component | Purpose |
|---|---|
| `"system"` | Specifies the instructions and behavior of the LLM. |
| `system_prompt` | Contains the instructions and context placeholder. |
| `"human"` | Represents the user's message. |
| `"{input}"` | Placeholder for the user's question. |
| `prompt` | Stores the reusable `ChatPromptTemplate` object. |

At this stage, neither `{context}` nor `{input}` contains any actual value.

You can verify the required input variables in your Jupyter Notebook:

```python
print(prompt.input_variables)
```

**Output:**

```text
['context', 'input']
```

This means that our prompt template requires two variables before it can be fully formatted.

### Example — Understanding placeholders independently

Consider this simple example:

```python
example_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {subject}."),
    ("human", "{question}")
])

result = example_prompt.invoke({
    "subject": "Python",
    "question": "What is a dictionary?"
})

print(result.to_messages())
```

**Output:**

```python
[
    SystemMessage(content="You are an expert in Python."),
    HumanMessage(content="What is a dictionary?")
]
```

Similarly, in your original code, LangChain will replace `{context}` and `{input}` with their corresponding values.

---

## 3. Step 2 — Creating the document chain

```python
document_chain = create_stuff_documents_chain(llm, prompt)

document_chain
```

The `create_stuff_documents_chain()` function connects the LLM with the prompt template and provides the functionality to combine retrieved documents.

| Argument | Explanation |
|---|---|
| `llm` | The previously initialized language model responsible for generating the answer. |
| `prompt` | The prompt template containing `{context}` and `{input}`. |
| `document_chain` | The returned chain responsible for formatting documents, preparing the prompt and generating an answer. |

### What does the word "stuff" mean?

Suppose our retriever returns three `Document` objects.

For simplicity, imagine the retrieved documents contain the following information:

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

The document chain extracts the `page_content` attribute from each document and combines their contents into one string, using two newline characters as the default separator.

Conceptually, it performs an operation similar to:

```python
context = "\n\n".join([
    doc.page_content for doc in retrieved_docs
])

print(context)
```

**Output:**

```text
Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.
```

This combined string will be inserted into the `{context}` placeholder of your `system_prompt`.

By default, the document chain uses the variable name `context` and formats documents using their `page_content` attribute.

### Mental diagram

```text
        List of Document Objects
                  |
                  v
       Extract page_content
          from each document
                  |
                  v
       Combine all document texts
          into a single string
                  |
                  v
        Pass combined string
         into {context}
                  |
                  v
          Format the prompt
                  |
                  v
                 LLM
                  |
                  v
           Generated Answer
```

**Important:** The document chain does not search ChromaDB itself. It processes the documents that are supplied to it.

---

## 4. Step 3 — Creating the final RAG chain

```python
rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)

rag_chain
```

The `create_retrieval_chain()` function connects two previously created components.

| Argument | Responsibility |
|---|---|
| `retriever` | Searches ChromaDB and retrieves relevant document chunks. |
| `document_chain` | Combines the retrieved documents, formats the prompt and generates an answer using the LLM. |

```text
          Retriever                  Document Chain
      Retrieval of documents         Answer generation
                  |                       |
                  +-----------+-----------+
                              |
                              v
                   create_retrieval_chain()
                   Connects both components
                              |
                              v
                          rag_chain
                     Complete RAG pipeline
```

At this stage, we have constructed the complete RAG pipeline, but we have not executed a search or generated an answer yet.

The actual execution starts when we call the `invoke()` method.

---

## 5. Step 4 — Executing the RAG chain

```python
response = rag_chain.invoke({
    "input": "What is Deep LEarning"
})
```

This is the most important part of the code because it triggers the execution of the entire RAG pipeline.

Let's understand what happens internally.

### Execution 1 — Receiving the input dictionary

The `rag_chain` receives the following Python dictionary:

```python
{
    "input": "What is Deep LEarning"
}
```

At this moment:

| Variable | Value |
|---|---|
| `input` | `"What is Deep LEarning"` |
| `context` | Not generated yet |
| `answer` | Not generated yet |

### Execution 2 — Calling the retriever

The retrieval chain extracts the value of the `input` key and passes it to the retriever.

Conceptually, it performs the following operation:

```python
retrieved_docs = retriever.invoke(
    "What is Deep LEarning"
)
```

Remember your previously created retriever:

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)
```

The retriever performs a similarity search in ChromaDB and returns up to three relevant document chunks.

### Execution 3 — Creating the context key

**This is the answer to your main confusion.**

The `create_retrieval_chain()` function automatically creates a new dictionary key named `context` and assigns the retrieved documents to it.

Conceptually:

```python
chain_data = {
    "input": "What is Deep LEarning",
    "context": retrieved_docs
}
```

Notice that you only provided the `input` key, but the retrieval chain automatically created the `context` key.

The dictionary now looks approximately like this:

```python
{
    "input": "What is Deep LEarning",

    "context": [
        Document(page_content="Deep learning is a subset..."),
        Document(page_content="Deep learning uses neural networks..."),
        Document(page_content="Deep learning is used in NLP...")
    ]
}
```

At this stage, `context` is still a **list of Document objects**, not a string.

### Execution 4 — Passing the dictionary to the document chain

The retrieval chain passes the dictionary containing both `input` and `context` to the document chain.

Conceptually:

```python
answer = document_chain.invoke({
    "input": "What is Deep LEarning",
    "context": retrieved_docs
})
```

Now, the document chain has everything it needs to process the documents and prepare the prompt.

### Execution 5 — Converting context into a string

The document chain extracts and combines the document contents.

Conceptually:

```python
formatted_context = "\n\n".join([
    doc.page_content for doc in retrieved_docs
])
```

It then prepares the values for the prompt template:

```python
{
    "input": "What is Deep LEarning",

    "context": """Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP."""
}
```

Notice the difference:

| Before document formatting | After document formatting |
|---|---|
| `context` is a list of Document objects. | `context` is a combined string. |
| `list[Document]` | `str` |

### Execution 6 — Filling the prompt placeholders

The document chain now passes the formatted values to the prompt template.

Conceptually:

```python
formatted_prompt = prompt.invoke({
    "context": formatted_context,
    "input": "What is Deep LEarning"
})
```

LangChain automatically replaces the placeholders by matching their names with the dictionary keys.

### Before and after prompt formatting

**Before formatting — Prompt template**

```text
System Message

Context: {context}

Human Message

{input}
```

```text
                |
                v
```

**After formatting — Actual messages**

```text
System Message

You are an assistant for question-answering tasks.

Use the following pieces of retrieved context to answer the question.

If you don't know the answer, just say that you don't know.

Use three sentences maximum and keep the answer concise.

Context:

Deep learning is a subset of machine learning.

Deep learning uses artificial neural networks.

Deep learning is used in computer vision and NLP.
```

```text
Human Message

What is Deep LEarning
```

These formatted messages are what the document chain sends to the LLM.

The original `system_prompt` string is not permanently modified. The placeholders are filled in a new formatted prompt each time you invoke the chain.

### Execution 7 — Generating the answer

The formatted prompt is passed to the LLM.

Conceptually:

```python
llm_response = llm.invoke(formatted_prompt)
```

The LLM reads the system instructions, retrieved context and user question and generates an answer.

The document chain's default output parser converts the LLM response into a string.

An example answer could be:

```text
Deep learning is a subset of machine learning that uses
artificial neural networks to learn patterns from data.
It is widely used in computer vision and natural
language processing.
```

---

## 6. Step 5 — Understanding the response dictionary

```python
response = rag_chain.invoke({
    "input": "What is Deep LEarning"
})
```

The retrieval chain returns a dictionary containing the original question, retrieved documents and generated answer.

A simplified representation of the response is:

```python
response = {
    "input": "What is Deep LEarning",

    "context": [
        Document(page_content="Deep learning is a subset..."),
        Document(page_content="Deep learning uses neural networks..."),
        Document(page_content="Deep learning is used in NLP...")
    ],

    "answer": "Deep learning is a subset of machine learning..."
}
```

| Dictionary key | Data type | Contains |
|---|---|---|
| `input` | `str` | Original user question |
| `context` | `list[Document]` | Retrieved documents |
| `answer` | `str` | LLM-generated answer |

Notice that `response["context"]` contains the original retrieved `Document` objects. The string conversion happens inside the document chain for prompt formatting.

You can access each part independently.

```python
# Access the original question
print(response["input"])
```

```python
# Access the retrieved documents
print(response["context"])
```

```python
# Access the generated answer
print(response["answer"])
```

Therefore, your last line:

```python
response['answer']
```

Simply retrieves the value associated with the `answer` key in the response dictionary.

---

## 7. Understanding the internal execution using simple Python code

To understand the entire process more easily, imagine that we did not use `create_retrieval_chain()` or `create_stuff_documents_chain()`.

We could manually implement the same basic workflow.

```python
# Step 1: Define the user question
query = "What is Deep LEarning"


# Step 2: Retrieve relevant document chunks
retrieved_docs = retriever.invoke(query)


# Step 3: Extract and combine the document contents
context = "\n\n".join([
    doc.page_content for doc in retrieved_docs
])


# Step 4: Pass context and input to the prompt template
formatted_prompt = prompt.invoke({
    "context": context,
    "input": query
})


# Step 5: Pass the formatted prompt to the LLM
llm_response = llm.invoke(formatted_prompt)


# Step 6: Extract the generated answer
answer = llm_response.content


# Step 7: Create the final response dictionary
response = {
    "input": query,
    "context": retrieved_docs,
    "answer": answer
}


# Step 8: Display the answer
print(response["answer"])
```

This is a simplified manual implementation intended to teach you the underlying logic, rather than an exact copy of LangChain's internal source code.

Your original LangChain code automates this workflow using just three lines:

```python
document_chain = create_stuff_documents_chain(llm, prompt)

rag_chain = create_retrieval_chain(retriever, document_chain)

response = rag_chain.invoke({"input": "What is Deep LEarning"})
```

---

## 8. Practical examples to understand each component independently

You can execute these examples individually in your Jupyter Notebook.

### Example 1 — Test only the retriever

```python
docs = retriever.invoke("What is Deep Learning?")

for i, doc in enumerate(docs):
    print(f"\n--- Chunk {i+1} ---")
    print(doc.page_content)
```

**Purpose:** Understand what documents are retrieved before they are passed to the document chain.

### Example 2 — Test only the prompt template

```python
formatted_prompt = prompt.invoke({
    "context": "Python is a high-level programming language.",
    "input": "What is Python?"
})

for message in formatted_prompt.to_messages():
    print(message.type)
    print(message.content)
    print()
```

**Purpose:** Understand how the placeholders are replaced without calling the retriever or LLM.

### Example 3 — Test only the document chain

```python
from langchain_core.documents import Document

sample_documents = [
    Document(page_content="Python is a programming language."),
    Document(page_content="Python is widely used in AI development.")
]

answer = document_chain.invoke({
    "input": "What is Python?",
    "context": sample_documents
})

print(answer)
```

**Purpose:** Understand how the document chain accepts documents, formats them and generates an answer without searching ChromaDB.

### Example 4 — Test the complete RAG chain

```python
response = rag_chain.invoke({
    "input": "What is Natural Language Processing?"
})

print("Question:", response["input"])

print("\nRetrieved Documents:")

for doc in response["context"]:
    print(doc.page_content)

print("\nGenerated Answer:")
print(response["answer"])
```

**Purpose:** Understand how all the components work together automatically.

The example retrieved texts and answers above are illustrative; I have not executed your notebook or made any API calls to your LLM.

---

## 9. Complete execution mental diagram

```text
rag_chain.invoke({"input": "What is Deep LEarning"})
                         |
                         v
              create_retrieval_chain
                         |
                         v
            Extract value of "input"
                         |
                         v
             retriever.invoke(query)
                         |
                         v
                 Search ChromaDB
                         |
                         v
            Retrieve Top 3 Documents
                         |
                         v
        Automatically create "context" key
                         |
                         v
        {
            "input": User Question,
            "context": List of Documents
        }
                         |
                         v
                  document_chain
                         |
                         v
           Extract doc.page_content
                         |
                         v
           Combine documents into string
                         |
                         v
                ChatPromptTemplate
                         |
             +-----------+-----------+
             |                       |
             v                       v
      Replace {context}       Replace {input}
      with combined text      with user question
             |                       |
             +-----------+-----------+
                         |
                         v
                Formatted Messages
                         |
                         v
                        LLM
                         |
                         v
                 Generated Answer
                         |
                         v
        {
            "input": User Question,
            "context": List of Documents,
            "answer": Generated Answer
        }
                         |
                         v
                 response["answer"]
```

## 10. Summary — Responsibilities of each component

| Component | Responsibility |
|---|---|
| `system_prompt` | Defines the instructions for the LLM. |
| `ChatPromptTemplate` | Creates a reusable prompt with dynamic placeholders. |
| `retriever` | Searches and retrieves relevant document chunks. |
| `create_stuff_documents_chain()` | Creates a chain that combines documents, formats the prompt and calls the LLM. |
| `create_retrieval_chain()` | Connects retrieval with answer generation and automatically supplies the `context` key. |
| `rag_chain.invoke()` | Executes the complete RAG pipeline. |
| `response["answer"]` | Extracts the final generated answer. |

**The most important concept to remember:**

`create_retrieval_chain()` is responsible for **creating and supplying the context**, whereas `create_stuff_documents_chain()` is responsible for **converting that context into text and inserting it into the prompt template before sending it to the LLM.**
