# Understanding the internal representation of the final RAG chain

The output you are seeing is the **internal representation of the complete RAG chain** created by:

```python
rag_chain = create_retrieval_chain(retriever, document_chain)
rag_chain
```

Previously, we learned that `document_chain` combines the retrieved documents, formats the prompt, passes it to the LLM and extracts the generated answer.

Now, `create_retrieval_chain()` connects the `retriever` with the `document_chain` to automate the complete RAG process.

## 1. Simplified structure of the output

Although your output looks complicated, it contains two main `RunnableAssign` operations connected through the pipe operator `|`.

```python
RunnableAssign(mapper={
    context: ...  # Retrieve relevant documents
})
|
RunnableAssign(mapper={
    answer: ...   # Generate an answer
})
```

This is a simplified representation of your output, not executable Python code.

| Component | Responsibility |
|---|---|
| First `RunnableAssign` | Creates the `context` key and assigns the retrieved documents to it. |
| Second `RunnableAssign` | Creates the `answer` key and assigns the generated answer to it. |
| Pipe operator `\|` | Passes the output of the first operation to the second operation. |

Both operations preserve the existing keys in the input dictionary while adding or updating their respective keys.

## 2. First RunnableAssign — Retrieving relevant documents

Consider the first part of your output:

```python
RunnableAssign(mapper={
    context: RunnableBinding(
        bound=RunnableLambda(lambda x: x['input'])
        | VectorStoreRetriever(...),
        kwargs={},
        config={'run_name': 'retrieve_documents'},
        config_factories=[]
    )
})
```

| Component | Brief explanation |
|---|---|
| `RunnableAssign` | Adds the `context` key to the input dictionary. |
| `mapper` | Defines how the value of the `context` key will be generated. |
| `RunnableLambda` | Wraps a Python function so that it can participate in a LangChain runnable pipeline. |
| `lambda x: x['input']` | Extracts the user's question from the input dictionary. |
| `VectorStoreRetriever` | Searches ChromaDB and returns relevant document chunks. |
| `search_kwargs={'k': 3}` | Configures the retriever to retrieve up to three relevant chunks. |
| `RunnableBinding` | Wraps the retrieval operation with its configuration. |
| `run_name='retrieve_documents'` | Names this execution step for tracing and debugging. |

### Understanding `lambda x: x['input']`

When you execute:

```python
response = rag_chain.invoke({
    "input": "What is Deep LEarning"
})
```

The retrieval chain receives a Python dictionary.

The lambda function extracts only the value associated with the `input` key.

Consider the following simple Python example:

```python
x = {"input": "What is Deep LEarning"}

extract_input = lambda x: x['input']

print(extract_input(x))
```

**Output:**

```text
What is Deep LEarning
```

The equivalent normal Python function is:

```python
def extract_input(x):
    return x['input']
```

LangChain then passes the extracted question to the retriever.

Conceptually:

```python
query = x['input']
retrieved_docs = retriever.invoke(query)
```

The retriever converts the question into an embedding, searches ChromaDB and returns a list of relevant `Document` objects.

### How is the context key created?

The first `RunnableAssign` takes the retrieved documents and assigns them to a new dictionary key named `context`.

**Before the first RunnableAssign:**

```python
{
    "input": "What is Deep LEarning"
}
```

**After the first RunnableAssign:**

```python
{
    "input": "What is Deep LEarning",
    "context": [
        Document(page_content="Deep learning is a subset of machine learning."),
        Document(page_content="Deep learning uses artificial neural networks."),
        Document(page_content="Deep learning is used in computer vision and NLP.")
    ]
}
```

Notice that the original `input` key remains unchanged, and `context` contains a **list of Document objects**, not a string.

The three document contents shown here are illustrative examples, not the actual retrieved output from your notebook.

## 3. Second RunnableAssign — Generating the answer

Consider the second part of your output, simplified for easier understanding:

```python
RunnableAssign(mapper={
    answer: RunnableBinding(
        bound=RunnableBinding(
            bound=RunnableAssign(mapper={
                context: RunnableLambda(format_docs)
            }),
            config={'run_name': 'format_inputs'}
        )
        | ChatPromptTemplate(...)
        | ChatGroq(...)
        | StrOutputParser(),
        config={'run_name': 'stuff_documents_chain'}
    )
})
```

This is the same `document_chain` that you previously created using:

```python
document_chain = create_stuff_documents_chain(llm, prompt)
```

However, it is now connected to the retrieval chain and receives the dictionary produced by the first `RunnableAssign`.

| Component | Responsibility |
|---|---|
| Outer `RunnableAssign` | Adds the generated answer to the `answer` key. |
| Inner `RunnableAssign` | Replaces the `context` value with formatted document text inside the document chain. |
| `RunnableLambda(format_docs)` | Extracts and combines the contents of the retrieved documents. |
| `ChatPromptTemplate` | Replaces the `{context}` and `{input}` placeholders with their corresponding values. |
| `ChatGroq` | Generates an answer using the formatted messages and your configured `openai/gpt-oss-120b` model. |
| `StrOutputParser()` | Extracts the generated answer as a Python string. |

### How is the context passed to the system prompt?

The document chain receives the dictionary containing `input` and `context`.

The internal `format_docs` function combines the `page_content` of the retrieved documents into one string.

Conceptually:

```python
formatted_context = "\n\n".join([
    doc.page_content for doc in retrieved_docs
])
```

The inner `RunnableAssign` then prepares the following dictionary for the prompt template:

```python
{
    "input": "What is Deep LEarning",
    "context": "Deep learning is a subset of machine learning.\n\nDeep learning uses artificial neural networks.\n\nDeep learning is used in computer vision and NLP."
}
```

The `ChatPromptTemplate` matches the dictionary keys with the placeholders defined in your prompt:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])
```

- `{context}` receives the combined document text inside the system message.
- `{input}` receives the user's original question inside the human message.

The formatted messages are passed to `ChatGroq`, and `StrOutputParser()` converts the model's response into a string.

Finally, the outer `RunnableAssign` assigns that string to the `answer` key.

## 4. Understanding the different RunnableAssign operations

Your output actually contains three `RunnableAssign` operations: two at the main RAG chain level and one inside the document chain.

| RunnableAssign | What it does | Value type |
|---|---|---|
| First — retrieval chain | Creates the `context` key. | `list[Document]` |
| Inner — document chain | Formats the `context` value for the prompt. | `str` |
| Second — retrieval chain | Creates the `answer` key. | `str` |

**Important:** The inner `RunnableAssign` formats the context only inside the document chain. It does not replace the original list of documents in the final response dictionary.

Therefore, `response['context']` still contains the original `Document` objects, while `response['answer']` contains the generated answer string.

## 5. Understanding the complete execution using simple Python code

To understand how the two main `RunnableAssign` operations work together, imagine implementing the same basic logic manually:

```python
# Step 1: Receive the input dictionary
chain_data = {
    "input": "What is Deep LEarning"
}

# Step 2: Extract the user's question
query = chain_data['input']

# Step 3: Retrieve relevant documents
retrieved_docs = retriever.invoke(query)

# Step 4: First RunnableAssign creates the context key
chain_data['context'] = retrieved_docs

# Step 5: Execute the document chain
answer = document_chain.invoke(chain_data)

# Step 6: Second RunnableAssign creates the answer key
chain_data['answer'] = answer

# Step 7: Return the final dictionary
response = chain_data

print(response['answer'])
```

This is a simplified manual implementation for understanding the execution logic, not an exact copy of LangChain's internal source code.

Your original code automates this workflow using:

```python
rag_chain = create_retrieval_chain(retriever, document_chain)

response = rag_chain.invoke({
    "input": "What is Deep LEarning"
})
```

## 6. Complete execution mental diagram

```text
         rag_chain.invoke({"input": question})
                           |
                           v
                 First RunnableAssign
                           |
                           v
           RunnableLambda(lambda x: x['input'])
                 Extracts user question
                           |
                           v
                  VectorStoreRetriever
                  Searches ChromaDB
                           |
                           v
                 Returns Document objects
                           |
                           v
               Creates the "context" key
                           |
                           v
              {
                  "input": User Question,
                  "context": List of Documents
              }
                           |
                           v
                  Second RunnableAssign
                           |
                           v
                     document_chain
                           |
                           v
                  Inner RunnableAssign
                           |
                           v
              RunnableLambda(format_docs)
             Converts documents into a string
                           |
                           v
                   ChatPromptTemplate
              Fills {context} and {input}
                           |
                           v
                        ChatGroq
                  Generates the answer
                           |
                           v
                    StrOutputParser
                Extracts answer as a string
                           |
                           v
                Creates the "answer" key
                           |
                           v
               Final Response Dictionary
              {
                  "input": User Question,
                  "context": List of Documents,
                  "answer": Generated Answer
              }
```

## 7. Understanding the remaining configuration

| Configuration | Brief explanation |
|---|---|
| `kwargs={}` | No additional keyword arguments are bound to the runnable. |
| `config={'run_name': 'retrieve_documents'}` | Names the document retrieval step. |
| `config={'run_name': 'format_inputs'}` | Names the document formatting step. |
| `config={'run_name': 'stuff_documents_chain'}` | Names the document-combining and answer-generation chain. |
| `config={'run_name': 'retrieval_chain'}` | Names the complete RAG chain. |
| `config_factories=[]` | No additional configuration-generating functions are specified. |
| `tags=['Chroma', 'OpenAIEmbeddings']` | Labels the retriever for identification and tracing. |

These configurations mainly describe how the runnable components are configured and identified during execution. The `run_name` values do not themselves perform any retrieval or answer generation.

## 8. The most important concept to remember

- The first `RunnableAssign` is responsible for **creating the context** by retrieving relevant documents.
- The inner `RunnableAssign` is responsible for **formatting the context** before passing it to the prompt template.
- The second `RunnableAssign` is responsible for **creating the answer** by executing the document chain.

Displaying `rag_chain` in your Jupyter Notebook only shows the internal structure of the complete RAG pipeline. The actual retrieval and answer generation begin when you call `rag_chain.invoke()`.

I have explained the execution based on your pasted output without executing the notebook or making any LLM API calls.
