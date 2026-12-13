# Conversational RAG and Streaming RAG — Line-by-Line Explanation

In this code, you are learning how to develop different types of **Retrieval-Augmented Generation (RAG) chains using LangChain Expression Language (LCEL)**.

Your code is divided into five major parts:

1. Creating a conversational prompt template.
2. Creating a conversational RAG chain.
3. Creating a streaming RAG chain.
4. Testing RAG chains with multiple questions.
5. Managing conversation history.

Before understanding each line of code, let's understand the difference between the three RAG chains.

| Feature | Simple RAG | Conversational RAG | Streaming RAG |
|---|---|---|---|
| Retrieves relevant documents | Yes | Yes | Yes |
| Uses previous conversation | No | Yes, when supplied | No, in this implementation |
| Generates answers | Yes | Yes | Yes |
| Displays answer incrementally | No, when using `.invoke()` | No, when using `.invoke()` | Yes, when using `.stream()` |
| Manages conversation history | No | Manually | No |

**Understanding the three RAG chains**

```text
Simple RAG
Question → Retrieval + LLM → Complete answer

Conversational RAG
Question → Retrieval + LLM → Context-aware answer
                  ↑
             Chat history

Streaming RAG
Question → Retrieval + LLM → Answer in small chunks

Example: Machine → learning → is → a → subset...
```

**Important:** Conversational RAG and streaming RAG are not mutually exclusive. A conversational RAG chain can also support streaming. These are different capabilities of a RAG system.

# Part 1 — Creating a conversational prompt template

```python
conversational_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Use the provided context to answer questions."),
    ("placeholder", "{chat_history}"),
    ("human", "Context: {context}\n\nQuestion: {input}"),
])
```

## 1.1 Understanding `ChatPromptTemplate.from_messages()`

```python
conversational_prompt = ChatPromptTemplate.from_messages([
```

`ChatPromptTemplate` is a LangChain class used to create structured prompts for chat-based large language models.

`from_messages()` is a class method that allows you to create a prompt containing multiple messages with different roles.

Instead of sending one large string to the LLM, you can organize your prompt into separate messages.

In this example, you are passing a Python list containing three tuples.

```python
[
    ("system", "..."),
    ("placeholder", "..."),
    ("human", "...")
]
```

Each tuple contains two elements:

- The message type or role.
- The content of that message.

The resulting prompt template object is stored inside the variable `conversational_prompt`.

## 1.2 System message

```python
("system", "You are a helpful AI assistant. Use the provided context to answer questions."),
```

The system message provides instructions to the LLM about how it should behave.

Here, you are instructing the LLM to behave as a helpful AI assistant and use the retrieved context to answer the user's questions.

It remains the same for every invocation of this prompt template.

## 1.3 Placeholder message

```python
("placeholder", "{chat_history}"),
```

This is one of the most important lines in conversational RAG.

The `placeholder` reserves a position inside the prompt where previous conversation messages will be inserted.

`{chat_history}` is a dynamic variable. Its value will be supplied when you invoke the chain.

It is shorthand for a message placeholder similar to:

```python
MessagesPlaceholder(
    variable_name="chat_history",
    optional=True
)
```

For example, initially your conversation history might be:

```python
chat_history = []
```

After the first conversation, it might contain:

```python
chat_history = [
    HumanMessage(content="What is machine learning?"),
    AIMessage(content="Machine learning is a subset of AI.")
]
```

When the prompt is formatted, these messages are inserted into the placeholder position.

**How the prompt changes with conversation history**

**First question**

```text
System message
You are a helpful AI assistant. Use the provided context to answer questions.

chat_history = [] — No previous messages

Current human message
Context: Retrieved document content...

Question: What is machine learning?
```

**Follow-up question**

```text
System message
You are a helpful AI assistant. Use the provided context to answer questions.

Inserted chat_history
What is machine learning?
Machine learning is a subset of AI.

Current human message
Context: Retrieved document content...

Question: How is it different from traditional programming?
```

Illustrative example of the messages sent to the LLM.

Remember that the placeholder itself does not store conversation history. It only provides a place for inserting conversation history.

## 1.4 Human message

```python
("human", "Context: {context}\n\nQuestion: {input}"),
```

The human message contains the current question and the retrieved context.

There are two dynamic variables in this message.

| Variable | Purpose |
|---|---|
| `{context}` | Relevant information retrieved from the FAISS vector store and formatted as text |
| `{input}` | The current question asked by the user |
| `\n` | Creates a new line |
| `\n\n` | Creates a blank line between two sections |

Suppose the values are:

```python
context = "Machine learning is a subset of artificial intelligence."

input = "What is machine learning?"
```

After inserting these values, the human message becomes:

```text
Context: Machine learning is a subset of artificial intelligence.

Question: What is machine learning?
```

Therefore, your complete conversational prompt has three input variables:

```text
chat_history
context
input
```

The chain must provide the appropriate values for these variables.

# Part 2 — Creating the conversational RAG chain

```python
def create_conversational_rag():
    """Create a conversational RAG chain with memory"""
    return (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x["input"]))
        )
        | conversational_prompt
        | llm
        | StrOutputParser()
    )
```

## 2.1 Defining a Python function

```python
def create_conversational_rag():
```

- `def` is a Python keyword used to define a function.
- `create_conversational_rag` is the name of the function.
- `()` means that this function does not accept any explicit parameters.
- `:` indicates the beginning of the function body.

The purpose of this function is to construct and return a conversational RAG chain.

It does not retrieve documents or generate an answer immediately. It creates a chain that can perform these operations later.

## 2.2 Understanding the docstring

```python
"""Create a conversational RAG chain with memory"""
```

This is called a **docstring**.

A docstring describes the purpose of a function, class or module.

It helps developers understand what the function does.

However, the word "memory" in this docstring does not mean that LangChain automatically stores conversation history in this implementation. You are responsible for managing the history manually.

## 2.3 The return statement

```python
return (
```

The `return` keyword returns a value or an object from a Python function.

In this case, the function returns an entire LangChain RAG chain.

The parentheses allow you to write the chain across multiple lines, making the code easier to read.

## 2.4 Understanding `RunnablePassthrough.assign()`

```python
RunnablePassthrough.assign(
    context=lambda x: format_docs(retriever.invoke(x["input"]))
)
```

This is the most important Python logic in your conversational RAG chain.

First, understand the difference between these two operations.

| Method | Purpose |
|---|---|
| `RunnablePassthrough()` | Passes the original input forward without changing it |
| `RunnablePassthrough.assign()` | Preserves the original input dictionary and adds or updates specified keys |

### Simple Python example

Suppose you have the following dictionary:

```python
data = {
    "name": "Ali",
    "age": 25
}
```

You want to preserve the existing data but add another key.

```python
data["city"] = "Karachi"
```

The resulting dictionary becomes:

```python
{
    "name": "Ali",
    "age": 25,
    "city": "Karachi"
}
```

Conceptually, `RunnablePassthrough.assign()` performs a similar operation within a LangChain chain, producing a dictionary with the original fields and the assigned fields.

### Basic LangChain example

```python
chain = RunnablePassthrough.assign(
    city=lambda x: "Karachi"
)

result = chain.invoke({
    "name": "Ali",
    "age": 25
})

print(result)
```

Output:

```python
{
    "name": "Ali",
    "age": 25,
    "city": "Karachi"
}
```

Notice that the original keys are preserved, and a new key called `city` is added.

Your conversational RAG chain uses exactly this concept to add the `context` key.

## 2.5 Understanding the lambda function

```python
context=lambda x: format_docs(retriever.invoke(x["input"]))
```

Let's divide this line into smaller parts.

```python
lambda x:
```

A lambda function is a small anonymous Python function.

It is commonly used when you need a simple function without defining it separately using the `def` keyword.

For example:

```python
square = lambda x: x * x

print(square(5))
```

Output:

```text
25
```

The equivalent normal Python function is:

```python
def square(x):
    return x * x
```

Both functions perform the same operation.

### What does `x` represent in your code?

```python
lambda x: format_docs(retriever.invoke(x["input"]))
```

Here, `x` represents the entire input dictionary received by the conversational RAG chain.

For example, when you invoke the chain:

```python
conversational_rag.invoke({
    "input": "What is machine learning?",
    "chat_history": []
})
```

The value of `x` becomes:

```python
x = {
    "input": "What is machine learning?",
    "chat_history": []
}
```

You can think of `x` as a container holding all the information supplied to the chain.

### Understanding `x["input"]`

```python
x["input"]
```

This is normal Python dictionary indexing.

It retrieves the value associated with the key `"input"`.

Example:

```python
x = {
    "input": "What is machine learning?",
    "chat_history": []
}

print(x["input"])
```

Output:

```text
What is machine learning?
```

Notice that you are extracting only the current question, not the entire dictionary.

### Understanding `retriever.invoke()`

```python
retriever.invoke(x["input"])
```

The retriever receives the user's question and searches the vector store for relevant documents.

After evaluating `x["input"]`, the statement becomes equivalent to:

```python
retriever.invoke("What is machine learning?")
```

The retriever generally returns a list of LangChain `Document` objects.

For example, an illustrative result could be:

```python
[
    Document(
        page_content="Machine learning is a subset of artificial intelligence.",
        metadata={"source": "ai_notes.txt"}
    ),
    Document(
        page_content="Machine learning allows computers to learn from data.",
        metadata={"source": "ml_notes.txt"}
    )
]
```

Each document may contain:

- `page_content`: The actual text of the document or chunk.
- `metadata`: Additional information about that document.

### Understanding `format_docs()`

```python
format_docs(retriever.invoke(x["input"]))
```

`format_docs()` is a helper function responsible for converting the retrieved documents into formatted text that can be inserted into the prompt.

A typical implementation looks like this:

```python
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )
```

The exact formatting depends on how your earlier `format_docs()` function was defined.

The purpose is to convert a list of document objects into a single string.

For example:

**Before formatting:**

```python
[
    Document(page_content="Machine learning is a subset of AI."),
    Document(page_content="Machine learning learns from data.")
]
```

**After formatting:**

```text
Machine learning is a subset of AI.

Machine learning learns from data.
```

This formatted string becomes the value of the `context` key.

## 2.6 Complete execution of `RunnablePassthrough.assign()`

```python
RunnablePassthrough.assign(
    context=lambda x: format_docs(retriever.invoke(x["input"]))
)
```

Let's understand the entire execution process step by step.

**Interactive execution flow**

**Step 1 of 5 — Receive input dictionary**

```python
x = {
    "input": "What is machine learning?",
    "chat_history": []
}
```

The entire dictionary is received by the lambda function.

**Step 2 of 5 — Extract the current question**

```python
x["input"]

# Result
"What is machine learning?"
```

Dictionary indexing extracts only the user's question.

**Step 3 of 5 — Retrieve documents**

```python
retriever.invoke(x["input"])

# Illustrative result
[Document(page_content="ML is a subset of AI."),
 Document(page_content="ML learns from data.")]
```

The retriever searches the vector store for relevant information.

**Step 4 of 5 — Format retrieved documents**

```python
format_docs(retrieved_docs)

# Result
"ML is a subset of AI.\n\nML learns from data."
```

The document objects are converted into one text string.

**Step 5 of 5 — Assign context**

```python
{
    "input": "What is machine learning?",
    "chat_history": [],
    "context": "ML is a subset of AI.\n\nML learns from data."
}
```

The original dictionary fields are preserved and the new context field is added.

The important point is that the input dictionary originally contains two keys.

```python
{
    "input": "...",
    "chat_history": []
}
```

After executing `RunnablePassthrough.assign()`, it contains three keys.

```python
{
    "input": "...",
    "chat_history": [],
    "context": "Retrieved document text..."
}
```

Now all three variables required by your conversational prompt are available.

## 2.7 Converting the lambda function into a normal Python function

Since you are learning Python, it is useful to understand how the same logic can be written without a lambda function.

Your original code:

```python
RunnablePassthrough.assign(
    context=lambda x: format_docs(retriever.invoke(x["input"]))
)
```

Beginner-friendly alternative:

```python
def retrieve_context(x):
    question = x["input"]

    retrieved_documents = retriever.invoke(question)

    formatted_context = format_docs(retrieved_documents)

    return formatted_context
```

Now you can write:

```python
RunnablePassthrough.assign(
    context=retrieve_context
)
```

Both approaches perform the same operation.

The second approach is easier to understand and debug because every operation is written separately.

You could also add print statements to observe the execution.

```python
def retrieve_context(x):
    print("Input dictionary:", x)

    question = x["input"]
    print("Question:", question)

    retrieved_documents = retriever.invoke(question)
    print("Retrieved documents:", retrieved_documents)

    formatted_context = format_docs(retrieved_documents)
    print("Formatted context:", formatted_context)

    return formatted_context
```

This is particularly useful when you are debugging a RAG application inside a Jupyter notebook.

## 2.8 Understanding the pipe operator `|`

```python
| conversational_prompt
| llm
| StrOutputParser()
```

The `|` operator is used by LangChain Expression Language (LCEL) to connect different components into a chain.

The output of one component becomes the input of the next component.

### First component

```python
RunnablePassthrough.assign(...)
```

Retrieves documents, formats them and adds the `context` key to the input dictionary.

### Second component

```python
| conversational_prompt
```

Receives the dictionary containing:

```python
{
    "input": "What is machine learning?",
    "chat_history": [],
    "context": "Retrieved information..."
}
```

It inserts these values into the prompt template and produces structured chat messages.

### Third component

```python
| llm
```

Receives the formatted prompt and generates an answer.

A chat model generally returns an `AIMessage` object.

For example:

```python
AIMessage(
    content="Machine learning is a subset of artificial intelligence."
)
```

The actual message object may contain additional metadata.

### Fourth component

```python
| StrOutputParser()
```

`StrOutputParser` extracts the textual content from the model's response and returns it as a normal Python string.

Before parsing:

```python
AIMessage(
    content="Machine learning is a subset of AI."
)
```

After parsing:

```python
"Machine learning is a subset of AI."
```

This makes the answer easier to print, store, process and add to conversation history.

## 2.9 Complete mental diagram of conversational RAG

```text
Input dictionary
input + chat_history
        |
        v
RunnablePassthrough.assign()
Retrieve → Format → Assign context
        |
        v
Updated dictionary
input + chat_history + context
        |
        v
conversational_prompt
Format structured chat messages
        |
        v
LLM
Generate AIMessage
        |
        v
StrOutputParser()
Extract plain text
        |
        v
Final answer (Python string)
```

## 2.10 Creating the conversational RAG object

```python
conversational_rag = create_conversational_rag()
```

Here, you are calling the Python function that you defined earlier.

The function constructs the LangChain pipeline and returns it.

The returned chain object is stored inside the variable:

```python
conversational_rag
```

At this stage, the chain has been created, but no question has been asked.

To execute the chain, you need to call `.invoke()`.

```python
conversational_rag.invoke({
    "input": "What is machine learning?",
    "chat_history": []
})
```

## 2.11 Displaying the chain in Jupyter Notebook

```python
conversational_rag
```

Since you are working inside a Jupyter notebook, writing the variable name as the last expression in a cell displays its representation automatically.

It may show the different components of the chain, such as:

```text
RunnableAssign
ChatPromptTemplate
ChatOpenAI
StrOutputParser
```

This statement does not execute the RAG chain. It only displays information about the constructed object.

---

# Part 3 — Creating a streaming RAG chain

```python
### streaming RAG chain
streaming_rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | simple_prompt
    | llm
)
```

## 3.1 What is streaming?

Normally, when you ask an LLM a question using `.invoke()`, your program waits until the model generates the complete answer.

With streaming, you can receive and display small portions of the answer while the model is still generating it.

This is similar to how you see responses appearing gradually when using ChatGPT.

**Normal response vs. streaming response**

**Normal response — `.invoke()`**

```text
[ Waiting for complete answer... ] [ Full answer ]
Start ------------------------------------ Finish
```

**Streaming response — `.stream()`**

```text
[Machine] [learning] [is a] [subset] [of AI.]
Start -------------------------------- Finish
```

Illustrative timeline. Streaming chunks are not necessarily complete words or individual tokens.

Streaming does not necessarily reduce the total generation time. However, it improves the user experience because the user starts receiving the answer earlier.

## 3.2 Creating the streaming chain variable

```python
streaming_rag_chain = (
```

You are creating a variable named `streaming_rag_chain` that will store the entire streaming-capable RAG pipeline.

Unlike the conversational chain, you are creating this chain directly rather than inside a separate Python function.

## 3.3 Understanding the dictionary

```python
{
    "context": retriever | format_docs,
    "question": RunnablePassthrough()
}
```

This dictionary contains two keys:

```python
"context"
"question"
```

In LCEL, a dictionary used in this position is converted into a parallel runnable structure, commonly known as `RunnableParallel`.

Both branches receive the same original input.

Suppose you execute:

```python
streaming_rag_chain.stream(
    "What is machine learning?"
)
```

The input string is passed to both branches.

### First branch: retrieving the context

```python
"context": retriever | format_docs
```

This branch performs two operations.

```python
retriever
```

Retrieves relevant documents based on the question.

```python
| format_docs
```

Converts the retrieved documents into formatted text.

The formatted text becomes the value of the `context` key.

For example:

```python
"context": "Machine learning allows computers to learn from data."
```

### Second branch: preserving the original question

```python
"question": RunnablePassthrough()
```

`RunnablePassthrough()` receives the original input and returns it without modification.

Input:

```python
"What is machine learning?"
```

Output:

```python
"What is machine learning?"
```

Therefore, the original question becomes the value of the `question` key.

### Complete mental diagram

```text
               "What is machine learning?"
                           |
              +------------+------------+
              |                         |
              v                         v
          retriever             RunnablePassthrough()
              |                         |
              v                         |
          format_docs                   |
              |                         |
              v                         v
           "context"                 "question"
        Retrieved text            Original question
              |                         |
              +------------+------------+
                           |
                           v
                     simple_prompt
                           |
                           v
                          LLM
```

After both dictionary branches execute, the resulting dictionary will look something like this:

```python
{
    "context": "Machine learning allows computers to learn from data.",
    "question": "What is machine learning?"
}
```

## 3.4 Passing the dictionary to the prompt

```python
| simple_prompt
```

The dictionary is passed to your previously defined `simple_prompt`.

The prompt uses the values associated with the `context` and `question` keys.

The formatted prompt might look like:

```text
Context:
Machine learning allows computers to learn from data.

Question:
What is machine learning?
```

## 3.5 Passing the prompt to the LLM

```python
| llm
```

The formatted prompt is passed to the large language model, which generates an answer.

Notice that this chain does not contain:

```python
| StrOutputParser()
```

Because there is no output parser, you can work directly with the chat model's message objects.

When streaming, these are generally `AIMessageChunk` objects.

For example:

```python
AIMessageChunk(content="Machine")
AIMessageChunk(content=" learning")
AIMessageChunk(content=" is")
AIMessageChunk(content=" a subset")
AIMessageChunk(content=" of AI.")
```

Later, you will use:

```python
chunk.content
```

To extract the text from each chunk.

However, removing `StrOutputParser()` is not a requirement for streaming. You can also stream strings through a chain that includes `StrOutputParser()`.

## 3.6 Difference between `.assign()` and the dictionary approach

This is an important comparison between your two chain implementations.

| Feature | `RunnablePassthrough.assign()` | Dictionary approach |
|---|---|---|
| Original input | Dictionary | Any compatible input |
| Preserves original dictionary fields | Yes | Not automatically |
| Creates additional fields | Yes | Yes |
| Output dictionary | Original fields plus assigned fields | Keys explicitly defined in the mapping |
| Used here for | Conversational RAG | Streaming RAG |

In your conversational RAG chain:

```python
RunnablePassthrough.assign(
    context=lambda x: format_docs(retriever.invoke(x["input"]))
)
```

You need to preserve the existing `input` and `chat_history` keys.

In your streaming RAG chain:

```python
{
    "context": retriever | format_docs,
    "question": RunnablePassthrough()
}
```

You only need to construct a new dictionary containing `context` and `question`.

# Part 4 — Displaying chain creation messages

```python
print("Modern RAG chains created successfully!")
print("Available chains:")
print("- simple_rag_chain: Basic Q&A")
print("- conversational_rag: Maintains conversation history")
print("- streaming_rag_chain: Supports token streaming")
```

These are normal Python `print()` statements.

They display informational messages in your Jupyter notebook.

Output:

```text
Modern RAG chains created successfully!
Available chains:
- simple_rag_chain: Basic Q&A
- conversational_rag: Maintains conversation history
- streaming_rag_chain: Supports token streaming
```

These statements do not execute, test or validate any RAG chain. They only print the messages.

Also, the statement about maintaining conversation history refers to the functionality you will implement manually later in your code.

---

# Part 5 — Creating a function to test RAG chains

```python
# Test function for different chain types
def test_rag_chains(question: str):
    """Test all RAG chain variants"""
    print(f"Question: {question}")
    print("=" * 80)
    
    # 1. Simple RAG
    print("\n1. Simple RAG Chain:")
    answer = simple_rag_chain.invoke(question)
    print(f"Answer: {answer}")

    print("\n2. Streaming RAG:")
    print("Answer: ", end="", flush=True)
    for chunk in streaming_rag_chain.stream(question):
        print(chunk.content, end="", flush=True)
    print()
```

The purpose of this function is to test the simple and streaming RAG chains using the same question.

Although the docstring says "all RAG chain variants," this function actually tests only two chains. The conversational RAG chain is tested separately later.

## 5.1 Defining the function

```python
def test_rag_chains(question: str):
```

You are defining a Python function called `test_rag_chains`.

Unlike your previous function, this function accepts one parameter.

```python
question: str
```

- `question` is the parameter name.
- `str` is a Python type hint indicating that the expected value is a string.

For example:

```python
test_rag_chains("What is artificial intelligence?")
```

Inside the function, the value of `question` will be:

```python
question = "What is artificial intelligence?"
```

A Python type hint does not automatically prevent someone from passing a different data type at runtime.

## 5.2 Printing the question using an f-string

```python
print(f"Question: {question}")
```

The letter `f` before the string means that it is a formatted string, commonly known as an **f-string**.

It allows you to insert variable values directly inside a string.

Example:

```python
question = "What is AI?"

print(f"Question: {question}")
```

Output:

```text
Question: What is AI?
```

Python replaces `{question}` with the actual value of the variable.

## 5.3 String multiplication

```python
print("=" * 80)
```

In Python, multiplying a string by an integer repeats that string.

Example:

```python
print("=" * 5)
```

Output:

```text
=====
```

Similarly:

```python
print("=" * 80)
```

Prints the equal sign 80 times.

Its purpose is to create a visual separator in the notebook output.

## 5.4 Printing the heading

```python
print("\n1. Simple RAG Chain:")
```

The `\n` character represents a new line.

It adds a blank line before the heading, making the output easier to read.

## 5.5 Executing the simple RAG chain

```python
answer = simple_rag_chain.invoke(question)
```

This line actually executes your previously created simple RAG chain.

The `.invoke()` method passes the question through all the components of the chain.

The execution process is:

```text
User question
      |
      v
Retriever
      |
      v
Retrieved documents
      |
      v
Format documents
      |
      v
Prompt template
      |
      v
LLM
      |
      v
Final answer
```

The function waits until the complete answer has been generated.

The returned answer is stored in the variable:

```python
answer
```

For example:

```python
answer = "Artificial intelligence is a broad field of computer science."
```

## 5.6 Printing the answer

```python
print(f"Answer: {answer}")
```

This f-string inserts the value of the `answer` variable into the printed message.

Example output:

```text
Answer: Artificial intelligence is a broad field of computer science.
```

## 5.7 Printing the streaming heading

```python
print("\n2. Streaming RAG:")
```

This prints a heading for the next RAG chain test.

## 5.8 Understanding `end=""` and `flush=True`

```python
print("Answer: ", end="", flush=True)
```

This line introduces two important parameters of Python's `print()` function.

### Understanding `end=""`

By default, the `print()` function adds a new line after printing something.

Example:

```python
print("Hello")
print("World")
```

Output:

```text
Hello
World
```

Internally, the default behavior is similar to:

```python
print("Hello", end="\n")
print("World", end="\n")
```

However, when you write:

```python
print("Hello", end="")
print("World", end="")
```

Output:

```text
HelloWorld
```

Both strings are printed on the same line because `end=""` prevents Python from automatically adding a newline.

Another example:

```python
print("Hello", end=" ")
print("World")
```

Output:

```text
Hello World
```

In your streaming code:

```python
print("Answer: ", end="", flush=True)
```

You want the upcoming answer chunks to appear immediately after `Answer:`, rather than starting on a new line.

### Understanding `flush=True`

Python's output can sometimes be temporarily held in an output buffer before being displayed.

Setting:

```python
flush=True
```

Instructs Python to flush the output buffer immediately.

This is particularly useful when displaying streaming responses. You want each generated chunk to be sent to the output as soon as it becomes available, rather than being unnecessarily buffered.

Jupyter's frontend may still control exactly when the output is rendered on the screen.

## 5.9 Understanding the streaming for loop

```python
for chunk in streaming_rag_chain.stream(question):
    print(chunk.content, end="", flush=True)
```

This is the most important part of your streaming implementation.

Let's break it down.

### The `.stream()` method

```python
streaming_rag_chain.stream(question)
```

Unlike `.invoke()`, which returns the complete result, `.stream()` provides an iterator that yields output chunks as they become available.

For example, conceptually, the chunks could be:

```python
AIMessageChunk(content="Machine")
AIMessageChunk(content=" learning")
AIMessageChunk(content=" is")
AIMessageChunk(content=" a")
AIMessageChunk(content=" subset of AI.")
```

The actual chunk sizes and contents depend on the model and its streaming implementation.

### The for loop

```python
for chunk in streaming_rag_chain.stream(question):
```

A Python `for` loop iterates over an iterable.

In each iteration, the variable `chunk` receives the next available message chunk from the stream.

Consider a simple Python example:

```python
words = ["Machine", " learning", " is", " powerful."]

for word in words:
    print(word)
```

Output:

```text
Machine
 learning
 is
 powerful.
```

In your RAG chain, instead of iterating over a predefined list, you are iterating over chunks produced by the LLM.

### Extracting the content

```python
chunk.content
```

The variable `chunk` generally holds an `AIMessageChunk` object, not just a plain string.

For example:

```python
chunk = AIMessageChunk(content="Machine")
```

Accessing:

```python
chunk.content
```

Returns its content:

```python
"Machine"
```

For the text responses in this example, the content is a string.

### Printing every chunk

```python
print(chunk.content, end="", flush=True)
```

For every iteration, Python extracts the chunk content and prints it.

`end=""` prevents a newline after each chunk.

`flush=True` requests immediate flushing of the printed output.

## 5.10 Visual execution of the streaming loop

**Streaming response simulator**

```text
Answer: ▍

"Machine" " learning" " is" " a" " subset" " of" " artificial" " intelligence."

0 of 8 example chunks received
```

**Current iteration: 1**

```python
chunk.content = "Machine"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine▍

1 of 8 example chunks received
```

**Current iteration: 2**

```python
chunk.content = " learning"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning▍

2 of 8 example chunks received
```

**Current iteration: 3**

```python
chunk.content = " is"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning is▍

3 of 8 example chunks received
```

**Current iteration: 4**

```python
chunk.content = " a"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning is a▍

4 of 8 example chunks received
```

**Current iteration: 5**

```python
chunk.content = " subset"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning is a subset▍

5 of 8 example chunks received
```

**Current iteration: 6**

```python
chunk.content = " of"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning is a subset of▍

6 of 8 example chunks received
```

**Current iteration: 7**

```python
chunk.content = " artificial"
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning is a subset of artificial▍

7 of 8 example chunks received
```

**Current iteration: 8**

```python
chunk.content = " intelligence."
print(chunk.content, end="", flush=True)
```

```text
Answer: Machine learning is a subset of artificial intelligence.

8 of 8 example chunks received
```

Click Receive next chunk to understand how each iteration builds the final answer.

The following table represents the same execution process.

| Iteration | `chunk.content` | Output displayed so far |
|---|---|---|
| 1 | `"Machine"` | Machine |
| 2 | `" learning"` | Machine learning |
| 3 | `" is"` | Machine learning is |
| 4 | `" a"` | Machine learning is a |
| 5 | `" subset"` | Machine learning is a subset |
| 6 | `" of"` | Machine learning is a subset of |
| 7 | `" artificial"` | Machine learning is a subset of artificial |
| 8 | `" intelligence."` | Machine learning is a subset of artificial intelligence. |

## 5.11 The final `print()` statement

```python
print()
```

This is an empty `print()` statement.

It prints a newline after the streaming loop has finished.

Remember that every previous print statement inside the loop uses:

```python
end=""
```

Therefore, no newline is automatically added at the end of the streaming response.

The final `print()` ensures that subsequent notebook output starts on a new line.

---

# Part 6 — Executing the test function

```python
test_rag_chains("What is the difference between AI and machine learning")
```

Here, you are calling the function that you defined earlier.

The argument:

```python
"What is the difference between AI and machine learning"
```

Is assigned to the function parameter:

```python
question
```

Inside the function, both RAG chains will receive the same question.

```python
answer = simple_rag_chain.invoke(question)
```

And:

```python
streaming_rag_chain.stream(question)
```

The simple RAG chain generates and returns the complete answer, whereas the streaming RAG chain produces the answer incrementally.

Both chains execute independently, so their generated answers may be slightly different.

---

# Part 7 — Testing with multiple questions

```python
# Test with multiple questions
test_questions = [
    "What is the difference between AI and Machine Learning?",
    "Explain deep learning in simple terms",
    "How does NLP work?"
]

for question in test_questions:
    print("\n" + "=" * 80 + "\n")
    test_rag_chains(question)
```

## 7.1 Creating a Python list

```python
test_questions = [
    "What is the difference between AI and Machine Learning?",
    "Explain deep learning in simple terms",
    "How does NLP work?"
]
```

You are creating a Python list containing three strings.

The list is stored in the variable `test_questions`.

Each element has an index.

| Index | Value |
|---|---|
| 0 | What is the difference between AI and Machine Learning? |
| 1 | Explain deep learning in simple terms |
| 2 | How does NLP work? |

You could access individual questions manually using indexing.

```python
print(test_questions[0])
print(test_questions[1])
print(test_questions[2])
```

However, instead of writing separate statements, you are using a `for` loop to automate the process.

## 7.2 Iterating over the list

```python
for question in test_questions:
```

The `for` loop iterates over every element of the `test_questions` list.

During each iteration, the variable `question` receives one element from the list.

| Iteration | Value of `question` |
|---|---|
| 1 | What is the difference between AI and Machine Learning? |
| 2 | Explain deep learning in simple terms |
| 3 | How does NLP work? |

The loop will execute three times because the list contains three elements.

## 7.3 String concatenation and multiplication

```python
print("\n" + "=" * 80 + "\n")
```

This line combines three Python string operations.

```python
"\n"
```

Creates a newline.

```python
"=" * 80
```

Creates a string containing 80 equal signs.

```python
+
```

Concatenates, or joins, strings together.

A simplified example:

```python
print("\n" + "=" * 5 + "\n")
```

Output:

```text

=====

```

The purpose is to visually separate the results of different questions.

## 7.4 Calling a function inside the for loop

```python
test_rag_chains(question)
```

For every iteration, the current question is passed as an argument to the `test_rag_chains()` function.

You can think of the entire loop as a shorter version of this code:

```python
test_rag_chains(
    "What is the difference between AI and Machine Learning?"
)

test_rag_chains(
    "Explain deep learning in simple terms"
)

test_rag_chains(
    "How does NLP work?"
)
```

The benefit of using a loop is that you can add more questions to the list without modifying the testing logic.

## 7.5 Complete execution flow

```text
                       test_questions list
                               |
          +--------------------+--------------------+
          |                    |                    |
          v                    v                    v
      Question 1           Question 2           Question 3
          |                    |                    |
          v                    v                    v
   test_rag_chains()    test_rag_chains()    test_rag_chains()
          |                    |                    |
          v                    v                    v
      Simple RAG           Simple RAG           Simple RAG
       .invoke()            .invoke()            .invoke()
          |                    |                    |
          v                    v                    v
    Streaming RAG        Streaming RAG        Streaming RAG
       .stream()            .stream()            .stream()

Iterations execute sequentially, from left to right.
```

Since there are three questions and two RAG chains, this loop executes the RAG chains six times.

| Operation | Total executions |
|---|---:|
| For loop iterations | 3 |
| Simple RAG chain | 3 |
| Streaming RAG chain | 3 |
| Total RAG chain executions | 6 |

This excludes the earlier individual call to `test_rag_chains()`.

Testing multiple questions is useful for evaluating a RAG application's responses, although this code does not automatically measure answer accuracy or retrieval quality.

---

# Part 8 — Conversational RAG example

```python
## Conversational example
print("\n3. Conversational RAG Example:")
chat_history = []
```

This section demonstrates how to maintain conversation history between multiple questions.

## 8.1 Creating an empty conversation history

```python
chat_history = []
```

You are creating an empty Python list.

Initially, there are no previous conversations, so the list does not contain any elements.

```python
print(chat_history)
```

Output:

```python
[]
```

You will gradually add human messages and AI messages to this list.

This list acts as the memory of your conversational RAG implementation.

However, it is temporary, in-memory storage. Restarting the Jupyter kernel or rerunning this initialization statement will clear or reset the conversation history.

# Part 9 — Asking the first question

```python
# First question
q1 = "What is machine learning?"

a1 = conversational_rag.invoke({
    "input": q1,
    "chat_history": chat_history
})

print(f"Q1: {q1}")
print(f"A1: {a1}")
```

## 9.1 Storing the first question

```python
q1 = "What is machine learning?"
```

You are creating a Python string variable named `q1`.

Here, `q1` represents Question 1.

## 9.2 Invoking the conversational RAG chain

```python
a1 = conversational_rag.invoke({
    "input": q1,
    "chat_history": chat_history
})
```

Unlike the simple RAG chain, which accepts a question as a string in your implementation, the conversational RAG chain accepts a dictionary.

The dictionary contains two keys:

```python
"input"
"chat_history"
```

When Python evaluates the variable values, the dictionary becomes:

```python
{
    "input": "What is machine learning?",
    "chat_history": []
}
```

This dictionary is passed to the conversational RAG chain.

Remember the chain you created earlier:

```python
return (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(x["input"]))
    )
    | conversational_prompt
    | llm
    | StrOutputParser()
)
```

### Step 1 — Receive the dictionary

```python
x = {
    "input": "What is machine learning?",
    "chat_history": []
}
```

### Step 2 — Extract the question

```python
x["input"]
```

Result:

```python
"What is machine learning?"
```

### Step 3 — Retrieve documents

```python
retriever.invoke(x["input"])
```

The retriever retrieves relevant documents from the vector store.

### Step 4 — Format the documents

```python
format_docs(retriever.invoke(x["input"]))
```

The retrieved documents are converted into formatted text.

### Step 5 — Add the context key

The resulting dictionary could look like:

```python
{
    "input": "What is machine learning?",
    "chat_history": [],
    "context": "Machine learning is a branch of AI that allows computers to learn from data."
}
```

### Step 6 — Create the prompt

The dictionary is passed into `conversational_prompt`.

The resulting messages could look like this:

```text
SYSTEM:
You are a helpful AI assistant. Use the provided
context to answer questions.

HUMAN:
Context: Machine learning is a branch of AI that
allows computers to learn from data.

Question: What is machine learning?
```

Since `chat_history` is empty, no previous messages are inserted.

### Step 7 — Generate and parse the answer

The LLM generates an answer, and `StrOutputParser()` converts it into a normal string.

The returned answer is stored inside the variable `a1`.

For example:

```python
a1 = "Machine learning is a subset of artificial intelligence that enables computers to learn from data."
```

This is an illustrative answer, not an actual result from executing your notebook.

## 9.3 Printing the first conversation

```python
print(f"Q1: {q1}")
print(f"A1: {a1}")
```

Example output:

```text
Q1: What is machine learning?

A1: Machine learning is a subset of artificial intelligence
that enables computers to learn from data.
```

At this stage, you have generated the first answer.

But your `chat_history` is still empty.

```python
chat_history = []
```

The conversational chain has not automatically saved anything.

---

# Part 10 — Updating conversation history

```python
# Update history
chat_history.extend([
    HumanMessage(content=q1),
    AIMessage(content=a1)
])
```

This is another extremely important part of your conversational RAG implementation.

Here, you are manually storing both the user's question and the AI's answer inside the conversation history list.

## 10.1 Understanding `HumanMessage`

```python
HumanMessage(content=q1)
```

`HumanMessage` is a LangChain class that represents a message sent by a human user.

You are creating an object of this class.

The `content` parameter contains the actual message.

Since:

```python
q1 = "What is machine learning?"
```

The statement becomes equivalent to:

```python
HumanMessage(
    content="What is machine learning?"
)
```

LangChain now knows that this message was sent by the human.

## 10.2 Understanding `AIMessage`

```python
AIMessage(content=a1)
```

`AIMessage` is a LangChain class representing a message generated by an AI assistant.

For example:

```python
AIMessage(
    content="Machine learning is a subset of artificial intelligence."
)
```

LangChain now knows that this message represents the assistant's previous answer.

## 10.3 Difference between message classes

| Class | Purpose |
|---|---|
| `SystemMessage` | Instructions describing how the AI should behave |
| `HumanMessage` | Message sent by the user |
| `AIMessage` | Message generated by the AI |
| `AIMessageChunk` | Partial message generated during streaming |

These classes help the chat model distinguish between different participants and message types.

## 10.4 Understanding the `.extend()` method

```python
chat_history.extend([
    HumanMessage(content=q1),
    AIMessage(content=a1)
])
```

`.extend()` is a built-in Python list method.

It adds every element from an iterable individually to an existing list.

### Simple Python example

```python
numbers = [1, 2]

numbers.extend([3, 4])

print(numbers)
```

Output:

```python
[1, 2, 3, 4]
```

The existing elements are preserved, and the new elements are added.

### Difference between `.append()` and `.extend()`

Suppose you have:

```python
numbers = [1, 2]
```

Using `.append()`:

```python
numbers.append([3, 4])

print(numbers)
```

Output:

```python
[1, 2, [3, 4]]
```

Using `.extend()` on the original list:

```python
numbers = [1, 2]

numbers.extend([3, 4])

print(numbers)
```

Output:

```python
[1, 2, 3, 4]
```

| Method | Result | Behavior |
|---|---|---|
| `.append([3, 4])` | `[1, 2, [3, 4]]` | Adds the entire list as one element |
| `.extend([3, 4])` | `[1, 2, 3, 4]` | Adds each element individually |

You are using `.extend()` because you want to add two separate message objects to the history.

**Visual difference between append and extend**

**.extend()**

```text
Original list
[1] [2]

New elements: [3, 4]
        |
        v
numbers.extend([3, 4])
        |
        v
Resulting list
[1] [2] [3] [4]
```

**Result:** `[1, 2, 3, 4]`

Length of resulting list: 4

**.append()**

```text
Original list
[1] [2]

New elements: [3, 4]
        |
        v
numbers.append([3, 4])
        |
        v
Resulting list
[1] [2] [[3] [4]]
```

**Result:** `[1, 2, [3, 4]]`

Length of resulting list: 3

## 10.5 State of conversation history before and after updating

Before:

```python
chat_history = []
```

After:

```python
chat_history = [
    HumanMessage(
        content="What is machine learning?"
    ),
    AIMessage(
        content="Machine learning is a subset of artificial intelligence."
    )
]
```

Now the conversation history contains two elements.

```python
print(len(chat_history))
```

Output:

```text
2
```

You can also access individual messages.

```python
print(chat_history[0].content)
```

Output:

```text
What is machine learning?
```

And:

```python
print(chat_history[1].content)
```

Output:

```text
Machine learning is a subset of artificial intelligence.
```

## 10.6 Alternative implementation using `.append()`

You could also write the same logic using two separate `.append()` statements.

```python
human_message = HumanMessage(content=q1)

ai_message = AIMessage(content=a1)

chat_history.append(human_message)

chat_history.append(ai_message)
```

This produces the same conversation history as your original `.extend()` implementation.

The original code is simply more concise.

---

# Part 11 — Asking the follow-up question

```python
# Follow-up question
q2 = "How is it different from traditional programming?"

a2 = conversational_rag.invoke({
    "input": q2,
    "chat_history": chat_history
})

print(f"\nQ2: {q2}")
print(f"A2: {a2}")
```

## 11.1 Creating the second question

```python
q2 = "How is it different from traditional programming?"
```

This question is different from the first question.

Notice the word **"it"**.

What does "it" refer to?

It refers to machine learning, which was discussed in the previous conversation.

Without conversation history, the LLM may not understand exactly what "it" represents.

This is the reason conversational RAG is useful.

## 11.2 Invoking the chain with conversation history

```python
a2 = conversational_rag.invoke({
    "input": q2,
    "chat_history": chat_history
})
```

This time, the `chat_history` list is no longer empty.

The complete input dictionary looks something like this:

```python
{
    "input": "How is it different from traditional programming?",

    "chat_history": [
        HumanMessage(
            content="What is machine learning?"
        ),
        AIMessage(
            content="Machine learning is a subset of AI."
        )
    ]
}
```

The conversational RAG chain receives both the current question and previous conversation.

## 11.3 Understanding how the complete prompt is constructed

After retrieval and context formatting, the `conversational_prompt` combines three types of information:

- System instructions.
- Previous conversation messages.
- Current question and newly retrieved context.

**Complete prompt sent to the LLM**

Illustrative formatted messages for the second question

**System message**

You are a helpful AI assistant. Use the provided context to answer questions.

*Inserted from chat_history*

**Human message**

What is machine learning?

**AI message**

Machine learning is a subset of AI that allows computers to learn from data.

**Current human message**

**Context:** Retrieved information about traditional programming and related concepts.

**Question:** How is it different from traditional programming?

↓

**LLM-generated answer**

Machine learning differs from traditional programming because it learns patterns from data instead of relying entirely on explicitly programmed rules.

By receiving the previous question and answer, the LLM can understand that the user is referring to machine learning.

## 11.4 Printing the follow-up answer

```python
print(f"\nQ2: {q2}")
print(f"A2: {a2}")
```

These statements display the second question and its corresponding answer.

An example output could be:

```text
Q2: How is it different from traditional programming?

A2: In traditional programming, developers explicitly
define rules and instructions. In machine learning,
the system learns patterns from data and uses those
patterns to make predictions or decisions.
```

---

# Part 12 — Two important limitations in your conversational RAG code

Your code demonstrates the fundamentals of conversational RAG correctly. However, there are two important concepts that you should understand before developing more advanced RAG applications.

## 12.1 The second conversation is not saved

You saved the first conversation using:

```python
chat_history.extend([
    HumanMessage(content=q1),
    AIMessage(content=a1)
])
```

However, after generating the second answer, you did not update the conversation history again.

Therefore, the history still contains only the first question and first answer.

If you want to continue the conversation with a third question, you should also save the second conversation.

```python
chat_history.extend([
    HumanMessage(content=q2),
    AIMessage(content=a2)
])
```

Now your conversation history contains four message objects.

**Growth of conversation history**

```text
Before first question
[ ] Empty list
len(chat_history) = 0

After first history update
[HumanMessage (q1)] [AIMessage (a1)]
len(chat_history) = 2

After second history update
[HumanMessage (q1)] [AIMessage (a1)]
[HumanMessage (q2)] [AIMessage (a2)]
len(chat_history) = 4
```

## 12.2 The retriever does not use conversation history

Look carefully at this line again:

```python
context=lambda x: format_docs(retriever.invoke(x["input"]))
```

You are only passing:

```python
x["input"]
```

To the retriever.

You are not passing:

```python
x["chat_history"]
```

This means that the retriever searches the FAISS vector store using only the current question.

For the first question, this works well conceptually.

```python
retriever.invoke("What is machine learning?")
```

But for the second question:

```python
retriever.invoke(
    "How is it different from traditional programming?"
)
```

The retriever does not explicitly know what "it" means.

The LLM receives the conversation history, but the retriever does not.

### Current conversational RAG architecture

```text
Current question                         Chat history
"How is it different?"                  Previous messages
         |                                      |
         v                                      |
    FAISS retriever                             |
    Current question only                       |
         |                                      |
         +------------------+-------------------+
                            |
                            v
                  Conversational prompt  <-- Current question
                  Question + Context + History
                            |
                            v
                           LLM
```

This can result in irrelevant or incomplete document retrieval, even though the LLM understands the conversation.

### Improved architecture — History-aware retrieval

In more advanced conversational RAG systems, an LLM can first rewrite the follow-up question using the conversation history.

Original question:

```text
How is it different from traditional programming?
```

Rewritten standalone question:

```text
How is machine learning different from traditional programming?
```

Now the retriever can search using a more meaningful question.

```text
Current question            Chat history
       |                         |
       +------------+------------+
                    |
                    v
           LLM — Question rewriting
                    |
                    v
             Standalone question
 How is machine learning different
 from traditional programming?
                    |
                    v
              FAISS retriever
                    |
                    v
        Retrieved relevant documents
                    |
                    v
       Answer generation with context
```

This technique is known as **query rewriting** or **history-aware retrieval**.

It is an important concept when progressing from basic RAG towards advanced and agentic RAG systems.

---

# Part 13 — Python and LangChain concepts covered

## Python concepts

| Concept | Code example | Purpose |
|---|---|---|
| Function definition | `def create_conversational_rag():` | Defines a reusable function |
| Return statement | `return (...)` | Returns an object or value |
| Docstring | `"""Create a conversational RAG chain"""` | Documents the function |
| Lambda function | `lambda x: ...` | Creates a small anonymous function |
| Dictionary | `{"input": q1}` | Stores key-value pairs |
| Dictionary indexing | `x["input"]` | Retrieves a dictionary value |
| List | `chat_history = []` | Stores multiple elements |
| List indexing | `chat_history[0]` | Accesses an individual element |
| List method | `.extend()` | Adds multiple elements |
| For loop | `for question in test_questions:` | Iterates over elements |
| Type hint | `question: str` | Indicates the expected data type |
| F-string | `f"Answer: {answer}"` | Inserts values into strings |
| String multiplication | `"=" * 80` | Repeats a string |
| String concatenation | `"\n" + "=" * 80` | Joins strings |
| Object creation | `HumanMessage(content=q1)` | Creates a class instance |
| Attribute access | `chunk.content` | Accesses an object's attribute |

## LangChain concepts

| Component | Responsibility |
|---|---|
| `ChatPromptTemplate` | Creates structured prompt templates |
| `from_messages()` | Constructs prompts from different message roles |
| `placeholder` | Inserts previous conversation messages |
| `RunnablePassthrough()` | Preserves the original input |
| `RunnablePassthrough.assign()` | Adds fields while preserving the input dictionary |
| `RunnableParallel` | Executes multiple branches with the same input |
| `retriever` | Retrieves relevant documents |
| `format_docs()` | Converts retrieved documents into formatted text |
| `llm` | Generates an answer |
| `StrOutputParser()` | Extracts textual content |
| `.invoke()` | Executes the chain and returns a complete result |
| `.stream()` | Produces output incrementally |
| `HumanMessage` | Represents the user's message |
| `AIMessage` | Represents the AI's message |
| LCEL pipe operator `\|` | Connects runnable components |

---

# Part 14 — Final mental model

The most important thing to understand from your entire code is how data moves between different components.

**Simple RAG**

```text
Question → Retrieval → Prompt → LLM → Answer

Independent question and answer
```

**Conversational RAG**

```text
Question → Retrieval      Chat history
   |           |               ^ |
   |           |               | |
   +-----------+---------------|-+
               |               |
               v               |
          Prompt + LLM         |
               |               | Manual update
               v               |
             Answer -----------+
```

**Streaming RAG**

```text
                                     → Chunk 1
Question → Retrieval → Prompt → LLM  → Chunk 2
                                     → Chunk 3

Incremental answer generation
```

**The key takeaway is that your conversational RAG implementation introduces conversation awareness at the prompt level, while your streaming RAG implementation introduces incremental output generation.**

Both implementations build upon the same fundamental RAG architecture: retrieving relevant information, preparing a prompt and generating a response using an LLM.

The next important concept for advancing your conversational RAG knowledge is **history-aware retrieval and query rewriting**, because conversation-aware answer generation and conversation-aware document retrieval are two different capabilities.

All example documents, answers and streaming chunks in this explanation are illustrative. I have explained the supplied code without executing its LLM or FAISS calls.
