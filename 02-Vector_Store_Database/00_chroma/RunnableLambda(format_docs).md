# How does `format_docs` automatically become `RunnableLambda(format_docs)`?

This happens because **LCEL automatically converts a normal Python function into a `RunnableLambda` object when it is used in a runnable pipeline.**

Consider your original function:

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

At this stage, `format_docs` is an ordinary Python function. It is not a LangChain runnable.

However, when you write:

```python
retriever | format_docs
```

LangChain automatically wraps the `format_docs` function inside `RunnableLambda`.

Conceptually, your code becomes:

```python
retriever | RunnableLambda(format_docs)
```

Both approaches are equivalent in this context.

## 1. What happens internally?

The pipe operator `|` in LCEL is implemented using Python's special method `__or__()`.

When you write:

```python
retriever | format_docs
```

Python calls something equivalent to:

```python
retriever.__or__(format_docs)
```

LangChain internally uses a function called `coerce_to_runnable()` to convert compatible objects into runnables.

A simplified representation of this internal logic is:

```python
def coerce_to_runnable(thing):

    if isinstance(thing, Runnable):
        return thing

    elif callable(thing):
        return RunnableLambda(thing)

    elif isinstance(thing, dict):
        return RunnableParallel(thing)
```

This is simplified code for understanding, not the complete LangChain source code.

| Input type | LangChain's behavior |
|---|---|
| Existing Runnable object | Keeps it unchanged. |
| Normal Python function | Wraps it inside `RunnableLambda`. |
| Dictionary | Converts it into `RunnableParallel`. |

Since `format_docs` is a callable Python function, LangChain wraps it inside `RunnableLambda`.

## 2. Example 1 — Automatic conversion

Execute the following code in your Jupyter Notebook:

```python
from langchain_core.runnables import RunnableLambda

def double(x):
    return x * 2

def square(x):
    return x ** 2

chain = RunnableLambda(double) | square

print(chain)
```

**Expected output:**

```text
RunnableLambda(double)
| RunnableLambda(square)
```

Notice that we did not explicitly wrap `square` inside `RunnableLambda`.

LangChain automatically performed this conversion.

```python
chain.invoke(5)
```

**Output:**

```text
100
```

### Execution mental diagram

```text
             Input (5)
                 |
                 v
       RunnableLambda(double)
            5 * 2 = 10
                 |
                 v
       RunnableLambda(square)
           10 ** 2 = 100
                 |
                 v
                100
```

## 3. Example 2 — Manual conversion

We can also explicitly convert both functions into runnable objects.

```python
chain = (
    RunnableLambda(double)
    | RunnableLambda(square)
)

print(chain.invoke(5))
```

**Output:**

```text
100
```

Both implementations produce the same result.

| Automatic conversion | Manual conversion |
|---|---|
| `RunnableLambda(double) \| square` | `RunnableLambda(double) \| RunnableLambda(square)` |
| LangChain wraps the second function automatically. | We explicitly wrap the second function. |

## 4. Example 3 — Using your `format_docs` function

You can verify the automatic conversion directly using your notebook code.

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

First, check the type of the function:

```python
print(type(format_docs))
```

**Output:**

```text
<class 'function'>
```

Now create a chain:

```python
retrieval_chain = retriever | format_docs

print(retrieval_chain)
```

**Expected output (simplified):**

```text
VectorStoreRetriever(...)
| RunnableLambda(format_docs)
```

You can also inspect the individual components:

```python
print(type(retrieval_chain.steps[0]))
print(type(retrieval_chain.steps[1]))
```

**Expected output:**

```text
<class 'langchain_core.vectorstores.base.VectorStoreRetriever'>
<class 'langchain_core.runnables.base.RunnableLambda'>
```

Notice that the second component is now a `RunnableLambda` object.

However, the original `format_docs` function remains a normal Python function. LangChain creates a wrapper around it rather than modifying the original function.

## 5. Understanding the automatic conversion in your complete LCEL chain

Your original code:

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

Conceptually, LangChain converts it into:

```python
rag_chain_lcel = (
    RunnableParallel(
        context=retriever | RunnableLambda(format_docs),
        question=RunnablePassthrough()
    )
    | custom_prompt
    | llm
    | StrOutputParser()
)
```

Notice that LangChain performs two automatic conversions:

- `format_docs` is wrapped inside `RunnableLambda`.
- The dictionary containing `context` and `question` is converted into `RunnableParallel`.

## 6. Simple mental diagram — Automatic conversion

```text
        retriever | format_docs
                   |
                   v
         Python __or__() method
                   |
                   v
          coerce_to_runnable()
                   |
                   v
       Is format_docs a Runnable?
                   |
                  No
                   |
                   v
       Is format_docs callable?
                   |
                  Yes
                   |
                   v
       RunnableLambda(format_docs)
                   |
                   v
 retriever | RunnableLambda(format_docs)
                   |
                   v
            RunnableSequence
```

## 7. Execution flow — When you invoke the chain

```python
response = rag_chain_lcel.invoke("What is Deep Learning")
```

```text
           User Question
      "What is Deep Learning"
                  |
                  v
              Retriever
                  |
                  v
         List of Document Objects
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
       Combine document contents
                  |
                  v
         Returns a single string
                  |
                  v
      Assigned to the "context" key
```

**The most important concept to remember:**

The automatic wrapping happens during **chain creation**, whereas the actual execution of `format_docs()` happens during **chain invocation**.

This automatic conversion is one of the powerful features of LCEL: it allows us to integrate ordinary Python functions into LangChain pipelines without manually converting every function into a runnable object.