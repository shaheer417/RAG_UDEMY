# Understanding Lambda Functions in Python — Beginner Friendly

## 1. What is a lambda function?

A **lambda function** is a small Python function that is defined without using the `def` keyword.

It is commonly used when we need a simple function that performs a single operation.

Before understanding lambda functions, let's look at a normal Python function.

### Normal Python function

```python
def double(x):
    return x * 2

print(double(5))
```

**Output:**

```text
10
```

### Same function using lambda

```python
double = lambda x: x * 2

print(double(5))
```

**Output:**

```text
10
```

Both functions perform exactly the same operation.

---

## 2. Syntax of a lambda function

```python
lambda arguments: expression
```

Consider:

```python
lambda x: x * 2
```

```text
       lambda       x       :       x * 2
          |         |                 |
          v         v                 v
       Keyword   Parameter        Expression
          |         |                 |
          v         v                 v
       Defines    Receives          Returns
       function    input             result
```

| Component | Explanation |
|---|---|
| `lambda` | Keyword used to define a lambda function. |
| `x` | Parameter that receives the input value. |
| `:` | Separates the parameters from the expression. |
| `x * 2` | Expression that performs an operation and automatically returns the result. |

**Important:** In a lambda function, we do not need to write the `return` keyword.

---

## 3. Example 1 — Adding a number

### Normal function

```python
def add_ten(x):
    return x + 10

print(add_ten(5))
```

### Lambda function

```python
add_ten = lambda x: x + 10

print(add_ten(5))
```

**Output:**

```text
15
```

Here, `x` receives the value `5`, and the expression `x + 10` returns `15`.

---

## 4. Example 2 — Multiple parameters

### Normal function

```python
def add(a, b):
    return a + b

print(add(10, 20))
```

### Lambda function

```python
add = lambda a, b: a + b

print(add(10, 20))
```

**Output:**

```text
30
```

A lambda function can receive multiple arguments, but its body contains only one expression.

---

## 5. Example 3 — Working with strings

```python
uppercase = lambda x: x.upper()

print(uppercase("python"))
```

**Output:**

```text
PYTHON
```

Here, `x` receives the string `"python"`, and `x.upper()` converts it into uppercase.

The equivalent normal Python function is:

```python
def uppercase(x):
    return x.upper()
```

---

## 6. Example 4 — Working with a list

```python
first_item = lambda x: x[0]

numbers = [10, 20, 30, 40]

print(first_item(numbers))
```

**Output:**

```text
10
```

Here, `x` receives the entire list, and `x[0]` returns the first element of the list.

### Mental diagram

```text
       [10, 20, 30, 40]
                |
                v
       lambda x: x[0]
                |
                v
       x = [10, 20, 30, 40]
                |
                v
              x[0]
                |
                v
               10
```

---

## 7. Example 5 — Working with a dictionary

This example is particularly important for understanding your RAG code.

```python
student = {
    "name": "Ali",
    "age": 25,
    "course": "Python"
}

get_name = lambda x: x["name"]

print(get_name(student))
```

**Output:**

```text
Ali
```

Here, `x` receives the entire dictionary, and `x["name"]` retrieves the value associated with the `name` key.

### Equivalent normal Python function

```python
def get_name(x):
    return x["name"]

print(get_name(student))
```

**Output:**

```text
Ali
```

---

## 8. Example 6 — Understanding your original RAG code

Now let's understand your original lambda function:

```python
lambda x: x['input']
```

Suppose we have the following dictionary:

```python
data = {
    "input": "What is Deep Learning?"
}
```

We create a lambda function:

```python
extract_input = lambda x: x["input"]
```

Now we execute the function:

```python
result = extract_input(data)

print(result)
```

**Output:**

```text
What is Deep Learning?
```

### Step-by-step execution

| Step | Operation |
|---|---|
| 1 | Pass the `data` dictionary to the lambda function. |
| 2 | The parameter `x` receives the entire dictionary. |
| 3 | `x["input"]` accesses the value associated with the `input` key. |
| 4 | The lambda function automatically returns that value. |

### Mental diagram

```text
          Input Dictionary
 {
     "input": "What is Deep Learning?"
 }
                  |
                  v
       lambda x: x["input"]
                  |
                  v
       x receives the dictionary
                  |
                  v
             x["input"]
                  |
                  v
       "What is Deep Learning?"
```

### Equivalent normal Python function

```python
def extract_input(x):
    return x["input"]
```

Both implementations perform exactly the same operation.

---

## 9. Example 7 — Lambda function in your RAG chain

Remember the following part of your previous RAG chain output:

```python
RunnableLambda(lambda x: x['input'])
| VectorStoreRetriever(...)
```

We can manually implement similar logic:

```python
from langchain_core.runnables import RunnableLambda

extract_input = RunnableLambda(lambda x: x["input"])

result = extract_input.invoke({
    "input": "What is Deep Learning?"
})

print(result)
```

**Output:**

```text
What is Deep Learning?
```

The purpose of the lambda function here is simply to extract the user's question from the dictionary before passing it to the retriever.

```text
           Input Dictionary
 {
     "input": "What is Deep Learning?"
 }
                  |
                  v
 RunnableLambda(lambda x: x["input"])
                  |
                  v
       "What is Deep Learning?"
                  |
                  v
          VectorStoreRetriever
                  |
                  v
          ChromaDB Vector Store
                  |
                  v
           Similarity Search
                  |
                  v
            Relevant Chunks
```

---

## 10. Difference between normal functions and lambda functions

| Normal function (`def`) | Lambda function (`lambda`) |
|---|---|
| Uses the `def` keyword. | Uses the `lambda` keyword. |
| Usually has a function name. | Can be defined without a function name. |
| Can contain multiple statements. | Contains a single expression. |
| Uses `return` to return a value explicitly. | Automatically returns the expression's result. |
| Suitable for simple and complex logic. | Suitable for short and simple operations. |

## 11. Practice examples

Try to predict the output before revealing the answer.

### Practice 1

```python
multiply = lambda x: x * 3
print(multiply(5))
```

**Output**

```text
15
```

The parameter x receives 5, and 5 × 3 returns 15.

### Practice 2

```python
calculate = lambda a, b: a - b
print(calculate(20, 8))
```

**Output**

```text
12
```

The parameters a and b receive 20 and 8.

### Practice 3

```python
get_last = lambda x: x[-1]
print(get_last([10, 20, 30]))
```

**Output**

```text
30
```

The index -1 retrieves the last element of the list.

### Practice 4

```python
data = {"name": "Ali", "age": 25}
get_age = lambda x: x["age"]
print(get_age(data))
```

**Output**

```text
25
```

The lambda function retrieves the value associated with the age key.

### Practice 5

```python
data = {"input": "Learn RAG", "k": 3}
extract = lambda x: x["input"]
print(extract(data))
```

**Output**

```text
Learn RAG
```

The lambda function extracts only the value of the input key.

---

## 12. The most important concept to remember

Whenever you see a lambda function and find it confusing, simply convert it into a normal Python function in your mind.

```python
lambda x: x['input']
```

Think of it as:

```python
def extract_input(x):
    return x['input']
```

**A lambda function is simply a shorter way of defining a function that performs a single expression and automatically returns its result.**