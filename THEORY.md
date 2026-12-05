# Build Your Own AI Chatbot — Beginner's Guide

You do not need to know AI or advanced maths to understand this lesson.

## 1. What are we building?

We are building a chatbot that answers questions about our college, such as:

- What courses are available?
- How much are the fees?
- How can I apply for admission?

We will start with an AI model that already knows how to respond to questions. An **AI model** is a computer program that learns patterns from examples.

Our project has four steps:

1. Collect college questions and correct answers.
2. Use these examples to give the model extra training.
3. Test its answers.
4. Put the chatbot online so others can use it.

**FAQ** means **Frequently Asked Questions**: questions people ask often.

![Collect examples, train the model, test it, and put the chatbot online.](images/project_steps.png)

## 2. What is an LLM?

**LLM** stands for **Large Language Model**. It is an AI model trained on a large amount of text. It can respond to questions and write text.

An LLM builds an answer one small piece of text at a time. It chooses what is likely to come next, using the question and the text so far.

Think of your phone keyboard suggesting the next word. An LLM does something similar, but can produce much longer responses.

![An LLM adds text to a sentence by predicting what comes next.](images/llm_text.png)

Two words you may see in the notebook:

| Word | Simple meaning |
|---|---|
| **Token** | A small piece of text, such as a word, part of a word, or punctuation. |
| **Weights** | The model's internal settings, which are adjusted during training. |

A chatbot can give a convincing answer that is still wrong.

## 3. What is fine-tuning?

**Fine-tuning** means giving an already trained AI model extra training using our own examples.

For our chatbot, the examples are college questions and their correct answers.

Think of a new college receptionist. They already know how to speak with people, but need practice answering questions about the college.

![An existing model gets extra training using college question-and-answer examples.](images/fine_tuning.png)

| Term | Simple meaning |
|---|---|
| **Pretrained model** | A model that has already learned from a large amount of data. |
| **Instruct model** | A model given extra training to follow instructions and answer questions. |
| **Fine-tuning** | Further training using examples for our task. |

In this project, we start with a **Qwen2.5-Instruct** model. We do not train a new model from the beginning.

Fine-tuning helps shape its answers, but does not guarantee that it remembers every fact correctly.

## 4. Three ways to give an AI our college's information

![Prompting gives information in the message; RAG finds information in documents; fine-tuning trains with examples.](images/three_methods.png)

### Prompting: give information in the message

A **prompt** is the message or instruction we give an AI.

**Prompting** means giving the AI instructions and any information it needs in that message.

**Example:** “Our library opens at 9 a.m. Use this information to answer: When does the library open?”

### RAG: find information before answering

**RAG** stands for **Retrieval-Augmented Generation**.

It means the app finds useful information in our documents and gives it to the AI to help answer the question.

**Example:** A student asks about library hours. The app finds the library timetable and gives that information to the AI.

### Fine-tuning: learn from examples

**Fine-tuning** means giving the model extra training using example questions and answers.

**Example:** We train it with examples of how our college chatbot should answer students.

| Method | Easy way to remember it |
|---|---|
| **Prompting** | Give information in the message. |
| **RAG** | Look up information before answering. |
| **Fine-tuning** | Practise with examples during training. |

This project uses **fine-tuning**. For information that changes often, such as fees or dates, RAG can help the chatbot use updated documents.

## 5. What is training data?

**Training data** is the collection of examples we use to teach the model.

For our chatbot, each example has a question and a correct answer:

> **Question:** When does the library open?  
> **Answer:** The library opens at 9 a.m.

*The library hours here are made-up examples. Use verified college information in your actual data.*

![Two differently worded questions paired with the same correct example answer.](images/training_data.png)

We can save these examples in **JSON**, a text format that keeps information organised:

```json
[
  {
    "question": "When does the library open?",
    "answer": "The library opens at 9 a.m."
  }
]
```

Our examples should show the chatbot how to:

| Situation | What we want it to do |
|---|---|
| A question about a known college fact | Give the correct answer. |
| The same question written differently | Recognise it and answer correctly. |
| A question we have no information about | Say “I do not have that information.” |
| A question unrelated to college | Politely explain that it answers college questions. |

Clear, correct examples help the model learn. Wrong or confusing examples can teach it the wrong thing. The model also brings knowledge from its earlier training.

## 6. How does training work?

Training is repeated practice:

1. Give the model a training example.
2. Check how well its predictions match the provided answer.
3. Make small changes to improve its predictions.
4. Repeat with more examples.

**SFT** stands for **Supervised Fine-Tuning**. It means fine-tuning with examples that include the answers we want the model to learn from.

Think of a student practising with questions and an answer key.

![Training repeats: use an example, check predictions, make small changes, and try another example.](images/training_cycle.png)

### Words you may see during training

| Term | Simple meaning |
|---|---|
| **Loss** | A score showing how far the model's predictions are from the training answers. Lower usually means a closer match. |
| **Epoch** | One complete round through the training examples. |
| **Batch size** | How many examples the model processes together in a training step. |
| **Learning rate** | A setting that controls the size of each training adjustment. |

You do not need to calculate these values to follow the lesson.

### How do we know it has learned?

Test the chatbot with questions that were **not used during training**. Also try familiar questions written in different ways.

- **Underfitting:** The model has not learned the patterns well enough.
- **Overfitting:** The model does well on its practice examples but struggles with new ones.

A lower training loss alone does not prove that the chatbot gives better answers. We need to check its responses too.

**Hallucination** means an AI gives an incorrect or made-up answer as though it were true. Check important answers against official college information.

## 7. What is LoRA?

**LoRA** stands for **Low-Rank Adaptation**. It is a way to fine-tune a model by training small added parts while keeping the original model's settings unchanged.

These added parts are called an **adapter**.

![LoRA: the original model stays unchanged, while a small add-on learns during training. Both work together when answering.](images/lora_simple.svg)

Think of a textbook with sticky notes. The textbook stays the same, while you add notes alongside it.

## 8. What is deployment?

**Deployment** means making our chatbot available for people to use, such as through a website.

When someone uses the chatbot:

1. They type a question.
2. A computer running our model receives it.
3. The model produces an answer.
4. The answer appears on their screen.

A **server** is a computer that receives requests and sends back responses.

![A student sends a question to a server running the model and receives an answer.](images/deployment.png)

### Tools used in this project

| Tool or term | Simple meaning |
|---|---|
| **Hugging Face Hub** | A place online where we can store and share AI models. |
| **API** | A way for programs to send information to each other. Our app uses it to send questions and receive answers. |
| **Flask** | A Python tool for building the part of our app that receives questions and returns answers. |
| **Docker** | A tool that packages our app with the software it needs to run. |
| **GPU** | A computer chip that can help run AI training and models faster. |
| **RunPod Serverless** | A service that runs our model on cloud computers without us managing the computers ourselves. |
| **Cold start** | The delay while the service gets ready to handle a request. |

## 9. How can we improve the chatbot?

![Improve accuracy, add useful examples, teach honest answers, and test with new questions.](images/improve_chatbot.png)

- Correct mistakes in the training examples.
- Add examples of questions students actually ask.
- Include different ways of asking the same question.
- Teach it to say when it does not know an answer.
- Test it with new questions after each change.
- Use updated documents with RAG when answers depend on changing information.

## 10. Remember these three things

![Remember fine-tuning, LoRA, and the importance of examples and testing.](images/remember.png)

1. **Fine-tuning is extra practice:** we train an existing model using our examples.
2. **LoRA trains small added parts:** the original model's settings stay unchanged during training.
3. **Good examples and testing matter:** a chatbot can sound correct and still make mistakes.
