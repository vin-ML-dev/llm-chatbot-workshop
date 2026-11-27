# 📘 Build Your Own AI Chatbot — Theory



---

## 1. What are we building?

We take an AI model that already understands English and **teach it our college's FAQ**. Then we **put it online** so anyone can ask it questions.

<img src="images/big_picture.svg" alt="Big picture: data and pretrained model, fine-tune, Hugging Face, deploy, users" width="100%">

---

## 2. What is an LLM?

> **LLM = Large Language Model.**
> It is an AI program trained on a huge amount of text (books, websites, articles).
> It learns how words usually follow each other, so it can **understand questions and write answers**.
> ChatGPT, Claude, Gemini, Llama and Qwen are all LLMs.

**What does it actually do?** Just one thing: **it predicts the next word**, again and again, until the answer is complete.

<img src="images/next_token_prediction.svg" alt="An LLM predicts the next token" width="100%">

*(The percentages are only an example.)*

It's like your phone keyboard's word suggestions, but trained on a huge amount of text.

| Word | Meaning |
|---|---|
| **Token** | A piece of a word. Models read and write tokens, not letters. |
| **Parameters (weights)** | The numbers inside the model that store what it learned. Our model has hundreds of millions of them. |

---

## 3. Pretrained model + fine-tuning

> **What is fine-tuning?**
> Taking a model that is already trained and **training it a little more on our own examples**.
> The model keeps everything it already knows and **adds our knowledge and style** on top.
> It takes minutes, not months, because most of the learning was already done.

<img src="images/training_stages.svg" alt="Three stages: pre-training, instruction tuning, fine-tuning" width="100%">

- A **pretrained** model has already learned language. We don't build one from scratch; that costs millions.
- We start from an **Instruct** model (here **Qwen2.5-Instruct**), which already knows how to chat.
- **Fine-tuning** = a short extra training on **our own examples**.

**Example:** we hire a smart graduate (pretrained model) and give them a short training on our college's rules (fine-tuning).

---

## 4. Three ways to give an AI our college's information

| Method | How | Example |
|---|---|---|
| **Prompting** | Paste the information into every question | Giving someone a cheat-sheet |
| **RAG** | The app searches our documents and adds the right part to the question | Open-book exam |
| **Fine-tuning** ← *today* | Train the model on our examples, which changes its weights | Studying before the exam |

> In real products, facts that change often (like fees) usually come from **RAG**. **Fine-tuning** is best for teaching **behaviour and style**. Today we fine-tune because it shows how a model actually learns.

---

## 5. Our training data

A JSON list of **question → answer** pairs:

```json
{"question": "What is the fee for B.Tech?",
 "answer": "The B.Tech tuition fee is Rs 1,20,000 per year."}
```

Our 200 examples teach the bot four behaviours:

| Behaviour | Example |
|---|---|
| ✅ **Answer** college questions, each fact written 3–4 ways | *"fees?"*, *"btech fees"*, *"How much is B.Tech?"* |
| 🧮 **Apply** a fact | *"I got 82%, do I get a scholarship?"* → *"Yes, 25%"* |
| 🤷 Say **"I do not know"** when there is no data | *"Is there a swimming pool?"* |
| 🚫 **Refuse** off-topic questions | *"Tell me a joke"* |

The model learns **only what is in the data**. Good data = good chatbot.

---

## 6. How training works

<img src="images/training_loop.svg" alt="Training loop: show question, model guesses, measure loss, adjust weights" width="100%">

> **What is SFT (Supervised Fine-Tuning)?**
> Fine-tuning where we give the model **questions together with the correct answers**.
> The model compares its own answer with the correct one and corrects itself.
> "Supervised" = learning with an answer key, like a student practising with a teacher.

| Term | Meaning |
|---|---|
| **Loss** | How wrong the model is. Should go **down**. |
| **Epoch** | One pass through all the training data |
| **Batch size** | How many examples the model sees before each update |
| **Learning rate** | How big each adjustment is |

**Too little or too much training:**

| | Underfitting | Good fit ✅ | Overfitting |
|---|---|---|---|
| Like a student who… | didn't study enough | understood the topic | memorised the guide word by word |
| Result | wrong facts, made-up answers | right answers, even for new wordings | fails when the question is worded differently |
| Fix | more epochs | keep it | fewer epochs |

> ⚠️ **Hallucination** = the model confidently says something false. Small models do this, so always check important answers.

---

## 7. LoRA: train less, get the same result

> **What is LoRA (Low-Rank Adaptation)?**
> A shortcut for fine-tuning. Instead of changing **all** of the model's weights, it **freezes** them
> and trains a **tiny add-on** (two small matrices) next to them.
> Result: almost the same quality, but it needs **far less GPU memory** and trains **much faster**.

Updating all the weights would need a big, expensive GPU. With LoRA, a free Colab GPU is enough.

<img src="images/lora_concept.svg" alt="LoRA: frozen weight matrix W plus small trainable matrices B and A" width="100%">

**The numbers in the picture:**

| Number | Where it comes from |
|---|---|
| **1536** | The model's **hidden size**: each token is stored inside the model as a list of 1536 numbers (Qwen2.5-1.5B). The 0.5B model uses **896**. |
| **1536 × 1536 = 2,359,296** | Size of one big weight matrix **W**, which stays **frozen** |
| **16** | The **rank (r)**: the size of the small "squeeze" in the middle. We chose 16 (`r=16` in the notebook). |
| **1536 × 16 = 24,576** | Size of **B** (tall and thin) |
| **16 × 1536 = 24,576** | Size of **A** (short and wide) |
| **24,576 + 24,576 = 49,152** | Total numbers LoRA **trains** for this layer |
| **49,152 ÷ 2,359,296 ≈ 2%** | Share of this layer that is trained |
| **~1–2% overall** | The same idea applied to every layer of the model |

**Example:** instead of rewriting a 1,000-page textbook, you add **sticky notes** to the important pages.

- We train only about **1–2%** of the parameters.
- The trained add-on (**adapter**) is just a few MB. We **merge** it into the model before deployment.

### What are A and B?

**W** is one of the model's big weight matrices (e.g. 1536 × 1536 ≈ 2.4 million numbers). LoRA **freezes** W and adds two small matrices:

| | Shape | What it does |
|---|---|---|
| **A** | r × 1536 | **Squeezes** the input down to just *r* numbers (keeps the most important information) |
| **B** | 1536 × r | **Expands** them back to full size, as the change to add to W's output |

**B × A** has the same shape as W, so the model uses **W + B×A** = original knowledge + our small change.
At the start B is all zeros, so the model begins exactly like the original. Training fills in A and B.

### What is rank (r)?

**Rank** = the size of the "squeeze" in the middle: how many numbers the information passes through. It decides **how much the adapter can learn**.

| r | Numbers trained (one 1536 × 1536 layer) | Effect |
|---|---|---|
| 4 | 12,288 | Very small, simple changes only |
| **16** (ours) | **49,152** | Good balance for small tasks |
| 64 | 196,608 | Learns more, but slower and needs more memory |

*Compare with the 2.4 million numbers in W.*

**Example:** A turns a textbook chapter into **r key points**, and B turns them back into **notes for the full page**. More key points (higher rank) = more detail, but bigger notes.
A small task like our FAQ needs only a small change, so a few key points are enough.

---

## 8. Deployment: putting the model online

> **What is deployment?**
> Putting the trained model on a server so **other people and apps can use it** over the internet.
> They send a question, the server runs the model, and sends back the answer.
> Without deployment, the model only works inside our notebook.

<img src="images/deployment_flow.svg" alt="Deployment: user sends question to API server, which uses the model downloaded from Hugging Face" width="100%">

| Term | Meaning |
|---|---|
| **Hugging Face Hub** | "GitHub for AI models": we upload our model there |
| **API** | A way for programs to talk to each other. We send JSON and get JSON back. |
| **Flask** | A Python library that turns our code into a web API |
| **Docker** | Packs code + libraries into one container that runs the same everywhere |
| **RunPod Serverless** | Rents a cloud GPU only while it's answering, so you pay only for use. The first request is slow (**cold start**). |

---
## 🚀 How we can make it better

* Add more data
* Add "I do not know" examples
* Add more off-topic examples
* Use a bigger model
* Use RAG
* Keep testing

---

## ✅ Remember these 3 things

1. An **LLM predicts the next token**. Fine-tuning changes **what it predicts** by training on our examples.
2. **The data decides the behaviour**: answers, "I do not know" and refusals all have to be in the training data.
3. **LoRA** makes fine-tuning cheap, and the **Hugging Face Hub** makes deployment easy.
