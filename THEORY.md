# 📘 Build Your Own AI Chatbot — Theory Guide

*Written for students meeting AI for the first time. Every idea has an everyday analogy and a picture.*

> **Teaching tip:** open this file on GitHub (or in VS Code with a Mermaid extension) and project it. The diagrams render on their own.

---

## 0. The big picture: what are we building today?

We will take an AI model that already knows English, **teach it facts about our college**, and **put it on the internet** so anyone can ask it questions.

```mermaid
flowchart LR
    A["📄 Our FAQ data<br/>(questions + answers)"] --> C
    B["🧠 Pretrained LLM<br/>(knows English, not our college)"] --> C
    C["🔧 Fine-tuning with LoRA"] --> D["🎓 Our college chatbot"]
    D --> E["☁️ Upload to Hugging Face"]
    E --> F["🚀 Deploy (RunPod / Docker)"]
    F --> G["💬 Anyone can ask questions"]
```

By the end of the hour, a student can type *"What is the B.Tech fee?"* and our own model answers *"Rs 1,20,000 per year."*

---

## 1. AI, Machine Learning, Deep Learning, LLMs: how they fit together

Think of **Russian nesting dolls**: each one sits inside the bigger one.

```text
┌───────────────────────────────────────────────────────────┐
│  ARTIFICIAL INTELLIGENCE (AI)                             │
│  Any machine that does "smart" tasks                      │
│   ┌────────────────────────────────────────────────────┐  │
│   │  MACHINE LEARNING (ML)                             │  │
│   │  Machines that LEARN from examples (data)          │  │
│   │   ┌─────────────────────────────────────────────┐  │  │
│   │   │  DEEP LEARNING                              │  │  │
│   │   │  ML with big "neural networks"              │  │  │
│   │   │   ┌──────────────────────────────────────┐  │  │  │
│   │   │   │  LARGE LANGUAGE MODELS (LLMs)        │  │  │  │
│   │   │   │  Deep learning for text: ChatGPT,    │  │  │  │
│   │   │   │  Claude, Llama, Qwen...              │  │  │  │
│   │   │   └──────────────────────────────────────┘  │  │  │
│   │   └─────────────────────────────────────────────┘  │  │
│   └────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────┘
```

### Normal programming vs Machine Learning

```mermaid
flowchart LR
    subgraph Traditional["👨‍💻 Traditional programming"]
        direction LR
        R1["Rules<br/>(we write them)"] --> P1["Program"]
        D1["Data"] --> P1
        P1 --> O1["Answers"]
    end
    subgraph ML["🤖 Machine learning"]
        direction LR
        D2["Data"] --> P2["Training"]
        O2["Correct answers"] --> P2
        P2 --> R2["Rules learned<br/>by the model"]
    end
```

**Analogy:** you can teach a child what a cat is by writing rules (*"4 legs, whiskers, pointy ears..."*) or by **showing 100 photos of cats**. ML is the second way.

---

## 2. What is a Large Language Model (LLM)?

An LLM is a giant **next-word predictor**. That's really all it is.

![Next token prediction](images/next_token_prediction.svg)
*(The percentages are illustrative.)*

It's like your phone keyboard's word suggestions, but trained on a big chunk of the internet, so its guesses are very good.

| Word | Simple meaning |
|---|---|
| **Token** | A piece of a word. `"B.Tech"` → `"B"`, `"."`, `"Tech"`. Models read and write tokens, not letters. |
| **Parameters (weights)** | The numbers inside the model that store what it learned. Our model has **500 million**; GPT-class models have hundreds of billions. |
| **Large** | Many parameters + trained on huge amounts of text |
| **Language Model** | Predicts the next token in text |

### How an answer is written, one token at a time

```mermaid
flowchart LR
    A["The B.Tech fee is"] -->|predict| B["Rs"]
    B --> C["The B.Tech fee is Rs"]
    C -->|predict| D["1,20,000"]
    D --> E["...Rs 1,20,000"]
    E -->|predict| F["per year"]
    F --> G["...per year."]
    G -->|predict| H["⏹ STOP token"]
```

---

## 3. How does a pretrained model learn? (and where we come in)

Building an LLM happens in stages, **just like education**:

```mermaid
flowchart LR
    A["📚 Stage 1: Pre-training<br/>Reads trillions of words<br/>from the internet<br/><i>= school: general knowledge</i>"] --> B["💬 Stage 2: Instruction tuning<br/>Learns to chat and<br/>follow instructions<br/><i>= learning manners</i>"]
    B --> C["🎓 Stage 3: OUR fine-tuning<br/>Learns our college's facts<br/>and style<br/><i>= on-the-job training</i>"]
    style C fill:#bbf7d0,stroke:#16a34a
```

- Stages 1 and 2 cost **millions of dollars** and were already done by the model's creators (Qwen team). That's why we call it **pretrained**.
- Stage 3 is what **we** do today: **minutes on one free GPU**.

**Analogy:** we don't raise a new graduate from birth. We **hire** a smart graduate (the pretrained model) and give them a **short training on our company's rules** (fine-tuning).

We use **Qwen2.5-0.5B-Instruct**: small (0.5 billion parameters), free, already knows how to chat, and runs on a free Google Colab GPU.

---

## 4. Three ways to make an AI know about our college

| Method | How it works | Analogy | Good for |
|---|---|---|---|
| **Prompt engineering** | Paste the info into the question every time | Giving someone a **cheat-sheet** with every question | Quick tests, small amounts of info |
| **RAG** (Retrieval-Augmented Generation) | Search our documents, paste the relevant part into the prompt automatically | An **open-book exam** | Large, frequently changing documents |
| **Fine-tuning** ← *today* | Change the model's weights by training on examples | **Studying before the exam**: knowledge is in the head | Teaching a style, format, behaviour, domain knowledge |

```mermaid
flowchart TB
    Q["❓ 'What is the B.Tech fee?'"]
    Q --> P["Prompt engineering<br/>Model + long prompt with all FAQ text"]
    Q --> R["RAG<br/>Search docs → add best match to prompt → model"]
    Q --> F["Fine-tuning<br/>Model already learned the answer"]
    P --> A["✅ Answer"]
    R --> A
    F --> A
```

> **Honest note for students:** in real products, **facts that change often** (fees, dates) are usually handled with **RAG**, and **fine-tuning** is used to teach **behaviour and style** (tone, format, refusing off-topic questions). Many real systems combine both. Today we use fine-tuning because it shows *how models actually learn*.

---

## 5. The training data (dataset)

The model learns only from **examples**. Our dataset is a JSON list of question → answer pairs:

```json
[
  {"question": "What is the fee for B.Tech?",
   "answer": "The B.Tech tuition fee is Rs 1,20,000 per year. Hostel and transport fees are charged separately."},
  {"question": "btech fees",
   "answer": "The B.Tech tuition fee is Rs 1,20,000 per year. Hostel and transport fees are charged separately."}
]
```

### Converting to chat format

Chat models understand conversations with **roles**:

```mermaid
flowchart LR
    J["JSON pair<br/>question + answer"] --> M
    subgraph M["Chat messages"]
        direction TB
        S["🛠️ system: 'You are the GIT Help Desk assistant...'"]
        U["🧑 user: 'What is the fee for B.Tech?'"]
        A["🤖 assistant: 'The B.Tech tuition fee is Rs 1,20,000...'"]
    end
    M --> T["Chat template adds special tokens<br/>&lt;|im_start|&gt;user ... &lt;|im_end|&gt;"]
    T --> N["Token IDs<br/>[151644, 872, 198, ...]"]
```

What the model actually sees:
```text
<|im_start|>system
You are the GIT Help Desk assistant...<|im_end|>
<|im_start|>user
What is the fee for B.Tech?<|im_end|>
<|im_start|>assistant
The B.Tech tuition fee is Rs 1,20,000 per year...<|im_end|>
```

### What makes good training data?

| Tip | Why |
|---|---|
| ✅ **Same fact, many wordings** (*"fees?", "How much is B.Tech?", "btech fees"*) | The model learns the *meaning*, not one exact sentence |
| ✅ **Consistent answers** | Contradicting answers confuse the model |
| ✅ **Include "I can't help with that" examples** | Teaches the bot to stay on topic instead of making things up |
| ✅ **Quality > quantity** | 130 clean examples beat 10,000 messy ones for a narrow task |
| ❌ **Don't include private data** (phone numbers, student records) | The model can repeat what it learns |

---

## 6. How training works: the learning loop

Training is **practice with instant feedback**, repeated many times.

```mermaid
flowchart LR
    A["1️⃣ Show a question"] --> B["2️⃣ Model predicts<br/>the answer"]
    B --> C["3️⃣ Compare with the<br/>correct answer<br/>→ LOSS (error score)"]
    C --> D["4️⃣ Nudge the weights<br/>to reduce the error<br/>(backpropagation)"]
    D --> A
```

**Analogy:** practising cricket shots with a coach. Each ball: you swing (predict), the coach says how far off you were (loss), you adjust your grip slightly (update weights). Repeat hundreds of times.

| Term | Meaning | Analogy | Our value |
|---|---|---|---|
| **Loss** | How wrong the model is. Lower = better | Your exam mistakes count | Goes from ~3 → ~0.1 |
| **Epoch** | One full pass over all training data | Reading the whole textbook once | 8 |
| **Batch size** | Examples processed together in one step | Solving 8 practice problems before checking answers | 8 |
| **Learning rate** | How big each adjustment is | Too big: overcorrect. Too small: learn very slowly | 0.0002 |
| **Step** | One update of the weights | One coaching correction | ~136 total |

### SFT: Supervised Fine-Tuning
**Supervised** = we provide the correct answers (like a teacher with an answer key).
We compute the loss **only on the assistant's answer**, not the question: we want the model to learn to *answer*, not to *write questions*.

```text
<|im_start|>user  What is the fee for B.Tech?  <|im_end|>   ← ignored (no loss)
<|im_start|>assistant  The B.Tech tuition fee is Rs 1,20,000...  ← LEARNED ✅
```

### Reading the loss curve

```text
loss
 3.0 |●
     |  ●
 2.0 |    ●
     |      ●
 1.0 |         ●  ●
     |               ●  ●  ●
 0.0 +─────────────────────────── training steps
       ↑ learning fast      ↑ mostly learned
```

---

## 7. LoRA: the clever shortcut

### The problem with full fine-tuning
Full fine-tuning changes **all 500 million** numbers. That needs a lot of GPU memory and creates a new 1–2 GB copy for every task.

### The LoRA idea
**Freeze** the original weights and add **two tiny matrices** (A and B) next to them. Only A and B are trained.

![LoRA concept](images/lora_concept.svg)

**Analogy:** instead of **rewriting a 1,000-page textbook**, you add **sticky notes** to the important pages. The book stays the same; the sticky notes change what you read. Different sticky-note sets (adapters) can be swapped in for different courses.

```mermaid
flowchart TB
    X["Input"] --> W["🔒 Original weights W<br/>(frozen, 500M numbers)"]
    X --> A["🔥 A (small)"] --> B["🔥 B (small)"]
    W --> S(("+"))
    B --> S
    S --> Y["Output = W·x + B·A·x"]
```

| | Full fine-tuning | **LoRA** |
|---|---|---|
| Parameters trained | 100% (~500M) | **~1.8% (~9M)** |
| GPU memory | High | **Low (free Colab is enough)** |
| Training speed | Slower | **Faster** |
| Saved file | ~1 GB | **~35 MB adapter** |
| Quality for small tasks | Great | **Nearly the same** |

### LoRA settings in our code

| Setting | Meaning | Our value |
|---|---|---|
| `r` (rank) | Thickness of A and B. Bigger = can learn more, but heavier | 16 |
| `lora_alpha` | How loudly the sticky notes "speak" (scaling) | 32 (= 2 × r) |
| `lora_dropout` | Randomly hides 5% of values while training so the model doesn't just memorise | 0.05 |
| `target_modules` | Which layers get adapters | `all-linear` (all of them) |

> **QLoRA** = LoRA + loading the frozen model in 4-bit to save even more memory. Used for big models (7B+). Not needed for our small model.

---

## 8. Overfitting vs underfitting

```text
 UNDERFITTING              GOOD FIT ✅                OVERFITTING
 "Didn't study enough"     "Understood the topic"     "Memorised the guide word by word"
 Wrong/generic answers     Right answers, even for    Perfect on training questions,
                           new wordings               breaks on new wordings
 → train longer            → stop here                → fewer epochs / more varied data
```

That's why we test with **questions the model never saw** (e.g. *"How much will one year of B.Tech cost me?"*).

---

## 9. Testing (evaluating) the model

```mermaid
flowchart LR
    A["Same questions"] --> B["Base model<br/>BEFORE"]
    A --> C["Fine-tuned model<br/>AFTER"]
    B --> D["❌ Guesses / generic answers"]
    C --> E["✅ Our college's facts"]
```

What we check:
1. **Training questions:** does it remember the facts?
2. **New wordings:** does it *understand*, or only memorise?
3. **Off-topic questions:** does it politely refuse?
4. **Hallucination:** does it invent facts not in the data? (Ask about something not in the dataset, like *"Is there a swimming pool?"*)

> ⚠️ **Hallucination** = the model confidently says something false. Small models do this a lot. Never trust a chatbot for important decisions without checking.

---

## 10. Saving and sharing: Hugging Face Hub

**Hugging Face Hub** is like **GitHub, but for AI models**: free hosting for models and datasets.

```mermaid
flowchart LR
    T["Trained model<br/>(Colab)"] --> AD["LoRA adapter only<br/>~35 MB<br/>you/college-faq-chatbot-lora"]
    T --> MG["merge_and_unload()<br/>Base + adapter = one model<br/>~1 GB"]
    MG --> HUB["you/college-faq-chatbot"]
    HUB --> R["RunPod"]
    HUB --> D["Docker / Flask"]
    HUB --> S["HF Space"]
```

- **Model weights** (`model.safetensors`): the learned numbers
- **Tokenizer** (`tokenizer.json`): how to turn text ↔ tokens. **The model is useless without it**, so we push both.
- **Config** (`config.json`): the model's architecture

---

## 11. Deployment: putting the model online

### What is an API?
An **API** is a **waiter in a restaurant**: you (the app) give your order (question) to the waiter, the waiter takes it to the kitchen (model), and brings back your food (answer). You never enter the kitchen.

A **REST API** uses normal web requests. Data travels as **JSON**:

```mermaid
sequenceDiagram
    participant U as 🧑 User / Python script
    participant API as 🌐 API (Flask or RunPod)
    participant M as 🧠 Fine-tuned model
    U->>API: POST /chat {"question": "When are exams?"}
    API->>M: tokens of the question
    M-->>API: tokens of the answer
    API-->>U: {"answer": "Mid-semester exams are held in September..."}
```

### Flask
A small Python library that turns a Python function into a web API in ~10 lines.

### Docker
**Analogy: a shipping container.** Before containers, shipping goods was messy: every ship and truck handled boxes differently. A container packs everything inside, and it fits on any ship.

Docker packs **our code + Python + libraries + settings** into one **image** that runs the same on any computer. No more *"but it works on my laptop!"*

```mermaid
flowchart LR
    DF["📄 Dockerfile<br/>(recipe)"] -->|docker build| IM["📦 Image<br/>(packed lunchbox)"]
    IM -->|docker run| C1["🟢 Container<br/>(running app)"]
    IM -->|docker run| C2["🟢 Container<br/>on another PC"]
```

| Term | Meaning |
|---|---|
| **Dockerfile** | Recipe: which OS, which libraries, which command to run |
| **Image** | The packed result of the recipe |
| **Container** | A running copy of the image |
| **Port** | The "door number" the app listens on (we use 8000) |

### RunPod Serverless + vLLM
- **RunPod**: rent cloud GPUs by the second.
- **Serverless**: the GPU starts **only when a request arrives** and shuts down when idle, so you **pay only for use**.
- **vLLM**: a very fast engine for serving LLMs. RunPod has a ready-made vLLM worker: you type your Hugging Face model name and get an **OpenAI-compatible API**.

```mermaid
flowchart LR
    P["🐍 chat_with_runpod.py"] -->|"HTTPS + API key"| E["RunPod endpoint"]
    E -->|"cold start: boots GPU"| W["vLLM worker"]
    W -->|"downloads model once"| H[("🤗 HF Hub")]
    W -->|"answer"| P
```

> **Cold start:** the first request after a pause is slow (30–90 s) because the GPU must start and load the model. After that, answers come back in well under a second.

---

## 12. The complete lifecycle (recap slide)

```mermaid
flowchart TB
    subgraph Build["🔧 BUILD (Google Colab / RunPod notebook)"]
        A["1. Prepare data<br/>college_faq.json"] --> B["2. Load pretrained<br/>Qwen2.5-0.5B"]
        B --> C["3. Test BEFORE"]
        C --> D["4. Fine-tune with<br/>LoRA + SFT"]
        D --> E["5. Test AFTER"]
    end
    subgraph Share["☁️ SHARE"]
        F["6. Merge + push to<br/>Hugging Face Hub"]
    end
    subgraph Deploy["🚀 DEPLOY"]
        G["7a. RunPod Serverless<br/>(vLLM)"]
        H["7b. Flask + Docker"]
        I["7c. HF Space (free)"]
    end
    subgraph Use["💬 USE"]
        J["Python script / browser / Postman"]
    end
    E --> F --> G & H & I --> J
```

---

## 13. Limitations and responsible AI

- **Small models make mistakes.** A 0.5B model is a demo, not a production system.
- **Facts get outdated.** If the fee changes, the model must be retrained → that's why real systems use RAG for facts.
- **Never train on private data** (student records, phone numbers, passwords): the model may repeat it to anyone.
- **Keep tokens secret.** Hugging Face and RunPod tokens are like passwords. Never paste them in code you share on GitHub.
- **Always tell users they are talking to an AI.**

---

## 14. Glossary

| Term | One-line meaning |
|---|---|
| **AI** | Machines doing tasks that normally need human intelligence |
| **Machine Learning** | Machines learning patterns from data instead of hand-written rules |
| **Neural network** | A model made of layers of numbers (weights) loosely inspired by the brain |
| **LLM** | A huge neural network trained to predict the next token in text |
| **Token** | A piece of a word; the unit LLMs read and write |
| **Tokenizer** | Converts text → token IDs and back |
| **Parameters / weights** | The learned numbers inside a model |
| **Pretrained model** | A model already trained on general data by someone else |
| **Fine-tuning** | Further training a pretrained model on our specific data |
| **SFT** | Supervised Fine-Tuning: training with question → correct-answer pairs |
| **LoRA** | Fine-tuning only small add-on matrices instead of the whole model |
| **Adapter** | The small set of LoRA weights (a few MB) |
| **Merge** | Adding the adapter into the base weights to get one normal model |
| **Epoch** | One pass through the entire dataset |
| **Batch** | A group of examples processed together |
| **Learning rate** | Size of each weight update |
| **Loss** | A number measuring how wrong the model is |
| **Overfitting** | Memorising the training data instead of understanding it |
| **Hallucination** | The model confidently making things up |
| **Prompt** | The text input given to the model |
| **System prompt** | Hidden instructions that set the bot's role and behaviour |
| **Chat template** | The special format (tokens) a chat model expects |
| **Inference** | Using a trained model to generate answers |
| **Hugging Face Hub** | "GitHub for AI models" |
| **API** | A way for programs to talk to each other |
| **REST / JSON** | Web request style / text data format used by APIs |
| **Flask** | Python library for building web APIs |
| **Docker** | Packs an app and its dependencies into a portable container |
| **vLLM** | A fast engine for serving LLMs |
| **Serverless** | Cloud compute that starts on demand and scales to zero |
| **Cold start** | Delay when a serverless worker starts from zero |
| **GPU** | Graphics card; does the massive maths AI needs, very fast |

---

## 15. Quick quiz (use it to end the session)

1. An LLM, at its core, predicts... → **the next token**
2. Why did we use a *pretrained* model? → **Training from scratch costs millions; it already knows language**
3. Prompt engineering vs fine-tuning: which one changes the model's weights? → **Fine-tuning**
4. What does LoRA train? → **Only small adapter matrices; the original weights are frozen**
5. If the loss goes down, the model is... → **making fewer mistakes on the training data**
6. Why did we write each question in several ways? → **So the model learns the meaning, not one sentence**
7. Why do we push the tokenizer along with the model? → **The model can't read text without it**
8. What does Docker solve? → **"Works on my machine" problems: same environment everywhere**
9. What is a cold start? → **The delay while a serverless GPU starts up**
10. The fee changes every year. Best long-term approach? → **RAG (or retrain); facts that change are better retrieved than memorised**
