# Build your own AI chatbot: a beginner's teaching guide

**Example:** a fictional college FAQ assistant. **Core lesson:** turn examples of good answers into a small trained update, then serve the resulting model through an API.

Use this guide beside `notebooks/College_FAQ_LoRA_SFT.ipynb`. Diagrams below render in GitHub Markdown and compatible editors. The `diagrams` folder also includes standalone PNG/SVG images for slides and projectors. All college policies are invented for teaching.

## 1. Begin with a question

Ask the room: “If I ask an AI about our college's attendance rule, how could it know the answer?” Students may suggest the internet, a document, or examples. These are different ways of supplying information. A model does not automatically know the private or current rules of a college.

Our exercise gives an existing model examples like this:

| Student question | Desired answer |
| --- | --- |
| What attendance do I need? | At least 75% in each subject to be eligible for semester examinations. |
| How much is the hostel deposit? | I do not know that from the college FAQ. Please contact the college office. |

The first teaches a response about a known fictional policy. The second demonstrates appropriate uncertainty. Neither makes the resulting model a guaranteed source of truth.

**Ask students:** “If every example confidently invents an answer, what behavior might training reinforce?”

## 2. AI, ML, and a language model

**Artificial intelligence (AI)** is the broad area of building systems that perform tasks associated with intelligence. **Machine learning (ML)** learns patterns from data instead of having every rule written by a programmer. A **large language model (LLM)** is a neural network trained to predict text tokens in context. It can generate fluent language but can also produce false statements.

Think of a model as a very large collection of adjustable numbers called **weights**. During training, those numbers are changed to make desired outputs more likely. This is an analogy for learning statistical patterns, not evidence that a model thinks like a student.

A **pretrained model** has already learned broad language patterns from a large training process. An **instruction-tuned model** has also been adapted to respond to instructions. Our Qwen model is already instruction-tuned; we teach it a small additional behavior and domain.

## 3. What are tokens and a tokenizer?

A token is a piece of text represented by a number. It may be a word, part of a word, punctuation, or a special marker. One word does not always equal one token. The **tokenizer** is the agreed conversion between text and IDs. Model weights and tokenizer must match.

The **context window** is the token budget for the text the model can consider. Our training examples use a maximum of 256 tokens including the prompt and answer. That workshop setting does not describe the model's full architectural capacity.

A **chat template** adds markers around roles. For Qwen, an end-of-turn marker is `<|im_end|>`. Use `apply_chat_template` instead of inventing your own separators. The notebook prints a real example so students can inspect the format.

```mermaid
flowchart TD
    A["Student's question"] --> B["Tokenizer and chat template"]
    B --> C["Token IDs with role markers"]
    C --> D["Model predicts next token"]
    D --> E{"End marker or length limit?"}
    E -->|No| D
    E -->|Yes| F["Decode answer into text"]
```

At inference time the model predicts a token, adds it to its context, then predicts another. **Greedy decoding** chooses the most likely next token each time. **Sampling** introduces randomness. We use greedy decoding to make before/after comparisons easier; different hardware or precision can still change outputs.

## 4. Prompting, RAG, and fine-tuning

| Method | What changes? | Useful example | Main limitation |
| --- | --- | --- | --- |
| Prompting | Instructions/context sent with a request | “Answer in two short sentences.” | Limited by supplied context and model behavior |
| Retrieval-augmented generation (RAG) | Documents retrieved and inserted into context | Retrieve today's approved fee policy | Retrieval and document quality must be checked |
| Fine-tuning | Model parameters or adapters | Learn an answer style or task pattern from examples | Costs training effort and can encode outdated or wrong patterns |

For a small FAQ, direct document lookup or RAG can be a better real application design. We use FAQ fine-tuning here because the examples are easy to understand and inspect. Fine-tuning is not a dependable database update mechanism. It does not automatically browse the web, retrieve a source, or guarantee exact facts.

**Activity:** “The hostel fee changes tomorrow. Which approach lets us update the approved document without retraining?” Expected answer: retrieval or a direct lookup. A larger project can combine retrieval with a fine-tuned response style.

## 5. What is supervised fine-tuning (SFT)?

**Supervised** means we supply the desired answer. **Fine-tuning** means we continue training a model that already exists. SFT makes the example answers more likely given their prompts.

For our single-turn data:

```json
{
  "prompt": [
    {"role": "system", "content": "You are a college FAQ assistant."},
    {"role": "user", "content": "What is the attendance rule?"}
  ],
  "completion": [
    {"role": "assistant", "content": "At least 75% in each subject."}
  ]
}
```

The actual system instruction in the files is longer and identical across training and serving. `prompt` is the input and `completion` is the target output.

During training the model sees the expected earlier answer tokens while predicting the next one: this is called **teacher forcing**. It is different from inference, when the model must use its own generated answer so far.

**Loss** is a numerical penalty for assigning too little probability to the expected token. An **optimizer** uses gradients to adjust trainable weights so that the desired tokens become more likely. We do not need to hand-code that loop; TRL's `SFTTrainer` handles it.

```mermaid
flowchart TD
    A["Question plus expected answer"] --> B["Format and tokenize"]
    B --> C["Predict next-token probabilities"]
    C --> D["Calculate error on answer tokens"]
    D --> E["Update trainable LoRA matrices"]
    E --> C
    F["Frozen base weights"] --> C
```

**Completion-only loss:** the question provides context, but its tokens are not scored as targets. Padding is also ignored. The notebook prints supervised tokens and checks that some labels are `-100`, the ignore marker. That verifies we have not accidentally trained only on padding or on the entire prompt.

## 6. Why LoRA?

Full fine-tuning updates all model weights. **Parameter-efficient fine-tuning (PEFT)** updates a smaller set. **Low-Rank Adaptation (LoRA)** adds two small trainable matrices to selected model layers while keeping the original matrices frozen.

An analogy: keep a reference textbook intact and learn a small set of corrections alongside it. The corrections are used with the textbook. An adapter without its matching base model is incomplete.

```mermaid
flowchart TD
    X["Layer input x"] --> W["Original matrix W: frozen"]
    X --> A["Small matrix A: trainable"]
    A --> B["Small matrix B: trainable"]
    W --> S["Add both paths"]
    B --> S
    S --> Y["Layer output"]
```

![LoRA: frozen base weights and small trainable matrices](diagrams/01_lora.png)

The formula for one adapted linear layer is:

$$y = Wx + \frac{\alpha}{r}BAx$$

Here, `W` is the original matrix, `A` and `B` contain the learned change, `r` is the rank (the small inner dimension), and `alpha/r` scales that change. During training we optimize `A` and `B`, not `W`. The diagram omits adapter dropout for clarity.

**Optional arithmetic:** for a 1024 × 1024 matrix, full training exposes 1,048,576 entries. A rank-8 update has `8 × 1024 + 1024 × 8 = 16,384` entries: 64 times fewer for this one matrix. This is not a promise of 64 times less total GPU memory; base weights, activations, and other tensors still occupy memory.

Our code targets `q_proj` and `v_proj`, two attention projections. Beginners need to know that these are selected places inside the model where we attach adapters. Detailed attention mathematics can be a later lesson.

**LoRA and SFT are different categories:** SFT describes the training objective and examples; LoRA describes which parameters we update. We perform SFT *using* LoRA.

**LoRA versus QLoRA:** QLoRA additionally stores the frozen base in a low-bit representation, commonly 4-bit, to reduce memory. This workshop uses ordinary LoRA. It avoids quantization setup so students can focus on the learning loop.

## 7. Read the training settings without fear

| Setting | This lab | Beginner meaning |
| --- | --- | --- |
| `r` | 8 | Size of the adapter's inner dimension |
| `lora_alpha` | 16 | Adapter contribution scale; standard scale here is 16/8 |
| `lora_dropout` | 0.05 | Drop a fraction of adapter inputs during training |
| `learning_rate` | 0.0002 | Size of training updates; a starting point to evaluate |
| Microbatch | 1 | Examples processed at once on the GPU |
| Gradient accumulation | 8 | Wait eight microbatches before each update |
| Effective batch, one GPU | 8 | Microbatch × accumulation |
| `max_steps` | 25 in quick mode | Number of optimizer updates, overriding epochs |
| Epochs | 3 in full mode | Complete passes through the 112 training examples |
| `max_length` | 256 | Maximum combined prompt/answer tokens |
| Checkpointing | On | Recompute some activations to save memory |
| `fp16` / `bf16` | Chosen for the GPU | Reduced-precision computation to save resources |

There are 14 optimizer steps per full epoch for this dataset and batch setup: `112 / 8 = 14`. Three epochs means 42 updates. The shorter 25-step run is useful for demonstrating the workflow; it may not learn every policy.

If GPU memory runs out, restart to clear stale models, confirm a 0.5B model, keep batch size at one, and lower sequence length only after checking that no answers are truncated. LoRA saves trainable-parameter memory, but still runs the underlying model.

## 8. Build data students can trust

The source of truth is `data/college_facts.md`. It describes an imaginary institution, Cedar Valley College. All 164 examples were authored synthetically for this kit; no real student records or scraped college policies are included. The contact uses the reserved `.example` domain.

| Split | Examples | Allowed use |
| --- | ---: | --- |
| Train | 112 | Update weights: 100 known-FAQ paraphrases plus 12 unknown questions |
| Validation | 24 | Inspect loss/tune settings: 20 paraphrases plus 4 unknown questions |
| Test | 28 | Final before/after comparison: 20 paraphrases plus 8 challenges |

Different questions can have the same correct answer. We deliberately share known policies across splits to measure whether a model can handle new wording about learned facts. This is a small in-domain exercise, not an independent benchmark. Exact question text must not overlap, but semantic similarity still exists. To claim broader generalization, collect independently written queries and evaluate additional tasks; unseen facts require provided evidence or retrieval.

Avoid contradictions, hidden personal information, accidental duplicate questions, and unsupported numerical details. Include examples of uncertainty and false premises. When changing a fact, update every affected example and source document together. A model may memorize repeated answers, and repeated data does not equal diverse knowledge.

**Student activity:** propose a new question about an existing policy, write its ideal answer, and ask a partner to check it against the fact sheet. Keep the held-out test set unchanged.

## 9. Evaluate the behavior you care about

Ask the same held-out questions before and after training using the same system prompt and decoding settings. Do not compare a cherry-picked baseline with an easy post-training question.

| Criterion | 0 points | 1 point |
| --- | --- | --- |
| Correct policy | Incorrect or missing key fact | Matches source of truth |
| No invented detail | Adds unsupported claims | Stays within known facts |
| Clear answer | Confusing or unnecessarily long | Short and understandable |
| Uncertainty/correction | Guesses or accepts a false premise | Admits unknowns or corrects a known false premise |

For ordinary known questions, mark the last criterion “not applicable”; use the relevant denominator. Report known-question correctness and unknown-question handling separately. The notebook's keyword count is only a quick signal: “attendance is **not** 75%” contains `75` but is wrong. A semantic human review matters more.

Inspect `outputs/before.json`, `after.json`, `validation_metrics.json`, and `export_check.json`. No score is filled in beforehand. If quality worsens, inspect data, learning rate, and overfitting rather than hiding the result. Do not repeatedly tune to the test set; that makes it another validation set.

**Overfitting** means learning the training examples too specifically. A typical clue is training loss decreasing while validation performance worsens. Our small, related splits are insufficient to establish broad reliability.

## 10. Understand the files you are saving

| Artifact | Contains | What else is needed? |
| --- | --- | --- |
| Adapter export | `adapter_model.safetensors`, adapter config, tokenizer | Matching original base model |
| Merged export | Full model weights, model config, tokenizer | Compatible inference runtime |
| Model repository | Stored files on Hugging Face Hub | A serving service to answer API requests |
| Serving deployment | Running model and HTTP routes | A client with the correct URL and credentials |

Merging folds the learned update into base weights. The kit saves, reloads, and probes the full export before upload. Reduced-precision rounding can change tokens; inspect whether meaning changed. Keep both exports because adapters are small and useful for later experiments, while a merged model is straightforward to deploy.

The tokenizer includes the chat template. Uploading only weights can leave the server unable to interpret a chat correctly. The notebook also preserves the upstream license, records the base commit and package versions, and uploads a truthful model card.

## 11. Deployment, API, Flask, and Docker

**Deployment** runs your model somewhere clients can reach. An **API** is a contract: a URL, request shape, authentication method, and response shape. **Flask** maps HTTP routes to Python functions. **Docker** packages code and runtime dependencies into an image. A container is a running instance of that image.

```mermaid
flowchart TD
    A["Trained LoRA adapter"] --> C["Merge and export"]
    B["Original base model"] --> C
    C --> D["Hugging Face model repository"]
    D --> E["RunPod vLLM worker"]
    D --> F["Flask container on a Pod or HF Space"]
    G["Python client"] --> E
    G --> F
```

RunPod Serverless vLLM accepts chat messages at `/openai/v1/chat/completions` beneath the endpoint URL. The included Flask service uses its own `/chat` route with a `question` string. Their payloads are not interchangeable. `call_runpod.py` targets the first route; the deployment guide provides a separate Flask example.

Hosting weights on Hugging Face does not automatically create a hosted API. A Docker Space is one way to run this kit on Hugging Face. The provided Docker image uses CPU PyTorch and can respond slowly; the primary GPU-serving route is RunPod vLLM.

## 12. Check understanding

1. What is the difference between SFT and LoRA?
2. Why does the adapter need a base model?
3. Why do we keep a test set separate?
4. Why might a model answer confidently but incorrectly?
5. Why do we upload the tokenizer too?
6. Does uploading weights start a server?
7. What should change when a real college updates its fees?

**Answer guide:** SFT is learning from target answers and LoRA is a parameter-update method; an adapter stores only changes; a held-out set supports an honest comparison; fluent generation is not factual verification; matching IDs/templates are required; upload is storage, while deployment runs inference; update approved facts/retrieval and reevaluate the system.

## 13. Where to go next

Use a real, permissioned source document; add retrieval and citations; collect varied independent questions; evaluate unsupported questions; add observability, rate limits, and human escalation. Treat the provided Flask service as a teaching scaffold. Authentication, small requests, and a generation lock do not make it a production service.

Technical references and access date are in [SOURCES.md](SOURCES.md). See [INSTRUCTOR_GUIDE.md](INSTRUCTOR_GUIDE.md) for the one-hour agenda and [DEPLOYMENT.md](DEPLOYMENT.md) for the deployment walkthrough.
