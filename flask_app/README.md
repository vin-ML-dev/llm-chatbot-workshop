# Flask API + Docker

A REST API around the fine-tuned model, plus a small chat web page. Runs on a normal laptop CPU (0.5B model, ~2–5 s per answer).

## Option A — Run with Python

```bash
cd deploy/flask_app
pip install torch flask transformers accelerate
MODEL_ID=your-hf-username/college-faq-chatbot python app.py
```
Windows PowerShell: `$env:MODEL_ID="your-hf-username/college-faq-chatbot"; python app.py`

## Option B — Run with Docker

```bash
cd deploy/flask_app

# 1. Build the image (a "recipe" for the container)
docker build -t college-chatbot .

# 2. Run a container from the image, mapping port 8000 to your laptop
docker run -p 8000:8000 -e MODEL_ID=your-hf-username/college-faq-chatbot college-chatbot
```
The first start downloads the model (~1 GB). Wait for `Model ready!`.

## Test it

| How | Command |
|---|---|
| Browser | open http://localhost:8000 |
| Health check | http://localhost:8000/health |
| curl | `curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d '{"question":"What is the fee for B.Tech?"}'` |
| Python | `python client/chat_with_flask.py` |
| Postman | `POST http://localhost:8000/chat`, Body → raw → JSON: `{"question": "When are exams?"}` |

## API

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/` | – | Chat web page |
| GET | `/health` | – | `{"status": "ok", "model": "..."}` |
| POST | `/chat` | `{"question": "..."}` | `{"question": "...", "answer": "..."}` |

> If your model repo is **private**, add `-e HF_TOKEN=hf_xxx` to `docker run`.
