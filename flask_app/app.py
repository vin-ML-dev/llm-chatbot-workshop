"""
A tiny Flask REST API (plus a simple web page) for our fine-tuned college chatbot.

Run locally:
    pip install -r requirements.txt
    MODEL_ID=your-hf-username/college-faq-chatbot python app.py
Then open http://localhost:8000 in your browser.
"""

# os reads environment variables
import os
# torch runs the model
import torch
# Flask builds the web API
from flask import Flask, request, jsonify, render_template_string
# Load our model and tokenizer from the Hugging Face Hub
from transformers import AutoTokenizer, AutoModelForCausalLM

# Which model to load (your repo on the Hugging Face Hub)
MODEL_ID = os.environ.get("MODEL_ID", "vinmlops/college-faq-chatbot")
# MUST be the same system prompt used during training
SYSTEM_PROMPT = (
    "You are the GIT Help Desk assistant for Greenfield Institute of Technology. "
    "Answer questions about the college briefly and accurately, using ONLY the information you have. "
    "If a question is about the college but you do not have the information, do NOT make up an answer: "
    "say 'I do not know' and suggest contacting the admission office at admissions@greenfield-git.example. "
    "If a question is not about the college, politely say you can only help with questions about Greenfield Institute of Technology."
)
#SYSTEM_PROMPT = "You are the GIT Help Desk assistant. Answer questions about Greenfield Institute of Technology briefly and accurately."

# Use the GPU if there is one, otherwise the CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {MODEL_ID} on {device} ...")
# Download/load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
# Download/load the model (float16 on GPU, float32 on CPU)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
# Put the model in prediction (evaluation) mode
model.eval()
print("Model ready!")


# Generate an answer for one question
def generate_answer(question):
    # Build the chat messages (same format as training)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    # Convert messages to token IDs
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)
    # Generate the answer tokens
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    # Decode only the new tokens (the answer)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# Create the Flask app
app = Flask(__name__)

# A minimal chat web page (HTML + a little JavaScript)
PAGE = """
<!doctype html>
<html><head><meta charset="utf-8"><title>GIT Help Desk Bot</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px}
 #log div{margin:8px 0;padding:10px 14px;border-radius:12px}
 .you{background:#e8f0fe;text-align:right}.bot{background:#f1f3f4}
 form{display:flex;gap:8px}input{flex:1;padding:10px;font-size:16px}button{padding:10px 16px}
</style></head><body>
<h2>🎓 GIT Help Desk Bot</h2>
<div id="log"></div>
<form id="f"><input id="q" placeholder="Ask about fees, exams, hostel..." autofocus><button>Send</button></form>
<script>
const log=document.getElementById('log');
document.getElementById('f').onsubmit=async e=>{
  e.preventDefault();
  const q=document.getElementById('q'); const text=q.value.trim(); if(!text) return;
  log.innerHTML+=`<div class="you">${text}</div>`; q.value='';
  const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:text})});
  const d=await r.json(); log.innerHTML+=`<div class="bot">${d.answer||d.error}</div>`;
};
</script></body></html>
"""


# GET /  -> show the chat web page
@app.route("/")
def home():
    return render_template_string(PAGE)


# GET /health -> quick check that the server is running
@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_ID})


# POST /chat with {"question": "..."} -> {"answer": "..."}
@app.route("/chat", methods=["POST"])
def chat():
    # Read the JSON body sent by the client
    data = request.get_json(silent=True) or {}
    # Get the question text
    question = data.get("question", "").strip()
    # Return an error if no question was sent
    if not question:
        return jsonify({"error": "Please send JSON like {\"question\": \"...\"}"}), 400
    # Generate and return the answer
    return jsonify({"question": question, "answer": generate_answer(question)})


# Start the web server on port 8000, reachable from outside the container
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
