# Start from a small official Python image
FROM python:3.11-slim

# All our files live in /app inside the container
WORKDIR /app

# Install the CPU-only version of PyTorch (much smaller than the GPU version)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy the list of Python libraries and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy our Flask application code
COPY app.py .

# Which Hugging Face model to load (override with: docker run -e MODEL_ID=...)
ENV MODEL_ID=your-hf-username/college-faq-chatbot
# Where downloaded models are cached inside the container
ENV HF_HOME=/app/hf_cache

# The API listens on port 8000
EXPOSE 8000

# Command that runs when the container starts
CMD ["python", "app.py"]
