# ─── MLOps Assignment Dockerfile ─────────────────────────────────────────────
# Base image: official Python 3.11 slim (lightweight)
FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Copy requirements first (layer caching — avoids reinstalling if code changes)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into the container
COPY . .

# Train the model at build time so it's baked into the image
RUN python train_model.py

# Expose the Flask API port
EXPOSE 5000

# Command to start the API server
CMD ["python", "app.py"]
