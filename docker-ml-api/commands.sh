# ============================================================
#  MLOps Assignment — All Executed Commands with Comments
#  Subject: Docker-Based ML Deployment
# ============================================================


# ──────────────────────────────────────────────────────────
# TASK 1: Train the ML Model (Run locally first to verify)
# ──────────────────────────────────────────────────────────

# Navigate to project folder
cd mlops-assignment

# Install Python dependencies locally
pip install -r requirements.txt

# Train the Random Forest model — saves model.pkl
python train_model.py


# ──────────────────────────────────────────────────────────
# TASK 2: Test the API locally (optional before Docker)
# ──────────────────────────────────────────────────────────

# Start Flask API
python app.py

# Test health endpoint (open a new terminal)
curl http://localhost:5000/health

# Test predict endpoint
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"sepal_length\": 5.1, \"sepal_width\": 3.5, \"petal_length\": 1.4, \"petal_width\": 0.2}"


# ──────────────────────────────────────────────────────────
# TASK 3 & 4: Build Docker Image
# ──────────────────────────────────────────────────────────

# Build the Docker image (replace YOUR_DOCKERHUB_USERNAME with your actual username)
docker build -t YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1 .

# Verify the image was created
docker images


# ──────────────────────────────────────────────────────────
# TASK 5: Run Docker Container
# ──────────────────────────────────────────────────────────

# Run the container (maps host port 5000 -> container port 5000)
docker run -d -p 5000:5000 --name mlops-container YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1

# Verify container is running
docker ps

# Test the API inside the running container
curl http://localhost:5000/health

curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"sepal_length\": 5.1, \"sepal_width\": 3.5, \"petal_length\": 1.4, \"petal_width\": 0.2}"

# View container logs
docker logs mlops-container

# Stop the container
docker stop mlops-container


# ──────────────────────────────────────────────────────────
# TASK 6: Push Image to Docker Hub
# ──────────────────────────────────────────────────────────

# Log in to Docker Hub
docker login

# Tag the image (already tagged during build, but re-tagging shown here)
docker tag YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1 YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1

# Push image to Docker Hub
docker push YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1


# ──────────────────────────────────────────────────────────
# TASK 7: Pull Image from Docker Hub
# ──────────────────────────────────────────────────────────

# (Optionally remove local image first to simulate a fresh pull)
docker rmi YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1

# Pull the image from Docker Hub
docker pull YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1


# ──────────────────────────────────────────────────────────
# TASK 8: Run Pulled Image
# ──────────────────────────────────────────────────────────

# Run the pulled image
docker run -d -p 5000:5000 --name mlops-pulled YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1

# Verify it's running
docker ps

# Final API test after pull
curl http://localhost:5000/health

curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"sepal_length\": 6.3, \"sepal_width\": 3.3, \"petal_length\": 6.0, \"petal_width\": 2.5}"


# ──────────────────────────────────────────────────────────
# CLEANUP (Optional)
# ──────────────────────────────────────────────────────────

# Stop and remove containers
docker stop mlops-container mlops-pulled
docker rm mlops-container mlops-pulled

# Remove images
docker rmi YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1
