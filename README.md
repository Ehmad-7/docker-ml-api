# Docker-Based ML API Deployment

## Overview

This project demonstrates how to deploy a Machine Learning model using Docker.  
The goal is to containerize an ML application and make it reproducible and portable.

The Iris dataset is used to train a Random Forest model, which is exposed through a Flask API and deployed inside a Docker container.

---

## Project Structure
docker-ml-api/
│
├── model/
│ └── train_model.py
│
├── saved_model/
│ └── model.pkl
│
├── app.py
├── requirements.txt
├── Dockerfile
├── commands.txt
└── README.md


---

## Tasks Completed

### Task 1 — Create Machine Learning Model
A Random Forest classifier was trained using the Iris dataset from sklearn.
The trained model is saved using joblib as:



---

### Task 2 — Create API
A Flask API was created with two endpoints:

GET /
Returns:


POST /predict
Accepts JSON input:

{
"features": [5.1, 3.5, 1.4, 0.2]
}


Returns prediction:


{
"prediction": 0
}


---

### Task 3 — Dockerfile
A Dockerfile was created to containerize the application.

Dockerfile performs:
- Uses Python base image
- Copies project files
- Installs dependencies
- Exposes port 5000
- Runs Flask API

---

### Task 4 — Build Docker Image

Docker image was built using:


---

### Task 5 — Run Docker Container

Container was started using:


---

### Task 6 — Push Image to Docker Hub

Docker image was pushed to Docker Hub using:


---

### Task 7 — Pull Image from Docker Hub

Image was pulled using:


---

### Task 8 — Run Pulled Image

Pulled image was executed successfully.

---

## API Testing

Prediction tested using curl:


curl -X POST http://localhost:5000/predict

-H "Content-Type: application/json"
-d '{"features":[5.1,3.5,1.4,0.2]}'


---

## Technologies Used

- Python
- Scikit-learn
- Flask
- Docker
- Joblib
- NumPy

---

## Learning Outcome

This assignment demonstrates:
- Containerization of ML applications
- API deployment
- Reproducibility using Docker
- Model serving using Flask
- Docker Hub integration
