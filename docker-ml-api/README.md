# MLOps Assignment — Docker-Based ML Deployment

A complete MLOps workflow: train a Random Forest model, serve it via Flask API, containerize with Docker, and deploy to Docker Hub.

## Project Structure

```
mlops-assignment/
├── train_model.py      # Train & save the ML model
├── app.py              # Flask API (3 endpoints)
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container definition
├── .dockerignore       # Files excluded from image
├── commands.sh         # All commands used (submission)
└── README.md
```

## API Endpoints

| Method | Endpoint   | Description           |
|--------|------------|-----------------------|
| GET    | `/`        | Welcome + usage info  |
| GET    | `/health`  | Model health check    |
| POST   | `/predict` | Get a prediction      |

### Example Predict Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

### Example Response

```json
{
  "prediction": "setosa",
  "prediction_index": 0,
  "confidence": 100.0,
  "probabilities": {
    "setosa": 100.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

## Quick Start with Docker

```bash
docker pull YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1
docker run -d -p 5000:5000 YOUR_DOCKERHUB_USERNAME/mlops-iris-api:v1
curl http://localhost:5000/health
```

## Docker Hub

[Docker Hub Link](https://hub.docker.com/r/YOUR_DOCKERHUB_USERNAME/mlops-iris-api)
