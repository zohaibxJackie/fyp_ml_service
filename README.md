# Anomaly Detection ML Microservice

This repository contains a production-ready FastAPI microservice for detecting anomalies in public procurement data, migrating from a monolithic Streamlit approach to a service-oriented architecture.

## Project Architecture

The architecture relies on layered design principles to ensure maintainability:
- **`app/main.py`**: The entrypoint representing the FastAPI application instance.
- **`app/core/`**: Central configuration using `pydantic-settings` and structured logging.
- **`app/db/`**: Defines SQLAlchemy DB sessions and ORM models storing metadata, training logs, prediction history, and anomaly results. (SQLite is used initially but is structured to allow PostgreSQL via SQLAlchemy/Alembic).
- **`app/models/`**: Encapsulates ML logic—defining Scikit-learn models (Autoencoder, Isolation Forest, One-Class SVM), saving/loading `joblib` artifacts via `model_loader.py`, and processing arrays for predictions.
- **`app/schemas/`**: Pydantic basemodels validating request and response JSON structures across the APIs.
- **`app/services/`**: The core business logic interconnecting DB workflows and ML evaluations. The endpoints merely invoke these services.
- **`app/utils/`**: Shared algorithms and routines like file handling and scalable dataset scaling/encoding (`preprocessing.py`).

## Setup Instructions

1. **Prerequisites**: Python 3.9+
2. **Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # Or `venv\Scripts\activate` on Windows
    ```
3. **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
4. **Environment Variables**:
    You can create an `.env` file in the root. By default, the `config.py` provides reasonable defaults.

## Run Instructions

Start the FastAPI application with Unvicorn:
```bash
uvicorn app.main:app --reload
```

Then visit the interactive API documentation:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints List

- `GET /health` (`app/routes/health_routes.py`): Validate server uptime and model cache.
- `POST /dataset/upload` (`app/routes/dataset_routes.py`): Upload CSV files to the `uploads/` directory; logs metadata to the DB.
- `GET /dataset/` (`app/routes/dataset_routes.py`): Fetch upload history.
- `POST /train/` (`app/routes/train_routes.py`): Asynchronously train the anomaly ensemble on an uploaded dataset id. Saves serialized `joblib` artifacts.
- `GET /train/info` (`app/routes/train_routes.py`): Retrieve active model tags and metadata config.
- `POST /predict/` (`app/routes/predict_routes.py`): Send JSON rows to run predictions. Returns ensemble scores, votes, anomaly classifications, and explainability strings.
- `POST /predict/batch` (`app/routes/predict_routes.py`): Supply an uploaded dataset ID to generate and log bulk predictions to SQLite.

## Future Extension Guidelines

To expand the application in the future:
1. **Model Versioning**: Expand the `ModelVersion` table. Currently, models save to a single folder (`saved_models/`). Modify the loader and training services to segregate version tags into subdirectories.
2. **Real-time Analytics Dashboard**: Read data directly from the SQLite `anomaly_results` table for Streamlit or React frontends.
3. **Authentication**: Easily slip FastAPI dependencies inside `app.main` (e.g., OAuth2 via generic FastAPI utilities).
4. **PostgreSQL Migration**: Initialize Alembic, configure the PostgreSQL DB URI in `.env`, and generate new revision migrations based off `app/db/models.py`.
