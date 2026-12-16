# One Dockerfile, three stages:
#   base    shared: Python + runtime dependencies + the app code
#   trainer adds pandas and the training code (run once to create the model)
#   api     the web service (the default target)

FROM python:3.12-slim AS base
WORKDIR /code
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app

FROM base AS trainer
RUN pip install --no-cache-dir "pandas>=2.0"
COPY training ./training
CMD ["python", "-m", "training.train"]

FROM base AS api
COPY models ./models
# Run as a normal user, not root. /code stays writable so the SQLite fallback still works.
RUN useradd --create-home appuser && chown appuser /code
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
