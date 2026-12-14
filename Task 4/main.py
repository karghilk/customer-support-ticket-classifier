"""Serve the two TF-IDF + Logistic Regression pipelines selected in Task 3."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
import os

import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / 'Task 3' / 'models' / 'baseline.joblib'
TicketText = Annotated[str, StringConstraints(strict=True, strip_whitespace=True,
                                               min_length=1, max_length=5000)]


class TicketRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: TicketText


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    tickets: Annotated[list[TicketRequest], Field(min_length=1, max_length=100)]


class Prediction(BaseModel):
    category: Literal['Account', 'Billing', 'Delivery', 'Product', 'Technical']
    priority: Literal['High', 'Low', 'Medium']
    confidence: float = Field(ge=0, le=1, description='Minimum of the two predicted-class probabilities; not calibrated joint confidence.')


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal['ok']
    model_loaded: bool
    model: str


def load_models(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Model bundle not found: {path}. Run Task 3 or set TICKET_MODEL_PATH to a trusted bundle.')
    # Only load trusted locally trained joblib files: deserialization can execute code.
    models = joblib.load(path)
    expected = {'category': {'account', 'billing', 'delivery', 'product', 'technical'},
                'priority': {'high', 'medium', 'low'}}
    if not isinstance(models, dict):
        raise ValueError('Expected a dictionary of trained pipelines.')
    for target, labels in expected.items():
        model = models.get(target)
        if not callable(getattr(model, 'predict_proba', None)) or set(getattr(model, 'classes_', [])) != labels:
            raise ValueError(f'Invalid or unfitted {target} classifier in model bundle.')
    return models


def classify(models, texts: list[str]) -> list[Prediction]:
    # Match Task 1 normalization; vectorizers retain their training vocabulary.
    texts = [text.strip().lower() for text in texts]
    probabilities = {target: models[target].predict_proba(texts)
                     for target in ('category', 'priority')}
    results = []
    for i in range(len(texts)):
        labels, scores = {}, []
        for target in ('category', 'priority'):
            row = probabilities[target][i]
            idx = int(row.argmax())
            labels[target] = str(models[target].classes_[idx]).title()
            scores.append(float(row[idx]))
        results.append(Prediction(**labels, confidence=round(min(scores), 4)))
    return results


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_path if model_path is not None else Path(os.environ.get('TICKET_MODEL_PATH', str(DEFAULT_MODEL)))
        app.state.models = load_models(path)
        try:
            yield
        finally:
            del app.state.models

    api = FastAPI(title='Customer Support Ticket Classifier', version='1.0.0',
                  description='Category and priority predictions from the selected TF-IDF baseline.', lifespan=lifespan)

    @api.get('/health', response_model=HealthResponse)
    def health(request: Request):
        return HealthResponse(status='ok', model_loaded=hasattr(request.app.state, 'models'),
                              model='TF-IDF + Logistic Regression')

    @api.post('/predict', response_model=Prediction)
    def predict(ticket: TicketRequest, request: Request):
        return classify(request.app.state.models, [ticket.text])[0]

    @api.post('/predict-batch', response_model=BatchResponse)
    def predict_batch(batch: BatchRequest, request: Request):
        predictions = classify(request.app.state.models, [ticket.text for ticket in batch.tickets])
        return BatchResponse(count=len(predictions), predictions=predictions)

    return api


app = create_app()
