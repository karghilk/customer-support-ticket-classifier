from pathlib import Path
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from main import create_app, DEFAULT_MODEL, load_models


@pytest.fixture(scope='module')
def model_path():
    return Path(os.environ.get('TICKET_MODEL_PATH', str(DEFAULT_MODEL)))


@pytest.fixture(scope='module')
def client(model_path):
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


def test_health(client):
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'
    assert response.json()['model_loaded'] is True


def test_predict_billing(client):
    response = client.post('/predict', json={'text': 'I was charged twice'})
    assert response.status_code == 200
    data = response.json()
    assert data['category'] == 'Billing'
    assert data['priority'] in {'High', 'Medium', 'Low'}
    assert 0 <= data['confidence'] <= 1


def test_prediction_matches_model_probability(client):
    text = 'My card was charged twice. This is blocking an important activity due today.'
    result = client.post('/predict', json={'text': text}).json()
    models = client.app.state.models
    probs = [models[target].predict_proba([text.lower()])[0] for target in ('category', 'priority')]
    for target, values in zip(('category', 'priority'), probs):
        assert result[target] == models[target].classes_[values.argmax()].title()
    assert result['confidence'] == round(min(float(values.max()) for values in probs), 4)


@pytest.mark.parametrize('payload', [{'text': ''}, {'text': '   \t\n'}, {}, {'text': 123}, {'text': None}, {'text': 'a'*5001}])
def test_invalid_input(client, payload):
    assert client.post('/predict', json=payload).status_code == 422


def test_batch_matches_individual_predictions(client):
    tickets = [{'text': 'I was charged twice'}, {'text': 'My package has not arrived'}]
    response = client.post('/predict-batch', json={'tickets': tickets})
    assert response.status_code == 200
    assert response.json() == {'count': 2, 'predictions': [client.post('/predict', json=t).json() for t in tickets]}


@pytest.mark.parametrize('tickets', [[], [{'text': 'valid'}, {'text': ' '}], [{'text': 'valid'}]*101])
def test_invalid_batch(client, tickets):
    assert client.post('/predict-batch', json={'tickets': tickets}).status_code == 422


def test_model_load_once(model_path):
    with patch('main.load_models', wraps=load_models) as loader:
        with TestClient(create_app(model_path)) as client:
            assert loader.call_count == 1
            assert client.get('/health').status_code == 200
            for _ in range(3):
                assert client.post('/predict', json={'text': 'I was charged twice'}).status_code == 200
            assert loader.call_count == 1


def test_startup_fails_if_bundle_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match='Model bundle not found'):
        with TestClient(create_app(tmp_path / 'missing.joblib')):
            pass
