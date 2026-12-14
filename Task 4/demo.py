"""Run against the local Uvicorn server; no external requests."""
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

BASE = 'http://127.0.0.1:8000'
ROOT = Path(__file__).resolve().parent


def call(path, file=None):
    body = (ROOT / 'examples' / file).read_bytes() if file else None
    req = Request(BASE + path, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=10) as res:
            status, data = res.status, json.load(res)
    except HTTPError as exc:
        status, data = exc.code, json.load(exc)
    print(f'{path}: HTTP {status}\n{json.dumps(data, indent=2)}\n')
    return status


if __name__ == '__main__':
    assert call('/health') == 200
    assert call('/predict', 'predict.json') == 200
    assert call('/predict', 'empty.json') == 422
    assert call('/predict-batch', 'batch.json') == 200
    print('LIVE DEMO: PASS')
