"""Entry point for gunicorn: `gunicorn app.server:app`."""

from .main import from_env

app = from_env()
