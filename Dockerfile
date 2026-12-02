# The status page: a small Flask server that reads the pipeline's state from
# AWS, plus the built React page. (The pipeline itself needs no image of its
# own; its steps run in AWS's scikit-learn container.)

FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 STATIC_DIR=/srv/static STATE_DIR=/data
WORKDIR /srv
COPY app/requirements.txt app-requirements.txt
RUN pip install --no-cache-dir -r app-requirements.txt
COPY app ./app
# The server shares the names of the AWS resources with the pipeline scripts.
COPY pipeline/__init__.py pipeline/settings.py ./pipeline/
COPY --from=web /web/dist ./static
# /data holds the count of today's predictions. Mount a volume there to keep it
# when the container is replaced.
RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "gunicorn app.server:app --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 8 --timeout 90"]
