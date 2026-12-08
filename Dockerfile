FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY fixtures ./fixtures
COPY docs ./docs
COPY src ./src
COPY tests ./tests

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    APP_DATA_DIR=/tmp/pv_inverter_calib_data

RUN mkdir -p /tmp/pv_inverter_calib_data

EXPOSE 8000

CMD ["python3", "-m", "pv_inverter_calib.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
