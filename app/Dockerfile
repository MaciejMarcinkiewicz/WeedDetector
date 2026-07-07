FROM python:3.12

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
COPY app /app/app
COPY model /app/model

RUN pip install --no-cache-dir --upgrade pip
RUN pip install cuda-toolkit==12.1.0
RUN pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
RUN pip install --no-cache-dir -r /app/requirements.txt

EXPOSE 8000

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
