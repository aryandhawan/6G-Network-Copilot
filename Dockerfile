FROM python:3.12-slim

# native libraries Sionna RT (Dr.Jit) needs to run on a CPU
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 libllvm19 \
    && rm -rf /var/lib/apt/lists/*
ENV DRJIT_LIBLLVM_PATH=/usr/lib/x86_64-linux-gnu/libLLVM.so.19.1

WORKDIR /app

COPY requirements.txt .
RUN pip install --default-timeout=120 --retries 10 --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--app-dir", "app", "--host", "0.0.0.0", "--port", "8000"]
