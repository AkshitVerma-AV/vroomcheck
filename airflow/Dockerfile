# Airflow image for the Vroomcheck DAG.
# The project's own packages go into a separate virtualenv (/home/airflow/vc-venv), so they can't
# break Airflow's pinned dependencies; every task runs scripts/run_pipeline.py with that venv's Python.
FROM apache/airflow:2.10.5-python3.12

COPY requirements.txt /tmp/requirements.txt
# CPU-only PyTorch first (the default Linux wheel pulls in about 2 GB of CUDA libraries)
RUN python -m venv /home/airflow/vc-venv \
 && /home/airflow/vc-venv/bin/pip install --no-cache-dir --upgrade pip \
 && /home/airflow/vc-venv/bin/pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && /home/airflow/vc-venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
# owned by the airflow user, so the named volume mounted here (the embedding model cache) is writable
RUN mkdir -p /home/airflow/.cache/huggingface
