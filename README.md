# ChronoGraph
Temporal GraphRAG for Enterprise Forensics

## Running Airflow Locally

Apache Airflow orchestrates the `chronograph_pipeline` DAG (`ingest` -> `extract` -> `load`) defined in [chronograph_pipeline.py](pipeline/dags/chronograph_pipeline.py). On Windows, run these commands inside WSL2 or a Linux/macOS environment (Apache Airflow does not natively run its scheduler/webserver on bare Windows).

1. Install dependencies and Apache Airflow in your virtual environment (with Neo4j 5 and Ollama running):

   ```bash
   pip install -r requirements.txt
   pip install apache-airflow
   ```

2. Point Airflow to the repository's DAG directory and disable example DAGs:

   ```bash
   export AIRFLOW_HOME="$HOME/airflow"
   export AIRFLOW__CORE__DAGS_FOLDER="$PWD/pipeline/dags"
   export AIRFLOW__CORE__LOAD_EXAMPLES=False
   export PYTHONPATH="$PWD"
   ```

3. Start Airflow locally (initialises the metadata database, creates an admin user, and starts the scheduler and webserver):

   ```bash
   airflow standalone
   ```

4. Trigger the DAG manually:
   - **Web UI**: Open `http://localhost:8080`, sign in with the credentials printed by `airflow standalone`, enable `chronograph_pipeline`, and click **Trigger DAG**.
   - **CLI**:

     ```bash
     airflow dags unpause chronograph_pipeline
     airflow dags trigger chronograph_pipeline
     ```

   - **Single-command local dry run** (executes all three tasks sequentially without running the scheduler):

     ```bash
     airflow dags test chronograph_pipeline 2026-01-01
     ```

