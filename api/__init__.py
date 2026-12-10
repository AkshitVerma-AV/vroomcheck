"""Vroomcheck REST API: the warehouse, the agents and the review step behind one FastAPI service.

The Streamlit dashboard (or any other frontend) calls this API instead of importing the Python code
directly, so the keys for Snowflake, Pinecone and the LLMs live only on the API server.

Run locally:  uvicorn api.main:app --reload --port 8000     (docs at http://localhost:8000/docs)
"""

__version__ = "0.1.0"
