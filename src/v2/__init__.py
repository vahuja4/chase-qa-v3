"""
V2 Pipeline - Document-Level RAG with LLM Selection
"""

from .pipeline import Pipeline
from .scope import check_scope_and_categories
from .selector import select_relevant_documents, load_documents
from .extractor import extract_facts_parallel, aggregate_facts
from .generator import generate_answer
from .verifier import verify_all_claims
