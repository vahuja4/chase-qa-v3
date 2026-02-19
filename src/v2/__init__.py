"""
V2 Pipeline - Shared modules used by V3: scope, selector, verifier
"""

from .scope import check_scope_and_categories
from .selector import select_relevant_documents, load_documents
from .verifier import verify_all_claims
