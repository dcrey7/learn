"""
Pydantic schemas for NER responses

Used for:
1. Structure validation
2. Generating JSON schemas for structured output
"""

from pydantic import BaseModel, Field
from typing import List


class TextMultiLabelClassificationExample(BaseModel):
    """Single example of text classification with its output labels"""
    text: str
    labels: List[str] 


class TextMultiLabelClassificationBatchExample(BaseModel):
    """Batch of text classification examples"""
    examples: List[TextMultiLabelClassificationExample] 