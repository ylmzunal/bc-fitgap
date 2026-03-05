import json
import logging
import re
from dataclasses import dataclass
from typing import List
from src.core.llm_client import LLMClient
from src.core.vector_store import VectorDatabaseManager

logger = logging.getLogger(__name__)

@dataclass
class FitGapResult:
    req_id: str
    requirement: str
    status: str        # FIT, GAP, PARTIAL, UNKNOWN
    confidence: str    # High, Medium, Low
    reasoning: str
    evidence: str
    suggested_module: str

class FitGapAnalyst:

    def __init__(self, use_openai: bool = False):
        logger.info("Initializing FitGapAnalyst...")
        self.vector_db = VectorDatabaseManager()
        self.llm = LLMClient(use_openai=use_openai)

    def _clean_json(self, response: str) -> str:
        match = re.search(r'(\{.*\})', response, re.DOTALL)
        if match:
            return match.group(1)
        clean = re.sub(r'```json\s*', '', response)
        clean = re.sub(r'```\s*$', '', clean)
        return clean.strip()

    def analyze_requirement(self, req_id: str, requirement_text: str) -> FitGapResult:
        logger.info(f"Analyzing {req_id}...")

        # 1. Retrieval
        search_results = self.vector_db.hybrid_search(requirement_text, k=6)

        context_text = ""
        doc_references = []
        for doc in search_results:
            filename = doc.metadata.get('filename', 'Unknown')
            module = doc.metadata.get('module', 'General')
            doc_references.append(filename)
            context_text += f"--- Ref: {filename} ({module}) ---\n{doc.page_content[:1500]}\n\n"

        # 2. Prompt
        system_prompt = (
            "You are a Senior Solution Architect for Microsoft Dynamics 365 Business Central. "
            "Analyze fit-gap requirements using step-by-step reasoning. "
            "Output valid JSON only."
        )

        user_prompt = f"""
REQUIREMENT (ID: {req_id}):
"{requirement_text}"

KNOWLEDGE BASE CONTEXT:
{context_text}

INSTRUCTIONS (CHAIN OF THOUGHT):
Step 1: Identify the business process (e.g., Financial Reporting, Sales Pricing).
Step 2: Check Context docs. Is there a standard BC page, report, or setup mentioned?
Step 3: Determine if the request is configuration (FIT) or requires custom AL code (GAP).
Step 4: Formulate decision based on standard BC capabilities.

OUTPUT (JSON only):
{{
    "thought_process": "Brief Step 1-3 findings",
    "status": "FIT" | "GAP" | "PARTIAL" | "UNKNOWN",
    "confidence": "High" | "Medium" | "Low",
    "reasoning": "Professional explanation for the client",
    "suggested_module": "Finance" | "Sales" | "Purchasing" | "Inventory" | "Manufacturing" | "Service" | "Projects" | "HR"
}}
"""

        # 3. Generation
        try:
            raw = self.llm.generate(prompt=user_prompt, system_prompt=system_prompt, json_mode=True)
            cleaned = self._clean_json(raw)
            data = json.loads(cleaned)

            return FitGapResult(
                req_id=req_id,
                requirement=requirement_text,
                status=data.get("status", "UNKNOWN"),
                confidence=data.get("confidence", "Medium"),
                reasoning=data.get("reasoning", data.get("thought_process", "No reasoning.")),
                evidence=", ".join(list(set(doc_references))[:3]),
                suggested_module=data.get("suggested_module", "General")
            )
        except Exception as e:
            logger.error(f"Analysis error for {req_id}: {e}")
            return FitGapResult(req_id, requirement_text, "ERROR", "Low", str(e), "", "Unknown")
