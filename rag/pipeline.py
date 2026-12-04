import time

from config import DEFAULT_TOP_K, MIN_RELEVANCE
from models.schemas import SystemMetrics, Ticket
from rag.analyzer import analyze_ticket
from rag.generator import build_context, generate_resolution
from rag.retriever import KnowledgeRetriever


class RAGPipeline:
    def __init__(
        self,
        retriever: KnowledgeRetriever,
        top_k: int = DEFAULT_TOP_K,
        min_relevance: float = MIN_RELEVANCE,
        llm_client=None,
        metrics: SystemMetrics | None = None,
        training_data: list[dict] | None = None,
    ):
        self.retriever = retriever
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.llm_client = llm_client
        self.metrics = metrics if metrics is not None else SystemMetrics()
        self.training_data = list(training_data or [])

    def _select_training_examples(self, ticket: Ticket) -> list[dict]:
        if not self.training_data:
            return []
        same_category = [
            row
            for row in self.training_data
            if str(row.get("category", "")).strip().lower() == ticket.category.strip().lower()
        ]
        return (same_category or self.training_data)[:3]

    def run(self, ticket: Ticket) -> dict:
        start_time = time.perf_counter()
        workflow_status = {
            "ticket_analysis": "pending",
            "knowledge_retrieval": "pending",
            "context_augmentation": "pending",
            "response_generation": "pending",
        }

        analysis = analyze_ticket(ticket)
        workflow_status["ticket_analysis"] = "completed"

        retrieved_docs = self.retriever.search(
            query=analysis.query,
            top_k=self.top_k,
        )
        retrieved_docs = [
            doc for doc in retrieved_docs if doc.score >= self.min_relevance
        ]
        workflow_status["knowledge_retrieval"] = "completed"

        context = build_context(retrieved_docs)
        workflow_status["context_augmentation"] = "completed"

        training_examples = self._select_training_examples(ticket)
        gen_result = generate_resolution(
            ticket=ticket,
            retrieved_docs=retrieved_docs,
            llm_client=self.llm_client,
            training_examples=training_examples,
        )
        workflow_status["response_generation"] = "completed"

        elapsed = round(time.perf_counter() - start_time, 4)
        self.metrics.record_response_time(elapsed)

        return {
            "ticket": ticket,
            "analysis": analysis,
            "retrieved_documents": retrieved_docs,
            "context": context,
            "resolution": gen_result["resolution"],
            "status": gen_result["status"],
            "workflow_status": workflow_status,
            "elapsed_seconds": elapsed,
            "metrics": {
                "retrieval_accuracy": self.metrics.retrieval_accuracy,
                "resolution_rate": self.metrics.resolution_rate,
                "average_response_time": self.metrics.average_response_time,
            },
        }