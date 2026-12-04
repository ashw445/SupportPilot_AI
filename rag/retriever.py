import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models.schemas import RetrievedDocument


def _format_training_doc(record: dict, idx: int) -> dict:
    title = str(
        record.get("title") or record.get("subject") or f"Training Example #{idx + 1}"
    ).strip()
    description = str(record.get("description") or record.get("text") or "").strip()
    category = str(record.get("category") or "Training Data").strip()
    resolution = str(
        record.get("resolution")
        or record.get("solution")
        or record.get("answer")
        or description
    ).strip()

    content = f"Issue: {description}\nResolution / Expected Output: {resolution}".strip()
    return {
        "id": str(record.get("id") or f"TRAIN-{idx + 1}"),
        "title": title,
        "category": f"Training ({category})",
        "content": content,
    }


class KnowledgeRetriever:
    def __init__(
        self,
        documents: list[dict],
        training_data: list[dict] | None = None,
    ):
        combined_docs: list[dict] = list(documents or [])
        for idx, item in enumerate(training_data or []):
            combined_docs.append(_format_training_doc(item, idx))

        if not combined_docs:
            raise ValueError("Knowledge base and training data cannot both be empty.")

        self.documents = combined_docs
        self.training_data = list(training_data or [])
        self.texts = [
            f"{doc.get('title', '')} {doc.get('category', '')} {doc.get('content', '')}"
            for doc in self.documents
        ]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.document_vectors = self.vectorizer.fit_transform(self.texts)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> list[RetrievedDocument]:
        if not query or not query.strip() or top_k <= 0:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.document_vectors)[0]
        ranked_indices = scores.argsort()[::-1]

        results: list[RetrievedDocument] = []
        for index in ranked_indices[:top_k]:
            score = float(scores[index])
            if score <= min_score:
                continue

            doc = self.documents[index]
            results.append(
                RetrievedDocument(
                    id=str(doc.get("id", "")),
                    title=str(doc.get("title", "")),
                    category=str(doc.get("category", "General")),
                    content=str(doc.get("content", "")),
                    score=round(score, 4),
                )
            )

        return results


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    kb_path = base_dir.parent / "data" / "knowledge_base.json"
    if not kb_path.exists():
        kb_path = base_dir / "knowledge_base.json"

    train_path = base_dir.parent / "data" / "training_data.json"
    if not train_path.exists():
        train_path = base_dir / "training_data.json"

    with kb_path.open("r", encoding="utf-8") as f:
        knowledge_base = json.load(f)

    training_records = []
    if train_path.exists():
        with train_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                training_records = loaded

    retriever = KnowledgeRetriever(knowledge_base, training_data=training_records)
    results = retriever.search("VPN connection timeout on corporate network", top_k=3)

    for result in results:
        print(f"{result.id} | {result.title} (score: {result.score})")