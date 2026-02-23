from dataclasses import asdict
from config import PropositionChunkingConfig
from preprocessing import Preprocessor
from embeddings import EmbeddingClient
from chunking import PropositionChunker, Chunk

class Pipeline:
    def __init__(self, config: PropositionChunkingConfig = None):
        self.config = config or PropositionChunkingConfig()
        self.preprocessor = Preprocessor(self.config.spacy_model)
        self.embedder = EmbeddingClient(
            model=self.config.embedding_model,
            base_url=self.config.ollama_base_url,
            max_workers=self.config.max_workers
        )
        self.chunker = PropositionChunker(self.config)

    def run(self, raw_text: str, main_subject: str = None) -> list[Chunk]:
        sentences = self.preprocessor.process(raw_text)
        
        # Heuristique : Si aucun sujet n'est passé, on prend le début de la première phrase
        # Utile pour les biographies de l'Académie Royale où le nom est au début.
        if not main_subject and sentences:
            # On prend tout ce qui précède une virgule ou une parenthèse dans la 1ère phrase
            first_sent = sentences[0].text
            main_subject = first_sent.split(',')[0].split('(')[0].strip()

        texts = [s.text for s in sentences]
        embeddings = self.embedder.get_embeddings_batch(texts)
        
        # Passage du sujet au chunker
        chunks = self.chunker.chunk(sentences, embeddings, main_subject=main_subject)
        return chunks

    @staticmethod
    def _clean_chunk_dict(d: dict) -> dict:
        if "sentences" in d:
            d["sentences"] = [s for s in d["sentences"] if isinstance(s, str) and len(s.strip()) > 1]
        if "atomic_facts" in d:
            d["atomic_facts"] = [f for f in d["atomic_facts"] if isinstance(f, str) and len(f.strip()) > 10]
            d["proposition_count"] = len(d["atomic_facts"])
        return d

    def run_to_dict(self, raw_text: str, main_subject: str = None) -> list[dict]:
        chunks = self.run(raw_text, main_subject=main_subject)
        return [self._clean_chunk_dict(asdict(c)) for c in chunks]