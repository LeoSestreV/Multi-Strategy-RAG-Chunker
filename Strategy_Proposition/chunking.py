from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import PropositionChunkingConfig
from preprocessing import Sentence


@dataclass
class Proposition:
    text: str
    source_sentence_index: int
    embedding: np.ndarray = field(default=None, repr=False)


@dataclass
class Chunk:
    text: str
    start_char: int
    end_char: int
    sentences: list[str] = field(default_factory=list)
    coherence_score: float = 0.0
    atomic_facts: list[str] = field(default_factory=list)
    proposition_count: int = 0


class PropositionChunker:
    """Décompose les phrases en propositions atomiques via LLM en résolvant les pronoms."""

    def __init__(self, config: PropositionChunkingConfig) -> None:
        self.config = config

    @staticmethod
    def _is_valid_proposition(text: str) -> bool:
        text = text.strip()
        if len(text) < 10:
            return False
        if ' ' not in text:
            return False
        stripped = text.strip('.,;:!?-—–()[]"\'« » ')
        if len(stripped) < 5:
            return False
        return True

    def _extract_propositions_batch(self, sentences: list[Sentence], main_subject: str = "le sujet") -> list[Proposition]:
        """Extrait les propositions en forçant le remplacement des pronoms par le nom du sujet."""
        if not sentences:
            return []

        input_data = {str(s.index): s.text for s in sentences}
        
        # Prompt renforcé avec instruction de résolution nominale systématique
        prompt = (
            "Tu es un expert en linguistique et en biographies historiques.\n"
            f"Le sujet principal de ce texte est : {main_subject}.\n\n"
            "MISSION :\n"
            "Décompose les phrases suivantes en propositions atomiques indépendantes.\n\n"
            "RÈGLES CRITIQUES :\n"
            f"1. RÉSOLUTION NOMINALE : Remplace SYSTEMATIQUEMENT tous les pronoms (il, elle, celui-ci, le, lui, son, etc.) par '{main_subject}'.\n"
            "2. AUTONOMIE : Chaque proposition doit être compréhensible si on la lit seule.\n"
            "3. FIDÉLITÉ : Garde le vocabulaire exact de l'auteur, ne résume pas.\n"
            "4. STRUCTURE : [Sujet] + [Verbe] + [Complément].\n\n"
            "EXEMPLE :\n"
            f"Phrase : 'Il mourut à Paris.' -> Propositions : ['{main_subject} mourut à Paris.']\n\n"
            f"DONNÉES À TRAITER :\n{json.dumps(input_data, ensure_ascii=False)}\n\n"
            "Réponds UNIQUEMENT en JSON strict au format : {\"ID\": [\"Prop 1\", \"Prop 2\"]}"
        )

        ollama_base_url = self.config.ollama_base_url.rstrip("/")
        payload = json.dumps({
            "model": self.config.llm_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0}
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{ollama_base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )

        all_props = []
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                response_text = result.get("response", "{}")
                
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                if start != -1 and end > start:
                    batch_results = json.loads(response_text[start:end])
                    for s_idx_str, facts in batch_results.items():
                        try:
                            s_idx = int(s_idx_str)
                            if isinstance(facts, list):
                                for f in facts:
                                    if isinstance(f, str) and self._is_valid_proposition(f):
                                        all_props.append(Proposition(text=f.strip(), source_sentence_index=s_idx))
                        except ValueError: continue
        except Exception as e:
            print(f"Erreur LLM : {e}")
            for s in sentences:
                all_props.append(Proposition(text=s.text, source_sentence_index=s.index))

        return all_props

    def _compute_coherence(self, embeddings: list[np.ndarray]) -> float:
        if len(embeddings) < 2:
            return self.config.default_coherence_score
        sims = [cosine_similarity(embeddings[i].reshape(1, -1), embeddings[i + 1].reshape(1, -1))[0][0] 
                for i in range(len(embeddings) - 1)]
        return float(np.mean(sims))

    def chunk(self, sentences: list[Sentence], embeddings: list[np.ndarray], main_subject: str = "le sujet") -> list[Chunk]:
        """Exécute le chunking en passant le nom du sujet au LLM."""
        if not sentences: return []

        batch_size = 4 
        sentence_batches = [sentences[i:i + batch_size] for i in range(0, len(sentences), batch_size)]
        all_propositions: list[Proposition] = []
        
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            # Notez le passage de main_subject ici
            results = list(executor.map(lambda b: self._extract_propositions_batch(b, main_subject), sentence_batches))
            for res in results: all_propositions.extend(res)

        if not all_propositions: return []

        from embeddings import EmbeddingClient
        emb_client = EmbeddingClient(base_url=self.config.ollama_base_url, max_workers=self.config.max_workers)
        prop_embs = emb_client.get_embeddings_batch([p.text for p in all_propositions])

        for prop, emb in zip(all_propositions, prop_embs): prop.embedding = emb
        valid_props = [p for p in all_propositions if p.embedding is not None]
        
        groups: list[list[Proposition]] = []
        used = set()
        for i, prop in enumerate(valid_props):
            if i in used: continue
            group = [prop]
            used.add(i)
            for j in range(i + 1, len(valid_props)):
                if j in used or len(group) >= self.config.max_propositions_per_chunk: continue
                centroid = np.array([p.embedding for p in group]).mean(axis=0).reshape(1, -1)
                sim = cosine_similarity(centroid, valid_props[j].embedding.reshape(1, -1))[0][0]
                if sim >= self.config.similarity_threshold:
                    group.append(valid_props[j])
                    used.add(j)
            groups.append(group)

        final_chunks = []
        sent_map = {s.index: s for s in sentences}
        emb_map = {s.index: e for s, e in zip(sentences, embeddings) if e is not None}

        for group in groups:
            facts = [p.text for p in group]
            source_indices = sorted(set(p.source_sentence_index for p in group))
            source_sents = [sent_map[idx] for idx in source_indices if idx in sent_map]
            source_embs = [emb_map[idx] for idx in source_indices if idx in emb_map]
            final_chunks.append(Chunk(
                text=" ".join(facts),
                start_char=source_sents[0].start_char if source_sents else 0,
                end_char=source_sents[-1].end_char if source_sents else 0,
                sentences=[s.text for s in source_sents],
                coherence_score=self._compute_coherence(source_embs) if source_embs else 0.0,
                atomic_facts=facts,
                proposition_count=len(facts)
            ))
        return final_chunks