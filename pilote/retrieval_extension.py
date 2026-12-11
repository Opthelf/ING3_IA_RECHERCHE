"""Variantes de retrieval sur le corpus du pilote, sans nouvelle dépendance.

MedCPT est un reclassement des candidats BM25 (pas une recherche dense globale).
Le score hybride utilise la fusion de rangs RRF, pas une somme de scores bruts.
"""
from functools import lru_cache


class Retrieval:
    def __init__(self, bm25, candidats=30, device="cpu"):
        self.bm25 = bm25
        self.candidats = candidats
        self.device = device
        self.encodeurs = None

    def _charger(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible pour MedCPT")
        noms = ("ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder")
        self.encodeurs = tuple(
            (AutoTokenizer.from_pretrained(n), AutoModel.from_pretrained(n).to(self.device).eval())
            for n in noms
        )

    def _encode(self, textes, article=False):
        import torch
        if self.encodeurs is None:
            self._charger()
        tok, model = self.encodeurs[int(article)]
        if article:
            # Le corpus expose des extraits, pas des titres d'articles : paire
            # titre vide / passage, adaptation déclarée au domaine des manuels.
            batch = tok([""]*len(textes), textes, padding=True, truncation=True,
                        max_length=512, return_tensors="pt")
        else:
            batch = tok(textes, padding=True, truncation=True, max_length=64, return_tensors="pt")
        with torch.inference_mode():
            return model(**batch.to(self.device)).last_hidden_state[:, 0, :].float().cpu()

    @lru_cache(maxsize=256)
    def _candidats_scores(self, query):
        passages = self.bm25.search(query, self.candidats)
        if not passages:
            return []
        q = self._encode([query])[0]
        scores = []
        for debut in range(0, len(passages), 16):
            lot = passages[debut:debut+16]
            emb = self._encode([p["passage"] for p in lot], article=True)
            scores.extend((emb @ q).tolist())
        return [(p, float(s)) for p, s in zip(passages, scores)]

    def search(self, query, k, mode="bm25"):
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode not in ("medcpt-rerank", "hybrid-rerank"):
            raise ValueError(mode)
        candidats = self._candidats_scores(query)
        dense = sorted(range(len(candidats)), key=lambda i: (-candidats[i][1], i))
        if mode == "medcpt-rerank":
            return [{**candidats[i][0], "score": candidats[i][1]} for i in dense[:k]]
        rangs = {i: r for r, i in enumerate(dense, 1)}
        scores = {i: 1/(60+i+1) + 1/(60+rangs[i]) for i in range(len(candidats))}
        ordre = sorted(scores, key=lambda i: (-scores[i], i))
        return [{**candidats[i][0], "score": scores[i]} for i in ordre[:k]]
