"""Tests unitaires sans modèle, corpus ni GPU : python -m unittest test_extension."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import extension as e
from retrieval_extension import Retrieval


def appel(**kw):
    return {"tokens_entree": 10, "tokens_sortie": 2, "duree_s": .1, **kw}


class FakeLLM:
    nom = "fake"
    def __call__(self, prompt, max_tokens):
        return appel(sortie="S")


class FakeMoteur:
    def search(self, query, k, mode):
        return [{"source_id": query, "passage": "texte", "score": 1.0}]


class TestExtension(unittest.TestCase):
    def setUp(self):
        self.q = {"id": "q1", "question": "Question", "options": dict(zip("ABCD", "abcd")), "corrige": "B"}
        def answer(llm, q, p):
            self.assertNotIn("corrige", q)
            return appel(lettre="A" if len(p)==1 else "B")
        self.api = SimpleNamespace(
            answer=answer,
            reformulate=lambda llm,q: appel(requete="new"),
            verify=lambda llm,q,l,p: appel(verdict="PARTIELLE"),
            PROMPT_VERIFY="{passages} {question} {options} {lettre} {texte} Reply in exactly this format:",
            fmt_passages=lambda p: str(p), fmt_options=lambda o: str(o),
        )

    def test_politique_et_couts(self):
        t = e.episode(FakeLLM(), FakeMoteur(), self.q, "bm25:3:question", self.api,
                      appel(lettre="B"), 13, 0)
        m = t["methodes"]
        self.assertEqual(m["llm_seul"]["recherches"], 0)
        self.assertEqual(m["arret_strict"]["reponse"], "B")
        self.assertEqual(m["arret_strict"]["tokens"], 48)
        self.assertEqual(m["arret_partiel"]["reponse"], "A")
        self.assertEqual(m["arret_compact"]["recherches"], 1)
        self.assertEqual(m["arret_compact"]["tokens"], 24)
        self.assertEqual(m["arret_aleatoire"]["tokens"], m["deux_tours_fixes"]["tokens"])
        self.assertEqual(m["deux_tours_fixes"]["tokens"], 36)
        self.assertEqual(m["deux_tours_sans_answer1"]["tokens"], 24)
        self.assertNotIn("passage", t["tour1"]["sources"][0])
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            rows = e.analyser([t], Path(d), t["config"])
            by = {r["methode"]:r for r in rows}
            self.assertEqual(by["arret_strict"]["corrections_vs_rag"], 1)
            self.assertEqual(by["arret_partiel"]["corrections_vs_rag"], 0)
            self.assertTrue((Path(d)/"comparaison.csv").exists())
            self.assertTrue((Path(d)/"verificateurs.csv").exists())

    def test_invalides(self):
        a1, a2, rf = appel(lettre=None), appel(lettre="B"), appel(requete="new")
        m = e.politique(a1, a2, rf, None, {"SOUTENUE"}, True, 2)
        self.assertEqual(m["reponse"], "B")
        self.assertEqual(m["appels_llm"], 3)
        v = appel(verdict=None)
        m = e.politique(appel(lettre="A"), a2, rf, v, {"SOUTENUE"}, True, 2)
        self.assertEqual(m["appels_llm"], 4)
        self.assertEqual(m["reponse"], "B")

    def test_config_aleatoire(self):
        self.assertEqual(e.parse_config("bm25:5:options"), ("bm25",5,"options"))
        with self.assertRaises(ValueError):
            e.parse_config("bm25:0:question")
        self.assertFalse(e.random_stop("id",1,0))
        self.assertTrue(e.random_stop("id",1,1))
        self.assertEqual(e.random_stop("id",1,.5), e.random_stop("id",1,.5))
        self.assertEqual(e.requete_initiale(self.q, "options"), "Question\na\nb\nc\nd")

    def test_reclassement(self):
        m = Retrieval(None)
        passages = [{"source_id": str(i), "passage":"x", "score":3-i} for i in range(3)]
        m._candidats_scores = lambda q: list(zip(passages,[.1,.8,.9]))
        self.assertEqual([p["source_id"] for p in m.search("q",2,"medcpt-rerank")], ["2","1"])
        self.assertEqual(len(m.search("q",2,"hybrid-rerank")),2)
        self.assertEqual(len(m.search("q",9,"hybrid-rerank")),3)

    def test_compact_top1_et_absence_corrige(self):
        prompts = []
        def fake_llm(prompt, max_tokens):
            prompts.append(prompt)
            return appel(sortie="P")
        p = [{"passage":"PREMIER"}, {"passage":"SECOND"}]
        r = e.verify_compact(fake_llm, self.q, "A", p[:1], self.api)
        self.assertEqual(r["verdict"], "PARTIELLE")
        self.assertIn("PREMIER", prompts[0])
        self.assertNotIn("SECOND", prompts[0])
        self.assertNotIn("corrige", prompts[0])

    def test_analyses_appariees(self):
        t = e.episode(FakeLLM(), FakeMoteur(), self.q, "bm25:3:question", self.api,
                      appel(lettre="B"), 13, 0)
        t2 = {**t, "config":"bm25:5:question", "question_id":"autre"}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                e.analyser([t, t2], Path(d), t["config"])
        self.assertEqual(e.bootstrap([0,0]), (0,0))
        self.assertEqual(e.bootstrap([1,1]), (1,1))


if __name__ == "__main__":
    unittest.main()
