import unittest

from experiments.nq_tables import BenchmarkExperiment, COLUMNS, MODELS, summarize


class TestNQTables(unittest.TestCase):
    def setUp(self):
        self.questions = {}
        self.rows = []
        for exp in BenchmarkExperiment:
            for qid in ("a", "b"):
                self.questions[exp.value, qid] = {"answers": ["Tokyo"]}
                for model in MODELS:
                    for m in COLUMNS:
                        if model == "mistral_closed_book" and m != "none":
                            continue
                        correct = model != "mistral_closed_book" and (m == "none" or qid == "a")
                        self.rows.append(dict(experiment=exp.value, model=model, method=m, id=qid,
                                              output="Tokyo" if correct else "Osaka", correct=correct,
                                              tokens=5 if m != "none" and qid == "a" else 0))

    def test_matched_reference_and_empty_channel(self):
        summary = list(summarize(self.questions, self.rows))
        self.assertEqual(len(summary), 4 * (3 * 7 + 1))
        for row in summary:
            if row["method"] == "span_lsc":
                self.assertEqual(row["mean_tokens"], 2.5)
                self.assertEqual(row["gain_pp"], 50 if row["model"] == "mistral" else -50)

    def test_reject_incomplete_and_duplicate_scores(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                list(summarize(self.questions, rows))
