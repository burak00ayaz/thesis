import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from experiments.index_spans import index_passages
from lexical_side_channel.pack_spans import pack
from lexical_side_channel.span_offline import DEFAULT_BUDGET, lookup
from parser import parse_args
from results_db.benchmark_paths import benchmark_results_path
from run_benchmark import main, model_question


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.index = Path(directory.name) / "index.sqlite"
        self.text = "Music by Anne Lee. Sung by Tom."
        self.scores = [((9, 13), .7), ((27, 30), .99)]

    def build(self, budget=DEFAULT_BUDGET):
        with patch("lexical_side_channel.salience.Scorer") as cls, patch(
            "lexical_side_channel.tokens.decoder_tokenizer", return_value=Tokenizer()
        ):
            cls.return_value.score.return_value = [self.scores]
            count = index_passages([self.text, self.text], self.index, budget)
            if count:
                cls.return_value.score.assert_called_once_with([self.text])
            else:
                cls.assert_not_called()
            return count

    def test_selects_by_score_renders_in_passage_order_and_counts_formatting(self):
        self.assertEqual(pack(self.text, self.scores, Tokenizer(), 64),
                         "Entities: (Music by Anne Lee. Sung by Tom)")
        self.assertEqual(pack(self.text, self.scores, Tokenizer(), 25), "Entities: (Sung by Tom)")
        self.assertEqual(pack(self.text, self.scores, Tokenizer(), 24), "")
        self.assertEqual(pack("", [], Tokenizer(), 100), "")

    def test_entities_reserve_names_before_cues(self):
        names = [(9, 17), (27, 30)]
        self.assertEqual(pack(self.text, self.scores, Tokenizer(), 26, names),
                         "Entities: (Anne Lee|Tom)")
        self.assertEqual(pack(self.text, self.scores, Tokenizer(), 64, names),
                         "Entities: (Music by Anne Lee. Sung by Tom)")
        self.build()
        with self.assertRaisesRegex(ValueError, "new index"):
            index_passages([self.text], self.index, packing="entities")

    def test_filter_overlapping_training_passages(self):
        from experiments.train_salience import fingerprints

        passage = "One two three four five six seven eight nine ten eleven twelve."
        keys = set(fingerprints(passage))
        self.assertFalse(keys.isdisjoint(fingerprints("Prefix " + passage.lower() + " Added")))
        self.assertTrue(keys.isdisjoint(fingerprints("Different short passage.")))

    def test_query_independent_lookup_and_reindex(self):
        self.assertEqual(self.build(), 1)
        self.assertEqual(self.build(), 0)
        self.assertEqual(self.build(25), 1)
        stored, config = lookup([self.text, self.text], path=self.index)
        self.assertEqual(config["budget"], DEFAULT_BUDGET)
        self.assertEqual(stored[0], stored[1])
        self.assertEqual(lookup([self.text], 25, self.index)[0], ["Entities: (Sung by Tom)"])
        for question in ("Who sang?", "Who wrote the music?"):
            row = {"ds_question": question, "experiment_specific": {
                "lexical_side_channel_method": "span_offline", "lexical_side_channel_output": stored[0]}}
            self.assertEqual(model_question(row), stored[0] + " " + question)

    def test_misses_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "index_spans"):
            lookup([self.text], path=self.index)
        self.assertFalse(self.index.exists())
        self.build()
        for text, budget in [(self.text + " ", DEFAULT_BUDGET), (self.text, 7)]:
            with self.assertRaisesRegex(ValueError, "Missing passage"):
                lookup([text], budget, self.index)
        with closing(sqlite3.connect(self.index)) as db, db:
            db.execute("UPDATE metadata SET value='stale' WHERE key='version'")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            lookup([self.text], path=self.index)

    def test_cli_and_evaluation(self):
        for evaluation in (False, True):
            args = parse_args(["--model", "xrag", "--dataset", "nq", "--experiment", "fictional_all",
                               "--side-channel", "span_offline"], evaluation=evaluation)
            path = benchmark_results_path(args.dataset, args.model, args.experiment, args.side_channel)
            self.assertEqual(path.name, f"xrag_span_offline_budget_{DEFAULT_BUDGET}.sqlite")
            self.assertEqual(args.side_channel_budget, DEFAULT_BUDGET)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--side-channel-index", "index.sqlite"])

    def test_benchmark_reads_index_without_selector_or_full_passage_in_mistral_control(self):
        self.build()
        entries = [dict(ds="nq", ds_context=self.text, ds_question=q, question_id=str(i),
                        ds_answers=["Tom"], answer_type="person", ent_qid="", wikidata={})
                   for i, q in enumerate(["Who sang?", "Who wrote the music?"])]
        argv = ["--model", "mistral", "--dataset", "nq", "--side-channel", "span_offline",
                "--side-channel-index", str(self.index), "--context-mode", "side-channel-only",
                "--output-db", str(self.index.with_name("predictions.sqlite"))]
        with patch("run_benchmark.parse_args", return_value=parse_args(argv)), patch(
            "run_benchmark.load_benchmark_entries", return_value=entries
        ), patch("lexical_side_channel.tokens.decoder_tokenizer", return_value=Tokenizer()), patch(
            "run_benchmark.ProcessPoolExecutor", side_effect=AssertionError
        ), patch("lexical_side_channel.salience.Scorer", side_effect=AssertionError), patch(
            "run_benchmark.get_model"
        ) as model, redirect_stdout(io.StringIO()):
            main()
        trips = model.return_value.iter_batch_answers.call_args.args[0]
        self.assertEqual([t.question for t in trips], [r["ds_question"] for r in entries])
        self.assertEqual(trips[0].context, lookup([self.text], path=self.index)[0])
        self.assertEqual(trips[0].context, trips[1].context)
