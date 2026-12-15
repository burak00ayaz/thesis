import io
import unittest
from types import SimpleNamespace
from contextlib import redirect_stderr

import torch

from lexical_side_channel.lsc import LexicalSideChannelBaseline, get_lexical_side_channel_method
from lexical_side_channel.span_lsc import DEFAULT_BUDGET, SpanLSC, best_span, fit_span, with_span
from parser import parse_args
from results_db.benchmark_paths import benchmark_results_path
from run_benchmark import model_question


class CharacterTokenizer:
    """One character per token so the delimiter cost is explicit."""

    def encode(self, text, add_special_tokens=False):
        return list(text)


class SpanTests(unittest.TestCase):
    def test_only_ordered_context_boundaries(self):
        # The highest start and end are in the question. The next best pair is reversed.
        start = torch.tensor([1., 100., 2., 8., 0.])
        end = torch.tensor([2., 100., 9., 4., 0.])
        ids = [None, 0, 1, 1, None]
        offsets = [(0, 0), (0, 2), (0, 4), (5, 9), (0, 0)]
        self.assertEqual(best_span(start, end, ids, offsets), (9., 5, 9))
        self.assertIsNone(best_span(start, end, [None, 0], offsets))

    def test_budget_counts_label_and_never_splits_name(self):
        text = "Visit São Paulo."
        q = "Where?"
        cap = len(with_span(q, "São Paulo")) - len(q)
        self.assertEqual(fit_span(text, 5, 15, q, CharacterTokenizer(), cap), "São Paulo")
        self.assertEqual(fit_span(text, 5, 15, q, CharacterTokenizer(), cap - 1), "")
        self.assertEqual(with_span(q, ""), q)

    def test_keep_only_fitting_verbatim_qualifier(self):
        text = "450 BC was the year."
        self.assertEqual(fit_span(text, 0, 3, "When?", CharacterTokenizer(), 30), "450 BC")
        self.assertEqual(fit_span(text, 0, 3, "When?", CharacterTokenizer(), 14), "450")
        self.assertEqual(fit_span("123 of the Old Era.", 0, 3, "When?", CharacterTokenizer(), 30),
                         "123 of the Old Era")

    def test_no_question(self):
        selector = SpanLSC.__new__(SpanLSC)
        with self.assertRaisesRegex(ValueError, "question"):
            selector.process(["test"])

    def test_prompt_and_legacy_prefix(self):
        metadata = {"lexical_side_channel_output": "Nadia", "lexical_side_channel_method": "span_lsc"}
        row = {"ds_question": "Who?", "experiment_specific": metadata}
        self.assertEqual(model_question(row), "Who?\nEvidence: Nadia")
        metadata["lexical_side_channel_method"] = "spacy_lsc"
        self.assertEqual(model_question(row), "Nadia Who?")
        metadata["lexical_side_channel_output"] = ""
        self.assertEqual(model_question(row), "Who?")

    def test_cli_and_evaluation_paths(self):
        argv = ["--model", "pisco", "--dataset", "nq", "--experiment", "fictional_all",
                "--side-channel", "span_lsc"]
        self.assertEqual(parse_args(argv).side_channel_budget, DEFAULT_BUDGET)
        for evaluation in [True, False]:
            args = parse_args(argv + ["--side-channel-budget", "9"], evaluation=evaluation)
            path = benchmark_results_path(args.dataset, args.model, args.experiment,
                                          args.side_channel, budget=args.side_channel_budget)
            self.assertEqual(path.name, "pisco_span_lsc_budget_9.sqlite")

    def test_reject_invalid_settings(self):
        with redirect_stderr(io.StringIO()):
            for method, flag, value in [("none", "budget", "4"), ("gliner_lsc", "budget", "4"),
                                        ("span_lsc", "budget", "0"), ("span_lsc", "rate", "0.1")]:
                with self.assertRaises(SystemExit):
                    parse_args(["--side-channel", method, f"--side-channel-{flag}", value])
        with self.assertRaises(ValueError):
            get_lexical_side_channel_method(LexicalSideChannelBaseline.SPACY_LSC, budget=8)


class WindowTests(unittest.TestCase):
    def test_best_window_and_repeated_context(self):
        class Encoding(dict):
            def sequence_ids(self, index):
                return [None, 0, 1]

        class Reader:
            device = "cpu"

            def __call__(self, input_ids):
                # Window zero has larger absolute logits but lower margin over null.
                scores = torch.tensor([[10., 50., 11.], [1., 50., 9.], [0., 50., 3.]])
                return SimpleNamespace(start_logits=scores, end_logits=scores)

        def encode(questions, texts, **kwargs):
            self.assertEqual(questions, ["Who won?", "Who lost?"])
            self.assertEqual(texts, ["Amy beat Mia", "Amy beat Mia"])
            self.assertTrue(kwargs["return_overflowing_tokens"])
            return Encoding(
                input_ids=torch.ones((3, 3)),
                offset_mapping=torch.tensor([[[0, 0], [0, 3], pair]
                                            for pair in [[9, 12], [0, 3], [9, 12]]]),
                overflow_to_sample_mapping=torch.tensor([0, 0, 1]),
            )

        selector = SpanLSC.__new__(SpanLSC)
        selector.tokenizer = encode
        selector.decoder_tokenizer = CharacterTokenizer()
        selector.budget = 14
        selector.model = Reader()
        self.assertEqual(selector.process_batch([["Amy beat", "Mia"]] * 2, ["Who won", "Who lost?"]),
                         ["Amy", "Mia"])


class ComparisonTests(unittest.TestCase):
    def test_paired_wins_losses_and_rejection_of_missing_pairs(self):
        from experiments.summarize_channels import summarize

        rows = [dict(model="pisco", dataset="nq", experiment="real_answer", id=qid,
                     method=method, tokens=0 if method == "none" else 7,
                     covered=False, correct=ok)
                for method, flags in [("none", [False, True]), ("span_lsc", [True, False])]
                for qid, ok in enumerate(flags)]
        summary = list(summarize(rows, 2))[-1]
        self.assertEqual((summary["wins_vs_none"], summary["losses_vs_none"]), (1, 1))
        self.assertEqual(summary["gain_pp"], 0)
        with self.assertRaises(ValueError):
            list(summarize(rows[:-1], 2))
        with self.assertRaises(ValueError):
            list(summarize(rows * 2, 2))

    def test_replay_drops_whole_spans_and_keeps_pairs(self):
        from experiments.summarize_channels import paired_intervals, replay_cutoffs

        rows = [dict(model="pisco", dataset="nq", experiment="real_answer", id="q1",
                     method=method, tokens=cost, correct=ok, covered=ok)
                for method, cost, ok in [("none", 0, False), ("span_lsc", 8, True)]]
        curve = list(replay_cutoffs(rows))
        self.assertEqual(curve[7]["accuracy_pct"], 0)
        self.assertEqual(curve[8]["accuracy_pct"], 100)
        ci = {r["reference"]: r for r in paired_intervals(rows)}
        self.assertEqual(ci["none"]["gain_pp"], 100)
        self.assertEqual(ci["direct"]["gain_pp"], 0)
