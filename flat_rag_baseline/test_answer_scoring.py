"""Tests for answer_scoring.py. Run from flat_rag_baseline/:  python -m pytest test_answer_scoring.py"""
from pathlib import Path

import pandas as pd
import pytest

from answer_scoring import bleu1, evaluate_answers, f1_score, score_answer, summarize, score
from evaluate import load_questions

DATA = Path(__file__).resolve().parent / "data" / "locomo10.json"


# ---------------------------------------------------------------- F1
def test_exact_match():
    assert score_answer("7 May 2023", "7 May 2023", "temporal") == {"f1": 1.0, "bleu1": 1.0}


def test_case_punctuation_and_articles_ignored():
    assert f1_score("The Beach!", "beach") == 1.0
    assert f1_score("a dog and a cat", "dog, cat") == 1.0


def test_stemming():
    assert f1_score("painting sunsets", "painted sunset") == 1.0


def test_partial_overlap():
    # pred tokens: she went to beach (4), gold: beach (1) -> P=1/4, R=1, F1=0.4
    assert f1_score("she went to the beach", "beach") == pytest.approx(0.4)


def test_no_overlap_and_empty():
    assert f1_score("mountains", "beach") == 0.0
    assert f1_score("", "beach") == 0.0


def test_multi_hop_splits_on_commas():
    # each gold part takes its best-matching predicted part: London 1, Paris 1, Rome 0
    assert score_answer("Paris, London", "London, Paris, Rome", "multi-hop")["f1"] == pytest.approx(2 / 3)


def test_open_domain_gold_cut_at_semicolon():
    assert score_answer("likely yes", "Likely yes; she said she loves it", "open-domain")["f1"] == 1.0


def test_numeric_gold_answer():
    assert score_answer("2022", 2022, "temporal")["f1"] == 1.0


# ---------------------------------------------------------- adversarial
@pytest.mark.parametrize("pred,expected", [
    ("Not mentioned in the conversation", 1.0),
    ("No information available", 1.0),
    ("She went to Paris", 0.0),
    ("", 0.0),
])
def test_adversarial_rewards_abstaining(pred, expected):
    assert score_answer(pred, "Paris", "adversarial") == {"f1": expected, "bleu1": None}


def test_unknown_category_rejected():
    with pytest.raises(ValueError):
        score_answer("x", "x", "temporal-reasoning")


# --------------------------------------------------------------- BLEU-1
def test_bleu1():
    assert bleu1("beach", "beach") == 1.0
    assert bleu1("she went to the beach", "beach") == pytest.approx(0.25)  # 1 of 4 unigrams, no brevity penalty
    assert bleu1("", "beach") == 0.0


# ------------------------------------------------- whole predictions file
QUESTIONS = pd.DataFrame([
    {"conversation_id": "c1", "qa_index": 0, "category": "single-hop", "question": "Q0?", "answer": "beach"},
    {"conversation_id": "c1", "qa_index": 1, "category": "temporal", "question": "Q1?", "answer": "May 2023"},
    {"conversation_id": "c1", "qa_index": 2, "category": "adversarial", "question": "Q2?", "answer": "Paris"},
    {"conversation_id": "c2", "qa_index": 0, "category": "single-hop", "question": "Q3?", "answer": "dog"},
])


def test_evaluate_answers_csv(tmp_path):
    p = tmp_path / "predictions_test.csv"
    pd.DataFrame([
        {"conversation_id": "c1", "qa_index": 0, "prediction": "the beach"},
        {"conversation_id": "c1", "qa_index": 1, "prediction": "May 2023"},
        {"conversation_id": "c1", "qa_index": 2, "prediction": "Not mentioned in the conversation"},
    ]).to_csv(p, index=False)
    scored, summary = evaluate_answers(p, QUESTIONS)
    assert list(scored.f1) == [1.0, 1.0, 1.0]           # c2 isn't in the file, so it isn't scored
    assert summary.loc["ALL (excl. adversarial)", "questions"] == 2
    assert summary.loc["ALL (excl. adversarial)", "f1"] == 100.0
    assert summary.loc["adversarial", "f1"] == 100.0


def test_evaluate_answers_jsonl(tmp_path):
    p = tmp_path / "predictions_test.jsonl"
    p.write_text('{"conversation_id": "c2", "qa_index": 0, "prediction": "a dog"}\n', encoding="utf-8")
    scored, _ = evaluate_answers(p, QUESTIONS)
    assert list(scored.f1) == [1.0]


def test_missing_prediction_scores_zero(capsys):
    preds = pd.DataFrame([{"conversation_id": "c1", "qa_index": 0, "prediction": "beach"}])
    scored = score(preds, QUESTIONS)
    assert len(scored) == 3 and list(scored.f1) == [1.0, 0.0, 0.0]
    assert "2 questions have no prediction" in capsys.readouterr().out
    assert summarize(scored).loc["ALL (excl. adversarial)", "f1"] == 50.0


def test_misaligned_question_text_rejected():
    preds = pd.DataFrame([{"conversation_id": "c1", "qa_index": 0, "prediction": "x", "question": "Q1?"}])
    with pytest.raises(ValueError, match="don't match"):
        score(preds, QUESTIONS)


def test_duplicate_predictions_rejected():
    preds = pd.DataFrame([{"conversation_id": "c1", "qa_index": 0, "prediction": "x"}] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        score(preds, QUESTIONS)


@pytest.mark.parametrize("raw,expected", [
    ("DATE: 8 May, 2023", "8 May, 2023"),
    ("Short answer: Not mentioned in the conversation", "Not mentioned in the conversation"),
    ("(b)", "Paris"),
    ("b. Paris", "Paris"),
    ("Better late than never", "Better late than never"),   # starts with "b" but isn't a choice
])
def test_resolve_choice_cleans_replies(raw, expected):
    from generate_answers import resolve_choice
    assert resolve_choice(raw, ["Not mentioned in the conversation", "Paris"]) == expected


def test_gold_answers_score_perfectly_on_real_data():
    """Every gold answer scored against itself gets F1 = 1 (adversarial: the abstain phrase;
    open-domain: the gold up to its first ';', since the reasoning after it isn't scored)."""
    qs = load_questions(DATA, conversations=["conv-26"])

    def ideal(answer, category):
        if category == "adversarial":
            return "Not mentioned in the conversation"
        return str(answer).split(";")[0] if category == "open-domain" else str(answer)

    preds = qs[["conversation_id", "qa_index"]].assign(
        prediction=[ideal(a, c) for a, c in zip(qs.answer, qs.category)])
    scored = score(preds, qs)
    assert len(scored) == 199
    assert scored.f1.min() == 1.0
