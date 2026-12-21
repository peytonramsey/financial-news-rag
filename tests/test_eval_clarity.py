"""Regression test: the clarity gate against the hand-labeled query set in eval/."""

from eval.run_eval import clarity_eval


def test_clarity_gate_matches_hand_labels():
    summary = clarity_eval()["summary"]
    assert summary["queries"] == 40
    # Every query currently matches its label; allow at most one regression before failing.
    assert summary["clear_questions_blocked"] + summary["vague_questions_let_through"] <= 1
