import pandas as pd

from bbl.corrections import corrected_right, load_corrections, question_of


def test_question_of_strips_the_capture():
    assert question_of("TableVQA-vwtq-3-1413") == "TableVQA-vwtq-1413"
    assert question_of("TableVQA-vwtq-1413") == "TableVQA-vwtq-1413"


def test_corrections_file_is_well_formed():
    c = load_corrections()
    assert set(c.kind) <= {"wrong_label", "wrong_photo"}
    assert (c.corrected_answer[c.kind == "wrong_label"] != "").all()
    assert (c.evidence != "").all()


def test_wrong_label_is_rescored_and_wrong_photo_removed():
    scored = pd.DataFrame({
        "prediction": ["Marlboro", "Newport", "anything"],
        "answer": ["Newport", "Newport", "x"],
        "score_format_robust": [0.0, 1.0, 0.0],
    }, index=["ChartQA-test_augmented-1-1390", "ChartQA-test_augmented-2-1390", "TableVQA-vwtq-3-1413"])
    right, removed = corrected_right(scored)
    assert right.tolist() == [True, False, False]
    assert removed.tolist() == [False, False, True]
