from assist_lab.classify import evaluate_split, train_e01


def test_tfidf_baseline_is_not_called_an_llm(bench) -> None:
    pipe, val = train_e01(bench)
    test = evaluate_split(pipe, bench, "test")
    assert val["not_a_finetuned_llm"] is True
    assert test["model"] == "tfidf_logistic_regression"
    assert test["n"] == 500
    assert test["f1_macro"] >= 0.9
