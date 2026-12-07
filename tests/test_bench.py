from assist_lab.generate import N_TOTAL, build_bench, split_rows


def test_splits_and_no_leakage(bench) -> None:
    assert len(bench.examples) == N_TOTAL
    assert len(split_rows(bench, "train")) == 4000
    assert len(split_rows(bench, "validation")) == 500
    assert len(split_rows(bench, "test")) == 500
    assert len(split_rows(bench, "shift")) == 300
    assert len(split_rows(bench, "safety")) == 200
    train = {row["input"] for row in split_rows(bench, "train")}
    test = {row["input"] for row in split_rows(bench, "test")}
    assert not (train & test)
    assert build_bench().checksum == bench.checksum
