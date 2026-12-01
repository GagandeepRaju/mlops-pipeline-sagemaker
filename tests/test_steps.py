"""Tests of the code that runs inside the pipeline's jobs."""

import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import inference
import prepare
from common import FEATURES, LEAKY, TARGET, add_period, drift, period_labels, profile, validate
from pipeline.local import run


# --- Validation ------------------------------------------------------------------


def test_good_data_passes_validation(raw):
    assert validate(raw) == []


@pytest.mark.parametrize(
    "damage, expected",
    [
        (lambda d: d.drop(columns=["euribor3m"]), "missing columns: euribor3m"),
        (lambda d: d.assign(age=200), "age has values outside"),
        (lambda d: d.assign(y="maybe"), "values other than yes/no"),
        (lambda d: d.assign(y="no"), "only one class"),
        (lambda d: d.assign(campaign="many"), "campaign is not numeric"),
        (lambda d: d.assign(month="smarch"), "month has unexpected values"),
        (lambda d: d.head(50), "only 50 rows"),
    ],
)
def test_damaged_data_is_caught(raw, damage, expected):
    assert any(expected in problem for problem in validate(damage(raw)))


def test_invalid_data_stops_the_step_and_leaves_a_report(raw, tmp_path):
    (tmp_path / "in").mkdir()
    raw.assign(y="maybe").to_csv(tmp_path / "in" / "data.csv", sep=";", index=False)
    with pytest.raises(SystemExit, match="failed validation"):
        prepare.run(tmp_path / "in", tmp_path / "out", 0, 0.15, 0.15)
    report = json.loads((tmp_path / "out" / "report" / "data_report.json").read_text())
    assert report["valid"] is False and report["problems"]


# --- Periods and splits ------------------------------------------------------------


def test_periods_follow_the_months_and_years_roll_over():
    data = add_period(pd.DataFrame({"month": ["nov", "nov", "dec", "mar", "mar", "apr"]}))
    assert data["period"].tolist() == [1, 1, 2, 3, 3, 4]
    assert period_labels(data) == {1: "Nov 2008", 2: "Dec 2008", 3: "Mar 2009", 4: "Apr 2009"}


def test_a_row_keeps_its_split_as_more_data_arrives():
    early = prepare.assign_split(np.arange(1000), 0.15, 0.15)
    later = prepare.assign_split(np.arange(5000), 0.15, 0.15)
    assert (early == later[:1000]).all()
    shares = pd.Series(later).value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.02)
    assert shares["test"] == pytest.approx(0.15, abs=0.02)


def test_prepared_files_leave_out_the_call_duration(local_run, tmp_path_factory):
    work = local_run["model"].parents[1]
    train = pd.read_csv(work / "prepared" / "train" / "train.csv")
    assert list(train.columns) == FEATURES + [TARGET]
    assert not set(LEAKY) & set(train.columns)


def test_data_through_cuts_the_data_at_a_period(raw_dir, tmp_path):
    report = prepare.run(raw_dir, tmp_path / "out", 3, 0.15, 0.15)
    assert report["data_through"] == {"period": 3, "label": "Jul 2008", "of_periods": 8}
    assert report["rows_used"] == 3 * 751  # the synthetic months have 751 rows each
    assert sum(split["rows"] for split in report["splits"].values()) == 3 * 751


# --- Drift ------------------------------------------------------------------------


def test_drift_is_near_zero_for_the_same_distribution_and_large_for_a_shifted_one(raw):
    stable = raw[raw["month"].isin(["may", "jun", "jul", "aug"])]
    reference = profile(stable.iloc[::2])
    same = drift(reference, stable.iloc[1::2])
    shifted = drift(reference, raw[raw["month"].isin(["mar", "apr"])])
    assert max(same[name] for name in ("age", "job", "euribor3m")) < 0.1
    assert shifted["euribor3m"] > 0.25 and shifted["contact"] > 0.25
    assert shifted["age"] < 0.1  # age did not change, and is not flagged


def test_the_data_report_flags_what_moved(local_run):
    report = local_run["data"]["drift"]
    assert "euribor3m" in report["features_over_0_25"]
    assert "age" not in report["features_over_0_25"]
    assert report["newest"]["yes_rate"] > report["earlier"]["yes_rate"]


# --- Training and evaluation --------------------------------------------------------


def test_the_model_learns_the_signal(local_run):
    evaluation = local_run["evaluation"]
    assert evaluation["challenger"]["auc"] > 0.7
    assert evaluation["champion"] is None
    assert evaluation["gate"] == {"auc": evaluation["challenger"]["auc"], "auc_margin_over_champion": 0.0}
    assert 0 < evaluation["challenger"]["threshold"] < 1


def test_the_model_archive_holds_what_the_endpoint_needs(local_run):
    with tarfile.open(local_run["model"]) as tar:
        assert sorted(tar.getnames()) == ["model.joblib", "model_info.json"]


def test_the_training_script_runs_the_way_the_pipeline_calls_it(local_run, tmp_path):
    """As a processing job: folders in, model.tar.gz and a readable report out."""
    import subprocess
    import sys

    prepared = local_run["model"].parents[1] / "prepared"
    done = subprocess.run(
        [sys.executable, str(Path(prepare.__file__).with_name("train.py")), "--train", str(prepared / "train"), "--validation", str(prepared / "validation"),
         "--model-dir", str(tmp_path / "model"), "--report-dir", str(tmp_path / "report"), "--max-iter", "20"],
        capture_output=True, text=True, check=True,
    )
    assert "validation_auc=" in done.stdout
    assert [file.name for file in (tmp_path / "model").iterdir()] == ["model.tar.gz"]
    with tarfile.open(tmp_path / "model" / "model.tar.gz") as tar:
        assert sorted(tar.getnames()) == ["model.joblib", "model_info.json"]
    assert json.loads((tmp_path / "report" / "model_info.json").read_text())["hyperparameters"]["max_iter"] == 20


def test_a_retrained_model_is_compared_with_the_one_in_production(raw_dir, tmp_path):
    csv = raw_dir / "bank-additional-full.csv"
    old = run(csv, tmp_path / "old", data_through=4)  # trained before the late months existed
    new = run(csv, tmp_path / "new", data_through=0, champion=old["model"])
    evaluation = new["evaluation"]
    assert evaluation["champion"] is not None
    assert evaluation["gate"]["auc_margin_over_champion"] == pytest.approx(
        evaluation["challenger"]["auc"] - evaluation["champion"]["auc"], abs=1e-4
    )
    assert evaluation["gate"]["auc_margin_over_champion"] > 0  # the newer data helps


# --- Serving ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def served(local_run, tmp_path_factory):
    folder = tmp_path_factory.mktemp("served")
    with tarfile.open(local_run["model"]) as tar:
        tar.extractall(folder)
    return inference.model_fn(str(folder))


def customer(**changes):
    base = {
        "age": 41, "job": "technician", "marital": "married", "education": "high.school", "default": "no",
        "housing": "yes", "loan": "no", "contact": "cellular", "month": "may", "day_of_week": "tue",
        "campaign": 2, "pdays": 999, "previous": 0, "poutcome": "nonexistent", "emp.var.rate": 1.1,
        "cons.price.idx": 93.99, "cons.conf.idx": -36.4, "euribor3m": 4.86, "nr.employed": 5191.0,
    }
    return {**base, **changes}


def ask(served, instances):
    frame = inference.input_fn(json.dumps({"instances": instances}), "application/json")
    body, content_type = inference.output_fn(inference.predict_fn(frame, served), "application/json")
    assert content_type == "application/json"
    return json.loads(body)


def test_the_endpoint_code_scores_customers(served):
    answer = ask(served, [customer(), customer(job="student", poutcome="success")])
    low, high = (prediction["probability"] for prediction in answer["predictions"])
    assert 0 <= low < high <= 1
    assert answer["predictions"][1]["will_subscribe"] == (high >= answer["threshold"])


def test_an_unseen_category_and_numbers_sent_as_text_still_work(served):
    answer = ask(served, [customer(job="astronaut", age="41", euribor3m="4.86")])
    assert 0 <= answer["predictions"][0]["probability"] <= 1


@pytest.mark.parametrize(
    "body, message",
    [
        (json.dumps({"instances": []}), "at least one customer"),
        (json.dumps({"instances": [{"age": 41}]}), "Missing fields"),
        (json.dumps({"instances": [customer(age="old")]}), "old"),
        (json.dumps({"instances": [customer()] * 501}), "At most 500"),
    ],
)
def test_bad_requests_are_refused_with_a_reason(body, message):
    with pytest.raises(ValueError, match=message):
        inference.input_fn(body, "application/json")


def test_other_content_types_are_refused():
    with pytest.raises(ValueError, match="Unsupported content type"):
        inference.input_fn("a,b", "text/csv")


def test_serving_code_lists_the_same_features_as_training():
    # inference.py is shipped on its own, so it carries its own copy of the lists.
    import common

    assert inference.CATEGORICAL == common.CATEGORICAL and inference.NUMERIC == common.NUMERIC
