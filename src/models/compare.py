"""Champion vs challenger: should a newly trained version replace @production?

Workflow 5 runs it right after training:
    python -m src.models.compare --challenger-version N --champion-alias production

Exit code: 0 = the challenger wins (also when there is no champion yet),
1 = keep the champion, anything else = error. The last line printed is a
one-line reason (workflow 5 shows it in the job summary).

The rule is built around train.py's refit: the registered challenger was refit
on every month, its test months included, so it can't be scored on any
labelled data fairly. Instead:

1. The challenger is judged by the predictions its pre-refit model made on the
   test window (train.py logs them as TEST_WINDOW_ARTIFACT).
2. The champion is scored on the same flights, but only those in months after
   the newest month it was trained on (its `final_train_months`). Both models
   are scored on exactly those flights, so the comparison is like for like.
3. The challenger wins if there are at least --min-samples such flights, its
   macro-F1 is at least champion + --margin, and its worst airline / origin
   subgroup macro-F1 (groups with >= --min-subgroup-samples flights) is not
   more than --max-subgroup-drop below the champion's.
4. No months the champion hasn't seen, or too few flights: fall back to the
   test windows both runs logged, if they cover the same months. Each was
   predicted by its pre-refit model, trained on data up to the same month, so
   that is like for like too (it is how a code change is judged). Here the
   challenger must be clearly better, macro-F1 >= champion + --same-window-margin
   (default +0.005, above the ~0.004 a data update alone moves it), with the same
   subgroup check on each model's own window. A retrain on the same data can't
   pass it by noise. Different test months, or no window for the champion ->
   keep the champion.

The default margin is negative (non-inferiority): the challenger only has to
be no more than 0.01 worse. Its pre-refit model never saw the test window (the
newest months), so after a new round it has learned from *less* recent data
than the champion and can rarely be strictly better. What retraining adds is
the refit on those newest months, and there is no later labelled data to score
that yet. The check guards against a worse model, not for a proven gain.

The decision is also saved as tags on the challenger version (compare_*).
"""

import argparse
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.split import month_index, month_label
from src.models.registry import PRODUCTION_ALIAS, model_env_name
from src.models.train import (
    INPUT_COLUMNS,
    PREDICT_CHUNK_ROWS,
    TEST_WINDOW_ARTIFACT,
    api_frame,
)
from src.monitoring.evaluation import (
    SUBGROUP_COLUMNS,
    compute_round_metrics,
    compute_subgroup_metrics,
)

WIN, KEEP, ERROR = 0, 1, 2
# Macro-F1 on 100 flights moves by about +-0.05 between samples, far more than
# the margin; 2000 brings that down to about +-0.01.
DEFAULT_MIN_SAMPLES = 2000
# Non-inferiority: the challenger may be at most 0.01 worse (see the docstring).
DEFAULT_MARGIN = -0.01
DEFAULT_MAX_SUBGROUP_DROP = 0.02
# Same-test-months fallback (rule 4): the challenger must be clearly better
DEFAULT_SAME_WINDOW_MARGIN = 0.005
# The worst subgroup over ~300 airports with only 30 flights each (the
# monitoring minimum) is mostly noise and would veto at random.
DEFAULT_MIN_SUBGROUP_SAMPLES = 200
# Run params that name the months a model learned from, newest last
# ("YYYY-MM..YYYY-MM"). final_train_months is the refit's; older runs only
# have train_months / test_months, so the newest month of any of them counts.
TRAINED_MONTH_PARAMS = ("final_train_months", "train_months", "test_months")
MONTH = re.compile(r"(\d{4})-(\d{2})")


@dataclass
class Decision:
    code: int
    reason: str
    tags: dict


def newest_trained_month(params):
    """Newest month (month_index value) in the run's month params, or None."""
    months = [
        int(year) * 12 + int(month) - 1
        for name in TRAINED_MONTH_PARAMS
        for year, month in MONTH.findall(str(params.get(name, "")))
    ]
    return max(months) if months else None


def load_test_window(client, run_id):
    """The challenger's test window: API fields, y_true, y_pred (pre-refit)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = client.download_artifacts(run_id, TEST_WINDOW_ARTIFACT, tmp)
        return pd.read_parquet(path)


# Runs in a separate, isolated Python process (see predict_isolated). It must not
# import `src`: the model's own copy of it (code_paths) has to be the one that loads.
_SCORER = """
import sys

import mlflow
import pandas as pd

tracking_uri, registry_uri, model_uri, flights_path, out_path, chunk = sys.argv[1:]
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_registry_uri(registry_uri)
model = mlflow.pyfunc.load_model(model_uri)
flights = pd.read_parquet(flights_path)
chunk = int(chunk)
parts = [
    pd.Series(model.predict(flights.iloc[start : start + chunk])).astype(str)
    for start in range(0, len(flights), chunk)
]
labels = pd.concat(parts, ignore_index=True) if parts else pd.Series([], dtype=str)
pd.DataFrame({"y_pred": labels}).to_parquet(out_path, index=False)
"""


def predict_isolated(model_uri, flights, chunk_rows=PREDICT_CHUNK_ROWS):
    """
    The model's predictions, from a fresh `python -I` process, run outside the
    repository, with the column types the API sends.

    A registered model is a cloudpickle that refers to the classes in `src`, and
    MLflow loads it with the copy of `src` saved next to it (code_paths). That copy
    only wins when no other `src` is importable. In this process the current `src`
    is already imported, so an older champion would be rebuilt with today's classes
    and break (e.g. "'FlightFeatures' object has no attribute 'encoder_'"). In the
    isolated process the champion runs with its own code, as in its serving image,
    through pyfunc, which also enforces its signature like the API does.
    """
    with tempfile.TemporaryDirectory() as tmp:
        flights_path = Path(tmp) / "flights.parquet"
        out_path = Path(tmp) / "predictions.parquet"
        api_frame(flights).reset_index(drop=True).to_parquet(flights_path, index=False)
        result = subprocess.run(
            [
                sys.executable,
                "-I",  # no cwd / PYTHONPATH on sys.path: only the model's code_paths
                "-c",
                _SCORER,
                mlflow.get_tracking_uri(),
                mlflow.get_registry_uri(),
                model_uri,
                str(flights_path),
                str(out_path),
                str(chunk_rows),
            ],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise RuntimeError(
                f"scoring {model_uri} failed: {detail[-1] if detail else 'no output'}"
            )
        predictions = pd.read_parquet(out_path)["y_pred"].to_numpy().astype(str)
    if len(predictions) != len(flights):
        raise RuntimeError(
            f"{model_uri} returned {len(predictions)} predictions for {len(flights)} flights"
        )
    return predictions


def worst_subgroup_f1(flights, y_pred, min_samples=DEFAULT_MIN_SUBGROUP_SAMPLES):
    """Lowest subgroup macro-F1 per group type (airline, origin), among groups
    with at least `min_samples` flights."""
    joined = flights[list(SUBGROUP_COLUMNS.values())].astype(str)
    joined = joined.assign(
        y_true=flights["y_true"].astype(str).to_numpy(), y_pred=y_pred
    )
    worst = {}
    for record in compute_subgroup_metrics(joined, min_samples=min_samples):
        score = record["f1_macro"]
        if math.isnan(score):
            continue
        group_type = record["group_type"]
        worst[group_type] = min(worst.get(group_type, score), score)
    return worst


def decide(
    window,
    champion_predict,
    champion_end_month,
    min_samples=DEFAULT_MIN_SAMPLES,
    margin=DEFAULT_MARGIN,
    max_subgroup_drop=DEFAULT_MAX_SUBGROUP_DROP,
    min_subgroup_samples=DEFAULT_MIN_SUBGROUP_SAMPLES,
):
    """
    The comparison itself, without MLflow. `window` is the test-window frame,
    `champion_predict` a function flights -> predicted labels, and
    `champion_end_month` the champion's newest trained month (month_index).
    """
    months = month_index(window)
    unseen = window[months > champion_end_month].reset_index(drop=True)
    after = month_label(champion_end_month)
    tags = {"compare_after_month": after, "compare_n_samples": str(len(unseen))}
    if len(unseen) < min_samples:
        return Decision(
            KEEP,
            f"keep the champion: only {len(unseen)} test flights after {after}, "
            f"the champion's newest training month (need {min_samples})",
            tags,
        )

    y_true = unseen["y_true"].astype(str).to_numpy()
    challenger_pred = unseen["y_pred"].astype(str).to_numpy()
    champion_pred = np.asarray(champion_predict(unseen[INPUT_COLUMNS])).astype(str)
    challenger_f1 = compute_round_metrics(y_true, challenger_pred)["f1_macro"]
    champion_f1 = compute_round_metrics(y_true, champion_pred)["f1_macro"]
    tags.update(
        {
            "compare_challenger_f1_macro": f"{challenger_f1:.4f}",
            "compare_champion_f1_macro": f"{champion_f1:.4f}",
        }
    )
    scores = (
        f"macro-F1 {challenger_f1:.4f} vs champion {champion_f1:.4f} "
        f"on {len(unseen):,} flights after {after}"
    )
    if not challenger_f1 >= champion_f1 + margin:
        return Decision(KEEP, f"keep the champion: {scores} (margin {margin})", tags)

    if max_subgroup_drop is not None:
        challenger_worst = worst_subgroup_f1(
            unseen, challenger_pred, min_subgroup_samples
        )
        champion_worst = worst_subgroup_f1(unseen, champion_pred, min_subgroup_samples)
        for group_type, champion_score in champion_worst.items():
            challenger_score = challenger_worst.get(group_type)
            if challenger_score is None:
                continue
            tags[f"compare_worst_{group_type}_f1_macro"] = (
                f"{challenger_score:.4f} vs {champion_score:.4f}"
            )
            if challenger_score < champion_score - max_subgroup_drop:
                return Decision(
                    KEEP,
                    f"keep the champion: {scores}, but the worst {group_type} "
                    f"macro-F1 drops from {champion_score:.4f} to {challenger_score:.4f}",
                    tags,
                )
    return Decision(WIN, f"challenger wins: {scores}", tags)


def decide_same_window(
    challenger_window,
    champion_window,
    months,
    margin=DEFAULT_SAME_WINDOW_MARGIN,
    max_subgroup_drop=DEFAULT_MAX_SUBGROUP_DROP,
    min_subgroup_samples=DEFAULT_MIN_SUBGROUP_SAMPLES,
):
    """
    Rule 4, without MLflow: both test windows cover `months` and hold the
    predictions of each run's pre-refit model. Each model is scored on its own
    window (live data added since may have grown it a little).
    """
    challenger_f1 = compute_round_metrics(
        challenger_window["y_true"].astype(str).to_numpy(),
        challenger_window["y_pred"].astype(str).to_numpy(),
    )["f1_macro"]
    champion_f1 = compute_round_metrics(
        champion_window["y_true"].astype(str).to_numpy(),
        champion_window["y_pred"].astype(str).to_numpy(),
    )["f1_macro"]
    tags = {
        "compare_mode": "same_test_months",
        "compare_test_months": months,
        "compare_challenger_f1_macro": f"{challenger_f1:.4f}",
        "compare_champion_f1_macro": f"{champion_f1:.4f}",
    }
    scores = (
        f"same test months {months}: macro-F1 {challenger_f1:.4f} "
        f"vs champion {champion_f1:.4f}"
    )
    if not challenger_f1 >= champion_f1 + margin:
        return Decision(KEEP, f"keep the champion: {scores} (margin +{margin})", tags)

    if max_subgroup_drop is not None:
        challenger_worst = worst_subgroup_f1(
            challenger_window,
            challenger_window["y_pred"].astype(str).to_numpy(),
            min_subgroup_samples,
        )
        champion_worst = worst_subgroup_f1(
            champion_window,
            champion_window["y_pred"].astype(str).to_numpy(),
            min_subgroup_samples,
        )
        for group_type, champion_score in champion_worst.items():
            challenger_score = challenger_worst.get(group_type)
            if challenger_score is None:
                continue
            tags[f"compare_worst_{group_type}_f1_macro"] = (
                f"{challenger_score:.4f} vs {champion_score:.4f}"
            )
            if challenger_score < champion_score - max_subgroup_drop:
                return Decision(
                    KEEP,
                    f"keep the champion: {scores}, but the worst {group_type} "
                    f"macro-F1 drops from {champion_score:.4f} to {challenger_score:.4f}",
                    tags,
                )
    return Decision(WIN, f"challenger wins: {scores}", tags)


def same_window_fallback(client, challenger, champion, unseen_decision, **rule):
    """Rule 4 for two MLflow versions; `unseen_decision` is kept when it can't run."""
    challenger_months = client.get_run(challenger.run_id).data.params.get("test_months")
    champion_months = client.get_run(champion.run_id).data.params.get("test_months")
    if not challenger_months or challenger_months != champion_months:
        unseen_decision.reason += (
            f"; test months differ ({challenger_months} vs {champion_months}), "
            "so the logged test windows can't be compared either"
        )
        return unseen_decision
    try:
        champion_window = load_test_window(client, champion.run_id)
    except (MlflowException, OSError) as error:
        unseen_decision.reason += (
            f"; champion v{champion.version} has no test window to compare "
            f"({type(error).__name__})"
        )
        return unseen_decision
    challenger_window = load_test_window(client, challenger.run_id)
    return decide_same_window(
        challenger_window, champion_window, challenger_months, **rule
    )


def compare(
    challenger_version,
    champion_alias=PRODUCTION_ALIAS,
    model_name=None,
    client=None,
    same_window_margin=DEFAULT_SAME_WINDOW_MARGIN,
    **rule,
):
    """Look up both versions in MLflow, decide, and tag the challenger version."""
    client = client or MlflowClient()
    model_name = model_name or model_env_name()
    challenger = client.get_model_version(model_name, str(challenger_version))

    try:
        champion = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException:
        champion = None

    if champion is None:
        decision = Decision(
            WIN, f"challenger wins: there is no @{champion_alias} model yet", {}
        )
    elif str(champion.version) == str(challenger.version):
        decision = Decision(
            KEEP,
            f"keep the champion: v{champion.version} is already @{champion_alias}",
            {},
        )
    else:
        champion_params = client.get_run(champion.run_id).data.params
        end_month = newest_trained_month(champion_params)
        if end_month is None:
            raise ValueError(
                f"champion v{champion.version}'s run logs none of {TRAINED_MONTH_PARAMS}"
            )
        window = load_test_window(client, challenger.run_id)
        champion_uri = f"models:/{model_name}/{champion.version}"
        decision = decide(
            window, lambda X: predict_isolated(champion_uri, X), end_month, **rule
        )
        min_samples = rule.get("min_samples", DEFAULT_MIN_SAMPLES)
        if int(decision.tags.get("compare_n_samples", 0)) < min_samples:
            same_rule = {
                k: v
                for k, v in rule.items()
                if k in ("max_subgroup_drop", "min_subgroup_samples")
            }
            decision = same_window_fallback(
                client,
                challenger,
                champion,
                decision,
                margin=same_window_margin,
                **same_rule,
            )
        decision.tags["compare_champion_version"] = str(champion.version)

    tags = {
        **decision.tags,
        "compare_result": "won" if decision.code == WIN else "kept_champion",
        "compare_reason": decision.reason,
    }
    for key, value in tags.items():
        client.set_model_version_tag(model_name, str(challenger.version), key, value)
    return decision


def main(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--challenger-version", required=True)
    parser.add_argument("--champion-alias", default=PRODUCTION_ALIAS)
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN,
        help="the challenger needs macro-F1 >= champion + margin "
        "(negative = non-inferiority)",
    )
    parser.add_argument(
        "--same-window-margin",
        type=float,
        default=DEFAULT_SAME_WINDOW_MARGIN,
        help="no unseen months: on the same test months the challenger needs "
        "macro-F1 >= champion + this",
    )
    parser.add_argument(
        "--max-subgroup-drop",
        type=float,
        default=DEFAULT_MAX_SUBGROUP_DROP,
        help="negative = no subgroup check",
    )
    parser.add_argument(
        "--min-subgroup-samples",
        type=int,
        default=DEFAULT_MIN_SUBGROUP_SAMPLES,
        help="smallest airline / airport group the subgroup check looks at",
    )
    args = parser.parse_args(argv)
    try:
        decision = compare(
            args.challenger_version,
            args.champion_alias,
            same_window_margin=args.same_window_margin,
            min_samples=args.min_samples,
            margin=args.margin,
            max_subgroup_drop=None
            if args.max_subgroup_drop < 0
            else args.max_subgroup_drop,
            min_subgroup_samples=args.min_subgroup_samples,
        )
    except Exception as error:  # noqa: BLE001 - any failure is exit 2, never a promotion
        print(f"comparison failed: {type(error).__name__}: {error}")
        return ERROR
    print(decision.reason)
    return decision.code


if __name__ == "__main__":
    sys.exit(main())
