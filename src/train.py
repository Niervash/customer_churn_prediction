"""Latih tiga model, pilih berdasarkan validation average precision."""
import json
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from .data_prep import ROOT, load_config, load_training_data, split_data
from .features import make_pipeline
from .evaluate import evaluate

class ModelBuild:
    """Membangun model percobaan dengan preprocessing yang sama."""

    @staticmethod
    def logistic_regression(config):
        seed = config["random_state"]
        params = config["models"]["logistic"]

        model = LogisticRegression(random_state=seed, **params)
        model = make_pipeline(model)

        return model

    @staticmethod
    def decision_tree(config):
        seed = config["random_state"]
        params = config["models"]["tree"]

        model = DecisionTreeClassifier(random_state=seed, **params)
        model = make_pipeline(model)

        return model

    @staticmethod
    def random_forest(config):
        seed = config["random_state"]
        params = config["models"]["forest"]

        model = RandomForestClassifier(random_state=seed, **params)
        model = make_pipeline(model)

        return model

    @staticmethod
    def model_implementation(config):
        models = {
            "logistic": ModelBuild.logistic_regression(config),
            "tree": ModelBuild.decision_tree(config),
            "forest": ModelBuild.random_forest(config),
        }

        return models


def build_models(config):
    """Antarmuka untuk notebook dan training melalui terminal."""
    models = ModelBuild.model_implementation(config)
    return models

def fit_candidates(train, val, config, models=None):
    """Latih kandidat dan ukur performa pada validation set."""
    if models is None:
        models = build_models(config)
    scores = {}
    X_train, y_train = train
    X_val, y_val = val

    for name, model in models.items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        scores[name] = evaluate(y_val, probabilities, config["threshold"])
    return models, scores


def select_and_evaluate(models, scores, train, val, test, config):
    """Pilih dari validation, latih ulang, dan evaluasi pada test."""
    best = max(scores, key=lambda name: scores[name]["average_precision"])
    X_dev = pd.concat([train[0], val[0]])
    y_dev = pd.concat([train[1], val[1]])
    final = clone(models[best])
    final.fit(X_dev, y_dev)

    X_test, y_test = test
    probabilities = final.predict_proba(X_test)[:, 1]
    test_scores = evaluate(y_test, probabilities, config["threshold"])
    report = {
        "selected": best,
        "validation": scores,
        "test": test_scores,
    }
    return final, report


def save_artifacts(final, report, config):
    model_path = ROOT / config["paths"]["model"]
    metric_path = ROOT / config["paths"]["metrics"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_path)
    metric_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_training():
    config = load_config()
    x, y = load_training_data(config)
    train, val, test = split_data(x, y, config)
    models, scores = fit_candidates(train, val, config)
    final, report = select_and_evaluate(models, scores, train, val, test, config)
    save_artifacts(final, report, config)
    return report

if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2))
