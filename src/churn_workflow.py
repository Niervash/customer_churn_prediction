"""Satu pintu masuk untuk eksperimen churn dari notebook."""
from .data_prep import load_config, load_training_data, split_data
from .features import prepare_features
from .train import fit_candidates, select_and_evaluate, save_artifacts


class ChurnWorkflow:
    """Mengatur tahap eksperimen dengan fungsi modular dari src/."""

    def __init__(self, config=None):
        self.config = load_config() if config is None else config
        self.data = None
        self.splits = None
        self.models = None
        self.scores = None
        self.model = None
        self.report = None

    def load_data(self):
        """Baca, bersihkan, dan pisahkan fitur dari target."""
        self.data = load_training_data(self.config)
        self.splits = self.models = self.scores = self.model = self.report = None
        return self.data

    def split(self):
        if self.data is None:
            raise ValueError("Jalankan load_data() terlebih dahulu.")
        self.splits = split_data(*self.data, self.config)
        self.models = self.scores = self.model = self.report = None
        return self.splits

    def train(self, models=None):
        if self.splits is None:
            raise ValueError("Jalankan split() terlebih dahulu.")
        train, val, _ = self.splits
        self.models, self.scores = fit_candidates(train, val, self.config, models)
        self.model = self.report = None
        return self.scores

    def evaluate(self):
        if self.models is None:
            raise ValueError("Jalankan train() terlebih dahulu.")
        self.model, self.report = select_and_evaluate(
            self.models, self.scores, *self.splits, self.config
        )
        return self.report

    def save(self):
        if self.model is None:
            raise ValueError("Jalankan evaluate() terlebih dahulu.")
        save_artifacts(self.model, self.report, self.config)

    def predict(self, df):
        if self.model is None:
            raise ValueError("Jalankan evaluate() terlebih dahulu.")
        return self.model.predict_proba(prepare_features(df))[:, 1]
