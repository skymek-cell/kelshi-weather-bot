import pickle
from pathlib import Path
from typing import Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

FEATURE_COLS = ["city_enc", "month", "day_of_week", "horizon_hours", "nws_forecast_temp", "nbm_spread"]

DEFAULT_HIGH_RMSE = 5.0  # conservative fallback before model is trained
DEFAULT_LOW_RMSE = 4.0


class BiasModel:
    """
    Two LightGBM regressors predicting NWS forecast error for high and low temperature.
    Trained on: error = actual - nws_forecast
    Predicts: corrected_forecast = nws_forecast + predicted_error
    """

    def __init__(self, model_dir: Path = Path("models")):
        self._model_dir = Path(model_dir)
        self._high_model: Optional[lgb.Booster] = None
        self._low_model: Optional[lgb.Booster] = None
        self._city_encoder: Optional[LabelEncoder] = None
        self._rmse: dict = {}

    def _prepare_features(self, df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
        enc = self._city_encoder
        X = pd.DataFrame({
            "city_enc": enc.transform(df["city"]),
            "month": df["month"].astype(int),
            "day_of_week": df["day_of_week"].astype(int),
            "horizon_hours": df["horizon_hours"].astype(int),
            "nws_forecast_temp": df[f"forecast_{target}"].astype(float),
            "nbm_spread": df["nbm_spread"].astype(float),
        })
        y = df[f"error_{target}"].astype(float)
        return X, y

    def train(self, df: pd.DataFrame) -> dict:
        """Train high and low error models. Returns validation RMSE dict."""
        self._model_dir.mkdir(parents=True, exist_ok=True)
        self._city_encoder = LabelEncoder().fit(df["city"])

        metrics = {}
        for target in ("high", "low"):
            X, y = self._prepare_features(df, target)
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
            dtrain = lgb.Dataset(X_train, label=y_train)
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
            params = {
                "objective": "regression",
                "metric": "rmse",
                "num_leaves": 31,
                "learning_rate": 0.05,
                "verbosity": -1,
            }
            model = lgb.train(
                params, dtrain, num_boost_round=200,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)],
            )
            rmse = float(np.sqrt(np.mean((model.predict(X_val) - y_val.values) ** 2)))
            metrics[f"{target}_rmse"] = rmse
            self._rmse[target] = rmse
            if target == "high":
                self._high_model = model
            else:
                self._low_model = model
        return metrics

    def predict(self, city: str, month: int, day_of_week: int,
                horizon_hours: int, nws_high: float, nws_low: float,
                nbm_spread: float) -> Tuple[float, float, float, float]:
        """Returns (corrected_high, corrected_low, high_rmse, low_rmse)."""
        if self._high_model is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        city_enc = float(self._city_encoder.transform([city])[0])
        nbm = float(nbm_spread) if nbm_spread is not None else 0.0
        rmse_high = self._rmse.get("high", DEFAULT_HIGH_RMSE)
        rmse_low = self._rmse.get("low", DEFAULT_LOW_RMSE)

        if nws_high is not None and not np.isnan(float(nws_high)):
            row = [[city_enc, float(month), float(day_of_week), float(horizon_hours), float(nws_high), nbm]]
            df = pd.DataFrame(row, columns=FEATURE_COLS, dtype=float)
            corrected_high = float(nws_high) + float(self._high_model.predict(df)[0])
        else:
            corrected_high = float("nan")

        if nws_low is not None and not np.isnan(float(nws_low)):
            row = [[city_enc, float(month), float(day_of_week), float(horizon_hours), float(nws_low), nbm]]
            df = pd.DataFrame(row, columns=FEATURE_COLS, dtype=float)
            corrected_low = float(nws_low) + float(self._low_model.predict(df)[0])
        else:
            corrected_low = float("nan")

        return corrected_high, corrected_low, rmse_high, rmse_low

    def save(self) -> None:
        if self._high_model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        self._model_dir.mkdir(parents=True, exist_ok=True)
        self._high_model.save_model(str(self._model_dir / "weather_bias_high.lgbm"))
        self._low_model.save_model(str(self._model_dir / "weather_bias_low.lgbm"))
        with open(self._model_dir / "city_encoder.pkl", "wb") as f:
            pickle.dump({"encoder": self._city_encoder, "rmse": self._rmse}, f)

    def load(self) -> None:
        self._high_model = lgb.Booster(model_file=str(self._model_dir / "weather_bias_high.lgbm"))
        self._low_model = lgb.Booster(model_file=str(self._model_dir / "weather_bias_low.lgbm"))
        with open(self._model_dir / "city_encoder.pkl", "rb") as f:
            state = pickle.load(f)
            self._city_encoder = state["encoder"]
            self._rmse = state["rmse"]
