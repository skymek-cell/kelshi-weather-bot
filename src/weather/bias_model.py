import math
import pickle
from pathlib import Path
from typing import Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "month", "day_of_week", "horizon_hours",
    "nws_forecast_temp", "nbm_spread",
    "day_of_year_sin", "day_of_year_cos",
    "precip_probability", "windspeed_max",
]

DEFAULT_HIGH_RMSE = 5.0
DEFAULT_LOW_RMSE = 4.0


def _season_features(day_of_year: int) -> Tuple[float, float]:
    angle = 2 * math.pi * day_of_year / 365.0
    return math.sin(angle), math.cos(angle)


class BiasModel:
    """
    Per-city LightGBM regressors predicting NWS forecast error for high and low temp.
    One high model + one low model per city.
    Features: month, day_of_week, horizon_hours, forecast_temp, nbm_spread,
              seasonal sin/cos, precipitation probability, max wind speed.
    """

    def __init__(self, model_dir: Path = Path("models")):
        self._model_dir = Path(model_dir)
        self._high_models: dict = {}   # city -> lgb.Booster
        self._low_models: dict = {}    # city -> lgb.Booster
        self._rmse: dict = {}          # city -> {"high": float, "low": float}

    def _city_filename(self, city: str) -> str:
        return city.lower().replace(" ", "_")

    def _prepare_features(self, df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
        doy = df["day_of_year"].astype(int)
        angle = 2 * math.pi * doy / 365.0
        X = pd.DataFrame({
            "month": df["month"].astype(int),
            "day_of_week": df["day_of_week"].astype(int),
            "horizon_hours": df["horizon_hours"].astype(int),
            "nws_forecast_temp": df[f"forecast_{target}"].astype(float),
            "nbm_spread": df["nbm_spread"].astype(float),
            "day_of_year_sin": np.sin(angle),
            "day_of_year_cos": np.cos(angle),
            "precip_probability": df["precip_probability"].astype(float),
            "windspeed_max": df["windspeed_max"].astype(float),
        })
        y = df[f"error_{target}"].astype(float)
        return X, y

    def train(self, df: pd.DataFrame) -> dict:
        """Train one high + one low model per city. Returns per-city RMSE dict."""
        self._model_dir.mkdir(parents=True, exist_ok=True)
        lgb_params = {
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "verbosity": -1,
        }
        all_metrics = {}
        cities = sorted(df["city"].unique())
        for city in cities:
            city_df = df[df["city"] == city].copy()
            self._rmse.setdefault(city, {})
            for target in ("high", "low"):
                X, y = self._prepare_features(city_df, target)
                X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
                dtrain = lgb.Dataset(X_train, label=y_train)
                dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
                model = lgb.train(
                    lgb_params, dtrain, num_boost_round=300,
                    valid_sets=[dval],
                    callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)],
                )
                rmse = float(np.sqrt(np.mean((model.predict(X_val) - y_val.values) ** 2)))
                self._rmse[city][target] = rmse
                all_metrics[f"{city}_{target}_rmse"] = rmse
                if target == "high":
                    self._high_models[city] = model
                else:
                    self._low_models[city] = model
        return all_metrics

    def predict(
        self,
        city: str,
        month: int,
        day_of_week: int,
        horizon_hours: int,
        nws_high: float,
        nws_low: float,
        nbm_spread: float,
        day_of_year: Optional[int] = None,
        precip_probability: float = 0.0,
        windspeed_max: float = 0.0,
    ) -> Tuple[float, float, float, float]:
        """Returns (corrected_high, corrected_low, high_rmse, low_rmse)."""
        if not self._high_models:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        if city not in self._high_models:
            raise RuntimeError(f"No model for city '{city}'. Retrain to include it.")

        doy = day_of_year if day_of_year is not None else 180
        doy_sin, doy_cos = _season_features(doy)
        nbm = float(nbm_spread) if nbm_spread is not None else 0.0
        city_rmse = self._rmse.get(city, {})
        rmse_high = city_rmse.get("high", DEFAULT_HIGH_RMSE)
        rmse_low = city_rmse.get("low", DEFAULT_LOW_RMSE)

        def _make_row(temp):
            return pd.DataFrame([[
                float(month), float(day_of_week), float(horizon_hours),
                float(temp), nbm, doy_sin, doy_cos,
                float(precip_probability), float(windspeed_max),
            ]], columns=FEATURE_COLS, dtype=float)

        if nws_high is not None and not np.isnan(float(nws_high)):
            corrected_high = float(nws_high) + float(self._high_models[city].predict(_make_row(nws_high))[0])
        else:
            corrected_high = float("nan")

        if nws_low is not None and not np.isnan(float(nws_low)):
            corrected_low = float(nws_low) + float(self._low_models[city].predict(_make_row(nws_low))[0])
        else:
            corrected_low = float("nan")

        return corrected_high, corrected_low, rmse_high, rmse_low

    def save(self) -> None:
        if not self._high_models:
            raise RuntimeError("Model not trained. Call train() first.")
        self._model_dir.mkdir(parents=True, exist_ok=True)
        for city in self._high_models:
            fn = self._city_filename(city)
            self._high_models[city].save_model(str(self._model_dir / f"{fn}_high.lgbm"))
            self._low_models[city].save_model(str(self._model_dir / f"{fn}_low.lgbm"))
        with open(self._model_dir / "rmse.pkl", "wb") as f:
            pickle.dump(self._rmse, f)

    def load(self) -> None:
        self._high_models = {}
        self._low_models = {}
        for path in sorted(self._model_dir.glob("*_high.lgbm")):
            fn = path.stem[:-5]  # strip "_high"
            city = fn.replace("_", " ").title()
            # Handle multi-word cities that title() gets wrong
            city = self._normalize_city_name(fn)
            self._high_models[city] = lgb.Booster(model_file=str(path))
        for path in sorted(self._model_dir.glob("*_low.lgbm")):
            fn = path.stem[:-4]  # strip "_low"
            city = self._normalize_city_name(fn)
            self._low_models[city] = lgb.Booster(model_file=str(path))
        rmse_path = self._model_dir / "rmse.pkl"
        if rmse_path.exists():
            with open(rmse_path, "rb") as f:
                self._rmse = pickle.load(f)

    def _normalize_city_name(self, filename_stem: str) -> str:
        """Convert filename stem back to city name, matching city_registry names."""
        # Build reverse lookup from known cities on first call
        if not hasattr(self, "_fn_to_city"):
            from src.weather.city_registry import CITIES
            self._fn_to_city = {c.name.lower().replace(" ", "_"): c.name for c in CITIES}
        return self._fn_to_city.get(filename_stem, filename_stem.replace("_", " ").title())
