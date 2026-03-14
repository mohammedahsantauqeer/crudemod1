from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling.prediction_service import generate_next_day_prediction, refresh_model_performance_from_predictions


def main() -> None:
    prediction = generate_next_day_prediction()
    performance = refresh_model_performance_from_predictions()
    print(f"Model used: {prediction['model_name']}")
    print(f"Prediction date: {prediction['prediction_date']}")
    print(f"Target date: {prediction['target_date']}")
    print(f"Predicted price: {prediction['predicted_price']:.4f}")
    print(f"Directional label: {prediction['predicted_direction']}")
    print(f"Performance rows updated: {len(performance)}")


if __name__ == "__main__":
    main()