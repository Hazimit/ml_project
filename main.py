"""Обычный запуск проекта: python main.py [путь к Airlines.csv]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from flight_delay import DataValidationError, run_pipeline  # noqa: E402


def find_dataset():
    """Берёт Airlines.csv рядом с проектом, а если его нет, скачивает с Kaggle."""
    local = Path(__file__).parent / "Airlines.csv"
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download("jimschacko/airlines-dataset-to-predict-a-delay")) / "Airlines.csv"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else find_dataset()
    try:
        result = run_pipeline(path)
    except (FileNotFoundError, DataValidationError) as err:
        sys.exit(f"Ошибка: {err}")
    print("Рейсов в тестовой выборке:", len(result["y_test"]))
    for name, value in result["metrics"].items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
