# machine-learning-final-project

原版數據

```py
import kagglehub
path = kagglehub.dataset_download("uom190346a/sleep-health-and-lifestyle-dataset")
# Sleep_health_and_lifestyle_dataset.csv
```

擴充版數據（生成）

```py
import kagglehub
path = kagglehub.dataset_download("fortressenebe/sleep-health-and-lifestyle-dataset-extended")
# expanded_sleep_health_dataset.csv
# reduced_sleep_health_dataset.csv
```

## Development

```bash
cd machine-learning-final-project
uv sync
```

## Usage

適用於擴充版/原版，但資料為 AI 生成，加上下採樣，僅作為參考。

```bash
uv run simplified_models.py
```

僅適用於原版資料集

```bash
uv run main.py
```
