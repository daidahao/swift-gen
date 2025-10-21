# Project

### Download Data
```sh
uv run download_train_data.py
uv run download_test_data.py
```

### Fine-tune Model
```sh
uv run finetune.py
```

### Inference
```sh
uv run inference.py --model_name_or_path <path_to_finetuned_model>
```

### Evaluate
```sh
uv run evaluate.py --model_name_or_path <path_to_finetuned_model>
```
