export HF_HUB_DISABLE_PROGRESS_BARS=0
export HF_HOME=.hf_cache
export HF_HUB_OFFLINE=0
export PYTHONPATH=.

FN_DEF_FILE ?= ./data/input/functions_definition.json
INPUT_FILE ?= ./data/input/function_calling_tests.json
OUTPUT_FILE ?= ./data/output/function_calling_results.json
BONUS_MODEL_NAME ?= Qwen/Qwen2.5-0.5B-Instruct
BONUS_FN_DEF_FILE ?= ./data/input/functions_definition_extended.json
BONUS_INPUT_FILE ?= ./data/input/function_calling_extended.json
BONUS_OUTPUT_FILE ?= ./data/output/function_calling_results.json

install:
	@echo " + Installing dependencies..."
	@echo "   - Installing python3.13"
	@uv python install 3.13
	@echo "   - Creating a virtual env"
	@uv venv --python 3.13
	@echo "   - Installing dependencies"
	@uv -n sync

refresh: .venv
	@echo " + Refreshing dependencies..."
	@uv -n sync

run:
	@echo " + Launching the project..."
	@echo "   - Initializing env var"
	@uv run python -m src --input $(INPUT_FILE) --output $(OUTPUT_FILE) --functions_definition $(FN_DEF_FILE) 2> log.txt

debug:
	@echo " + Debugging the project..."
	@uv run python -m pdb -m src --input $(INPUT_FILE) --output $(OUTPUT_FILE) --functions_definition $(FN_DEF_FILE)

bonus:
	@echo " + Launching the project with the bonus part..."
	@uv run python -m src --input $(BONUS_INPUT_FILE) --output $(BONUS_OUTPUT_FILE) --functions_definition $(BONUS_FN_DEF_FILE) --model $(BONUS_MODEL_NAME)

clean:
	@echo " + Cleaning the project..."
	@find . -type d \( \
		-name "__pycache__" \
		-o -name ".mypy_cache" \
		-o -name ".pytest_cache" \
		-o -name ".ruff_cache" \
		-o -name "*.egg-info" \
		-o -name "dist" \
		-o -name "build" \
	\) -prune -exec rm -rf {} +
	@find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete

fclean: clean
	@echo " + Full cleaning..."
	@rm -rf .venv
	@rm -rf "$$HF_HOME"

lint:
	@echo " + Checking norme..."
	@uv -n run python -m flake8 . --exclude=.venv,llm_sdk
	@echo " + Checking type hint..."
	@uv -n run python -m mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs --explicit-package-bases

lint-strict:
	@echo " + Checking norme..."
	@uv -n run python -m flake8 . --exclude=.venv,llm_sdk
	@echo " + Checking type hint..."
	@uv -n run python -m mypy src --strict --explicit-package-bases

.PHONY: install rehresh run debug bonus clean fclean lint lint-strict
