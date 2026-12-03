*This project has been created as part of the 42 curriculum by todina-r.*

# Call Me Maybe

## Description

Call Me Maybe converts natural-language requests into structured function calls. It uses the Qwen/Qwen3-0.6B language model to select a function and extract its arguments, then writes the results as JSON. It does not execute the selected functions.

The available functions and their parameter types are supplied at runtime in a JSON definition file. Requests are also read from JSON, allowing the same implementation to work with different function sets and prompts.

**Important:** the project has a **syntactic, not semantic, goal**. It constrains and validates the structure and declared type of generated values; it does not determine whether an extracted value is logically or semantically correct. For example, a number is valid regardless of whether it matches the user's intended result, provided it is generated in the correct numeric form.

## Features

- Function selection using model logits and constrained token generation.
- Argument extraction for strings, numbers, and booleans.
- Pydantic validation for input definitions, prompts, templates, and result objects.
- A configurable command-line interface for input, function definitions, output paths, and model selection.
- A 128-token generation limit per grammar, with incomplete generations reported as request errors.

## Instructions

### Requirements

- Python 3.13 or later, as declared in `pyproject.toml`.
- `uv` for dependency management.
- Network access on the first model load, unless the model is already cached by Hugging Face.

### Installation

```sh
uv sync
```

### Run

The standard command is:

```sh
uv run python -m src \
	--functions_definition data/input/functions_definition.json \
	--input data/input/function_calling_tests.json \
	--output data/output/function_calling_results.json
```

Use `--model` to select another supported causal language model. The default model is `Qwen/Qwen3-0.6B`; the bonus model option is `Qwen/Qwen2.5-0.5B-Instruct`:

```sh
uv run python -m src \
	--functions_definition data/input/functions_definition_extended.json \
	--input data/input/function_calling_extended.json \
	--output data/output/function_calling_results.json \
	--model Qwen/Qwen2.5-0.5B-Instruct
```

With no options, the program uses the standard input files, output path, and default Qwen3-0.6B model.

### Make targets

- `make install` installs Python 3.13 and synchronizes the project environment with `uv`.
- `make run` uses the standard input and function-definition files with the default model.
- `make debug` runs the standard configuration through the Python debugger.
- `make bonus` uses the extended JSON suite and `Qwen/Qwen2.5-0.5B-Instruct`.
- `make refresh` synchronizes an existing environment.
- `make lint` runs flake8 and the configured mypy checks.
- `make lint-strict` runs flake8 and strict mypy checks.
- `make clean` removes Python caches and build artifacts.

The Make variables `FN_DEF_FILE`, `INPUT_FILE`, `OUTPUT_FILE`, `BONUS_FN_DEF_FILE`, `BONUS_INPUT_FILE`, `BONUS_OUTPUT_FILE`, and `BONUS_MODEL_NAME` can be overridden on the command line or in the Make environment.

## Input and Output

The request input is a JSON array of objects containing a `prompt` string:

```json
[
	{"prompt": "What is the sum of 40 and 2?"},
	{"prompt": "Greet Ada"}
]
```

The function definition file is a JSON array. Each entry supplies a function `name`, `description`, `parameters`, and `returns`. Supported parameter types are `string`, `number`, and `boolean`.

The intended result format is a JSON array with one object per successfully selected function:

```json
[
	{
		"prompt": "What is the sum of 40 and 2?",
		"name": "fn_add_numbers",
		"parameters": {"a": 40.0, "b": 2.0}
	}
]
```

Results are serialized through Pydantic. Currently, requests with no selected function or a generation error are omitted from the result array; therefore the output is not guaranteed to have one entry per input request.

## Algorithm

1. The input JSON is validated into Pydantic models.
2. The function selector formats the request and a batch of function descriptions into a prompt. It compares functions through batches of up to three, repeating until one candidate remains.
3. For each token, the model produces logits. The implementation normalizes these scores, masks tokens not allowed by the current grammar, and chooses the highest-scoring remaining token.
4. The selected function's parameters are extracted one at a time. Each parameter uses a grammar based on its declared type.
5. The extracted name and typed parameters are validated and serialized as JSON.

The grammar is a finite-state machine: states represent progress through a value, and transitions specify allowed token IDs. Number generation supports digits, an optional leading minus sign, and decimal fractions with at least one digit after the decimal point. Boolean generation follows the tokenized paths for the JSON literals `true;` and `false;`. String generation excludes quote and newline tokens, but does not implement full JSON string escaping.

The output object is serialized as JSON after extraction; the model is not asked to generate the entire result object as JSON. The grammar's token limit bounds each generation, but a limit reached before an accepting state is treated as an error rather than a valid partial value.

## Design Decisions

- Function definitions and prompts are read from files rather than hardcoded into the selection logic.
- Pydantic models reject malformed or unexpected input fields and constrain collection sizes.
- Separate grammars keep value-generation rules local to each supported parameter type.
- The output is written through a temporary file before replacement to avoid leaving a partially written result file.
- `Small_LLM_Model` is wrapped by `src/llm_model.py`. The default model is `Qwen/Qwen3-0.6B`, and `--model` allows another Hugging Face causal-LM name to be supplied; `Qwen/Qwen2.5-0.5B-Instruct` is the bonus-model option.

## Performance and Reliability

No accuracy or end-to-end latency benchmark has been recorded, so the assignment's 90% accuracy and five-minute targets have not been demonstrated across environments. Generation makes a model inference for each token and reprocesses the prompt plus generated prefix; there is no KV-cache or model-batch inference optimization in the application code.

Function-name selection uses an explicit tournament strategy with batches of up to three definitions. This candidate batching is a prompt-selection strategy, not model-batch inference: the model tests each batch independently, and only functions selected from a batch advance to the next round. This limits the number of candidate descriptions in each prompt and repeatedly narrows the candidate list until one function remains or no match is found. Argument extraction is performed one parameter at a time.

Pydantic serialization ensures the output file is valid JSON when writing succeeds. This does not guarantee that function selection or argument extraction is semantically correct. In particular, function-name constraints currently combine candidate token IDs rather than tracking each candidate name's full token path, and string generation does not escape JSON special characters.

The project has a **syntactic, not semantic, goal**: it verifies and constrains the shape and declared type of a function call, but it does not verify whether an extracted value is logically or semantically correct. For example, if an argument is declared as a number, extracting `999` is accepted syntactically because it is numeric; it is not checked against the user's intent or against domain-specific meaning. The value of a string, number, or boolean may therefore differ from the user's implied answer while still satisfying the extraction grammar.

## Comprehensive Input Suite

The checked-in files in `data/input` provide a broad function-calling dataset suite:

- `function_calling_tests.json` contains the standard natural-language requests used for baseline function selection and argument extraction.
- `function_calling_extended.json` contains the extended request set for additional, more varied calling scenarios.
- `functions_definition.json` defines the standard set of callable functions, descriptions, parameters, and return types.
- `functions_definition_extended.json` defines the larger extended function set used by the comprehensive request data.

Together, these files cover arithmetic and string operations, file and filesystem checks, system or environment queries, and varied argument values. They can be used to exercise ambiguous prompts, number formats, boolean decisions, string inputs, unsupported requests, missing matches, and result serialization without hardcoding cases in the Python implementation. These JSON datasets are comprehensive inputs, but the repository does not currently contain a checked-in automated test runner.

## Challenges

- Tokenizers can represent a visible value as multiple token IDs, so a grammar must track token-by-token progress rather than accept a set of tokens as a complete value.
- A grammar can constrain structure and type shape, but it cannot ensure that an extracted value matches the user's intent.
- Constrained generation needs an explicit token cap: if no valid accepting path is reached in time, the request must fail instead of returning a partial value.
- The current function-name and string grammars still have limitations; they should be strengthened and tested with the actual Qwen tokenizer.

## Testing Strategy

The numeric grammar was checked with a lightweight tokenizer stub for positive and negative integers and decimals, including malformed forms such as `-.4`, `4.`, and `1..2`. The boolean token paths were similarly checked for complete lowercase literals, incomplete prefixes, and rejected alternatives. These checks are manual; they are not currently included in a checked-in automated test suite.

Before submission, run `make lint` or `make lint-strict`, install dependencies with `uv sync`, and test the standard and extended JSON suites with the real supported models. Include ambiguous prompts, empty and escaped strings, negative and decimal numbers, booleans, malformed inputs, unsupported functions, and generation-limit cases.

## Resources

- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Qwen2.5-0.5B-Instruct model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face Hub](https://huggingface.co/docs/hub)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Python `json` module](https://docs.python.org/3/library/json.html)
- [JSON specification, RFC 8259](https://www.rfc-editor.org/rfc/rfc8259)
- The project subject, `en.subject.pdf`, defines the expected behavior and evaluation requirements.

### AI Usage

GitHub Copilot was used in this development session to review the project against the subject and identify implementation issues. It was also used for documentation generation.
