"""Model adapter for the local language-model operations used by the app."""

import llm_sdk.llm_sdk as sdk


class Model:
    """Wrap the SDK with tokenization and inference helpers."""

    def __init__(self, model_name: str | None = None) -> None:
        """Initialize the model, optionally selecting a custom model name."""
        self._model: sdk.Small_LLM_Model
        if model_name:
            self._model = sdk.Small_LLM_Model(model_name)
        else:
            self._model = sdk.Small_LLM_Model()
        self._vocab_file: str = self._model.get_path_to_vocab_file()
        self._merge_file: str = self._model.get_path_to_merges_file()
        self._tokenizer_file: str = self._model.get_path_to_tokenizer_file()
        self._vocab_size: int = 0

    def encode(self, text: str) -> list[int]:
        """Encode text into a flat list of token IDs."""
        tensor: list[list[int]] = self._model.encode(text).tolist()
        return tensor[0]

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs into text."""
        return self._model.decode(ids)

    def infer(self, input_ids: list[int]) -> list[float]:
        """Run inference and return next-token logits."""
        logit = self._model.get_logits_from_input_ids(input_ids)
        self._vocab_size = len(logit)
        return logit

    @property
    def vocab_file(self) -> str:
        """Return the local vocabulary file path."""
        return self._vocab_file

    @property
    def merge_file(self) -> str:
        """Return the local tokenizer merge file path."""
        return self._merge_file

    @property
    def tokenizer_file(self) -> str:
        """Return the local tokenizer file path."""
        return self._tokenizer_file

    @property
    def vocab_size(self) -> int:
        """Return the vocabulary size observed during the latest inference."""
        return self._vocab_size
