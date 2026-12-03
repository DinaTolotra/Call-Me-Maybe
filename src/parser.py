"""Command-line usage text and option parsing for the application."""


class Parser:
    @staticmethod
    def usage() -> str:
        """Return the command-line usage summary."""
        return " ".join((
            "Usage: uv run python -m src",
            "[--functions_definition <function_definition_file>]",
            "[--input <input_file>] [--output <output_file>]",
            "[--model <model>]"
        ))

    @staticmethod
    def parse(argv: list[str]) -> tuple[str, str, str, str]:
        """Parse input, output, function-definition, and model arguments."""
        data: dict[str, str] = {
            "--input": "data/input/function_calling_tests.json",
            "--output": "data/output/function_calling_results.json",
            "--functions_definition": "data/input/functions_definition.json",
            "--model": "Qwen/Qwen3-0.6B"
        }
        argv = argv[1:].copy()

        while len(argv) > 0:
            option = argv.pop(0)
            if option not in data:
                raise ValueError(f"Unknown option: {option}")
            if not argv:
                raise ValueError(f"Missing value for option: {option}")
            data[option] = argv.pop(0)
        return (
            data["--input"],
            data["--output"],
            data["--functions_definition"],
            data["--model"]
        )
