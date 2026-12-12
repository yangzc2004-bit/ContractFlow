from dataclasses import dataclass

from contractflow.io_utils import extract_json_object, read_json, write_json


def test_extract_json_object_repairs_trailing_commas() -> None:
    payload = extract_json_object(
        """
        ```json
        {
          "plan": {
            "summary": "example",
          },
          "segments": [
            {"index": 1},
          ],
        }
        ```
        """
    )

    assert payload["plan"]["summary"] == "example"
    assert payload["segments"][0]["index"] == 1


@dataclass
class ExampleRecord:
    index: int
    labels: tuple[str, ...]


def test_write_json_serializes_dataclasses(tmp_path) -> None:
    path = tmp_path / "record.json"
    write_json(path, ExampleRecord(index=1, labels=("a", "b")))
    assert read_json(path) == {"index": 1, "labels": ["a", "b"]}


def test_extract_json_object_repairs_invalid_latex_escapes_and_control_chars() -> None:
    raw = (
        '{\n'
        '  "formula": "Use \\alpha + \\sigma \\cdot \\underline{x} = \\(a + b\\) in \\{1, 2\\}",\n'
        '  "already_escaped": "\\\\alpha and \\u03b1 and \\upsilon",\n'
        '  "set_text": "keep {a, } inside string",\n'
        '  "multiline": "line one\nline two",\n'
        '}\n'
    )
    payload = extract_json_object(raw)
    assert payload["formula"] == r"Use \alpha + \sigma \cdot \underline{x} = \(a + b\) in \{1, 2\}"
    assert payload["already_escaped"] == "\\alpha and \u03b1 and \\upsilon"
    assert payload["set_text"] == "keep {a, } inside string"
    assert payload["multiline"] == "line one\nline two"


def test_extract_json_object_handles_inner_code_fences_trailing_prose_and_rejects_truncation() -> None:
    import pytest

    with_inner_fence = '{"obligation": "Show a ```python\\nx = 1\\n``` snippet"}'
    assert "```python" in extract_json_object(with_inner_fence)["obligation"]

    fenced_with_inner = '```json\n{"obligation": "Include ```text\\nhello\\n``` block"}\n```'
    assert "```text" in extract_json_object(fenced_with_inner)["obligation"]

    with_trailing_braces = '{"global_brief": "Use \\alpha", "rules": []}\nNote: see {section 1}.'
    parsed = extract_json_object(with_trailing_braces)
    assert parsed == {"global_brief": r"Use \alpha", "rules": []}

    with pytest.raises(ValueError):
        extract_json_object('{"global_brief": "cut off", "rules": [{"scope": "single"}')

    with pytest.raises(ValueError):
        extract_json_object('[{"not": "an object"}]')

