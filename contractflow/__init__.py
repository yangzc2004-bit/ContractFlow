"""ContractFlow: Compile-once sparse contract verification for long-form generation."""

from .core import (
    CONTRACTFLOW_VERSION,
    ContractRule,
    DocumentContract,
    FlowConfig,
    StateWatch,
    UnitContract,
    compile_sparse_contract,
    contract_from_dict,
    render_markdown_document,
    run_contractflow,
    system_name,
)
from .llm import ChatModel, OpenAICompatibleClient, completion_history

__all__ = [
    "CONTRACTFLOW_VERSION",
    "ChatModel",
    "ContractRule",
    "DocumentContract",
    "FlowConfig",
    "OpenAICompatibleClient",
    "StateWatch",
    "UnitContract",
    "compile_sparse_contract",
    "completion_history",
    "contract_from_dict",
    "render_markdown_document",
    "run_contractflow",
    "system_name",
]
