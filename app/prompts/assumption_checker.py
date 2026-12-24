from langchain_core.prompts import ChatPromptTemplate

ASSUMPTION_CHECKER_MESSAGES = [
    (
        "system",
        "List the assumptions that the user's question takes for granted, one per line, "
        "each starting with `Assumption:`. Then write short questions that would verify them, "
        "one per line, each starting with `Fact Check:`. Use varied wording, because the "
        "questions feed a semantic search. Do not answer the question or address the user.",
    ),
    ("user", "{question}"),
]

ASSUMPTION_CHECKER_TEMPLATE = ChatPromptTemplate.from_messages(
    ASSUMPTION_CHECKER_MESSAGES
)
ASSUMPTION_CHECKER_TEMPLATE.name = "Assumption Checker Template"
