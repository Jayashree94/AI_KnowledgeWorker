from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document

from dotenv import load_dotenv


load_dotenv(override=True)

MODEL = "gpt-oss:20b"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
RETRIEVAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
llm = ChatOllama(model=MODEL, temperature=0)


def _message_content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "text" in content:
            return _message_content_to_text(content["text"])
        if "content" in content:
            return _message_content_to_text(content["content"])
        return "".join(str(v) for v in content.values())
    if isinstance(content, list):
        parts = []
        for item in content:
            text = _message_content_to_text(item)
            if text:
                parts.append(text)
        return "\n".join(parts)
    return str(content)


def _normalize_history(history: list[dict] | None) -> list[dict]:
    normalized = []
    for message in history or []:
        if not isinstance(message, dict):
            continue
        normalized.append(
            {
                "role": message.get("role", "user"),
                "content": _message_content_to_text(message.get("content")),
            }
        )
    return normalized


def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    return retriever.invoke(question)


def combined_question(question: str | list | dict, history: list[dict] | None = None) -> str:
    """
    Combine all the user's messages into a single string.
    """
    question_text = _message_content_to_text(question)
    history = _normalize_history(history)
    prior_messages = []
    for message in history:
        if message.get("role") == "user":
            text = _message_content_to_text(message.get("content"))
            if text:
                prior_messages.append(text)
    prior = "\n".join(prior_messages)
    return f"{prior}\n{question_text}".strip() if prior else question_text


def answer_question(question: str | list | dict, history: list[dict] | None = None) -> tuple[str, list[Document]]:
    """
    Answer the given question with RAG; return the answer and the context documents.
    """
    history = _normalize_history(history)
    question_text = _message_content_to_text(question)
    combined = combined_question(question_text, history)
    docs = fetch_context(combined)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question_text))
    response = llm.invoke(messages)
    return response.content, docs
