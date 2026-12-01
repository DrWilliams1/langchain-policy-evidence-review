"""Local LangChain RAG for decision support on a fictional policy handbook."""
import argparse
import re
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
LABELS = ("Authorized", "Unauthorized", "Indeterminate")
DECISION_PROMPT = PromptTemplate.from_template(
    "Use the policy extracts to review the request and its evidence. Choose A if the "
    "policy permits the request, B if the policy prohibits it, or C if evidence is "
    "missing or contradictory or no policy applies.\nPolicy extracts:\n{extracts}"
    "\nRequest and evidence: {request}\nWhich decision is supported? A, B or C?"
)
CITATION_PROMPT = PromptTemplate.from_template(
    "Which extract most directly governs the requested action? Choose its letter, "
    "or D if none applies.\n{extracts}\nRequest: {request}\nAnswer:"
)
NOTE_PROMPT = PromptTemplate.from_template(
    "Policy: {extracts}\nRequest: {request}\nDecision proposed by the model: {decision}. "
    "Give one short reason tied to the request. If the evidence is insufficient, "
    "say which information is missing or in conflict.\nReason:"
)


class Citation(BaseModel):
    clause: str
    quote: str


class Review(BaseModel):
    request: str
    decision: Literal["Authorized", "Unauthorized", "Indeterminate"]
    selected_evidence: Citation | None
    retrieved: list[str]
    model_note: str = Field(description="Generated explanation or evidence gap, unverified.")


def load_clauses(path):
    chunks = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]
    docs = []
    for chunk in chunks:
        header, body = chunk.strip().split("\n", 1)
        clause, title = header.split(" | ", 1)
        docs.append(Document(page_content=f"{title}. {body.strip()}",
                             metadata={"clause": clause, "quote": body.strip()}))
    if len(docs) < 3 or len({d.metadata["clause"] for d in docs}) != len(docs):
        raise ValueError("Use at least three clauses, each with a unique ID.")
    return docs


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class MiniLMEmbeddings(Embeddings):
    """LangChain embedding adapter with mean pooling over attended tokens."""
    def __init__(self, directory):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.model = session(directory / "onnx/model_quantized.onnx")

    def embed_query(self, text):
        encoded = self.tokenizer.encode(text)
        if len(encoded.ids) > 256:
            raise ValueError("Embedding input exceeds 256 tokens.")
        inputs = {name: np.array([values], dtype=np.int64) for name, values in
                  [("input_ids", encoded.ids), ("attention_mask", encoded.attention_mask),
                   ("token_type_ids", encoded.type_ids)]}
        hidden = self.model.run(["last_hidden_state"], inputs)[0][0]
        pooled = np.average(hidden, axis=0, weights=encoded.attention_mask)
        return (pooled / np.linalg.norm(pooled)).tolist()

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class LocalReader:
    """FLAN-T5 inference. Decisions and citation choices use constrained decoding."""
    def __init__(self, directory):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.encoder = session(directory / "onnx/encoder_model_quantized.onnx")
        self.decoder = session(directory / "onnx/decoder_model_quantized.onnx")

    def encode(self, prompt):
        tokens = self.tokenizer.encode(prompt.to_string())
        if len(tokens.ids) > 512:
            raise ValueError("Reader input exceeds 512 tokens. Shorten the request.")
        ids = np.array([tokens.ids], dtype=np.int64)
        mask = np.array([tokens.attention_mask], dtype=np.int64)
        hidden = self.encoder.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
        return {"encoder_hidden_states": hidden, "encoder_attention_mask": mask}

    def logits(self, context, ids):
        inputs = dict(context, input_ids=np.array([ids], dtype=np.int64))
        return self.decoder.run(["logits"], inputs)[0][0, -1]

    def choose(self, prompt, letters):
        logits = self.logits(self.encode(prompt), [0])
        candidates = [self.tokenizer.encode(letter, add_special_tokens=False).ids for letter in letters]
        if any(len(ids) != 1 for ids in candidates):
            raise ValueError("Choice labels must be single tokens.")
        return int(np.argmax([logits[ids[0]] for ids in candidates]))

    def explain(self, prompt):
        context = self.encode(prompt)
        ids = [0]
        for _ in range(32):
            token = int(np.argmax(self.logits(context, ids)))
            if token == 1:
                break
            ids.append(token)
        return self.tokenizer.decode(ids[1:], skip_special_tokens=True)


def build_chain():
    docs = load_clauses(ROOT / "data/policies.md")
    store = InMemoryVectorStore.from_documents(docs, MiniLMEmbeddings(ROOT / ".models/embedder"))
    retriever = store.as_retriever(search_kwargs={"k": 3})
    reader = LocalReader(ROOT / ".models/reader")
    decide = DECISION_PROMPT | RunnableLambda(lambda prompt: reader.choose(prompt, "ABC"))
    cite = CITATION_PROMPT | RunnableLambda(lambda prompt: reader.choose(prompt, "ABCD"))
    explain = NOTE_PROMPT | RunnableLambda(reader.explain)

    def retrieve(item):
        request = item["request"].strip()
        if not request:
            raise ValueError("Provide a nonempty request and its evidence.")
        docs = retriever.invoke(request) if item.get("with_retrieval", True) else []
        return {"request": request, "docs": docs}

    def review(item):
        docs = item["docs"]
        extracts = "\n".join(f"{letter}. {doc.page_content}" for letter, doc in zip("ABC", docs))
        context = {"request": item["request"], "extracts": extracts or "(no policy extracts supplied)"}
        decision = LABELS[decide.invoke(context)]
        selected = cite.invoke(context) if docs else 3
        evidence = Citation(**docs[selected].metadata) if selected < len(docs) else None
        return Review(request=item["request"], decision=decision, selected_evidence=evidence,
                      retrieved=[doc.metadata["clause"] for doc in docs],
                      model_note=explain.invoke(dict(context, decision=decision)))
    return RunnableLambda(retrieve) | RunnableLambda(review)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    result = build_chain().invoke({"request": parser.parse_args().request})
    print(result.model_dump_json(indent=2))
