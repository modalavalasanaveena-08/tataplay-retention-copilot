"""part_d_tickets.py -- Part D Tasks 2 & 3: Ticket Classification and Validated Extraction."""
import json
import os
from typing import Literal, Optional
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

import mock_llm
from llm_client import call_llm

RAW_DIR = os.path.join("data", "raw")
OUT_DIR = "outputs"
ALLOWED_LABELS = ["billing", "signal", "plan_change", "cancellation"]
_429_COUNTER = 0


def _lc_role(msg_type: str) -> str:
    return {"system": "system", "human": "user", "ai": "assistant"}.get(msg_type, msg_type)


def invoke_llm_runnable(prompt_value) -> str:
    global _429_COUNTER
    msgs = [{"role": _lc_role(m.type), "content": m.content} for m in prompt_value.to_messages()]
    text, r429 = call_llm(msgs, temperature=0.0, max_tokens=300)
    _429_COUNTER += r429
    return text


def run_task2_classification():
    global _429_COUNTER
    os.makedirs(OUT_DIR, exist_ok=True)
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    examples = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the customer ticket into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. Respond with only the label. Do not create any new labels."
    )
    ex_block = "\n\n".join(f"Ticket: {r['text']}\nLabel: {r['label']}" for _, r in examples.iterrows())
    few_sys = f"{zero_sys}\n\nExamples:\n{ex_block}"

    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        _429_COUNTER = 0
        chain = ChatPromptTemplate.from_messages([("system", "{sys_prompt}"), ("human", "{ticket_text}")]) | invoke_llm_runnable | StrOutputParser()
        preds = [chain.invoke({"sys_prompt": sys_prompt, "ticket_text": row["text"]}).strip() for _, row in readable.iterrows()]
        valid_n = int(pd.Series(preds, index=readable.index).isin(ALLOWED_LABELS).sum())
        corr_n = int((pd.Series(preds, index=readable.index) == readable["true_category"]).sum())
        print(f"{name}: valid={valid_n}/146, correct={corr_n}/146, 429={_429_COUNTER}")
        results[name] = preds

    pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": readable["true_category"].values,
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    }).to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task3_extraction():
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured fields from the customer ticket.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    records_out = []
    for _, row in tickets.iterrows():
        pv = prompt.invoke({"ticket_text": str(row["text"])})
        msgs = [{"role": _lc_role(m.type), "content": m.content} for m in pv.to_messages()]
        status, parsed_rec, attempts = "manual_review", None, 0
        for attempt in range(3):
            attempts = attempt + 1
            raw_reply, _ = call_llm(msgs, temperature=0.0, max_tokens=300)
            try:
                parsed_rec = parser.parse(raw_reply)
                status = "ok"
                break
            except OutputParserException as exc:
                if attempt < 2:
                    msgs.append({"role": "assistant", "content": raw_reply})
                    msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})
        records_out.append({
            "ticket_id": row["ticket_id"],
            "status": status,
            "attempts": attempts,
            "record": json.loads(parsed_rec.model_dump_json()) if parsed_rec is not None else None,
        })

    with open(os.path.join(OUT_DIR, "ticket_extractions.jsonl"), "w", encoding="utf-8") as f:
        for item in records_out:
            f.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    run_task2_classification()
    run_task3_extraction()
