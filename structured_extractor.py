from typing import Literal
import ollama
from pydantic import BaseModel

MODEL = "qwen3.5:4b"


class ReceiptItem(BaseModel):
    name: str
    quantity: int
    price: float


class ExpenseReceipt(BaseModel):
    merchant: str
    date: str  # YYYY-MM-DD
    currency: str
    category: Literal["Food & Dining", "Transport", "Software", "Office Supplies", "Other"]
    items: list[ReceiptItem]
    total_amount: float


def parse_receipt(raw_text: str) -> ExpenseReceipt:
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": f"Extract structured expense details from this receipt text:\n\n{raw_text}",
            }
        ],
        format=ExpenseReceipt.model_json_schema(),
    )
    return ExpenseReceipt.model_validate_json(response["message"]["content"])


def main() -> None:
    sample_receipt = """
    KOPI & TOAST CAFE - Bugis Junction
    Date: 03 Dec 2026  14:22
    ------------------------------------
    2x Kaya Butter Toast Set      $9.60
    1x Iced Kopi C Kosong         $2.40
    1x Soft Boiled Eggs (2 pcs)   $2.20
    ------------------------------------
    TOTAL (SGD):                 $14.20
    Paid via PayNow
    """

    receipt = parse_receipt(sample_receipt)
    print(receipt.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
