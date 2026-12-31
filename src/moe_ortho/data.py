"""Text sources and fixed-length token chunks for calibration and evaluation."""

from __future__ import annotations

import torch
from datasets import load_dataset

# Short code, math, science, and SQL passages placed before the WikiText-2 calibration text.
CALIBRATION_PASSAGES: list[str] = [
    (
        "def quicksort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    mid = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + mid + quicksort(right)\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.store = {}\n"
    ),
    (
        "In linear algebra, the Singular Value Decomposition factorizes any real matrix M of size m by n "
        "into U Sigma V^T, where U and V are orthogonal matrices and Sigma is diagonal with nonnegative "
        "singular values. By the Eckart-Young-Mirsky theorem, keeping the top r singular values yields "
        "the optimal rank-r approximation in both the Frobenius norm and the spectral norm."
    ),
    (
        "Photosynthesis occurs within the chloroplasts of plant cells in two coupled stages: the light-dependent "
        "reactions on the thylakoid membranes, which generate ATP and NADPH while releasing oxygen from water, "
        "and the Calvin cycle in the stroma, which fixes atmospheric carbon dioxide into glyceraldehyde-3-phosphate."
    ),
    (
        "SELECT customers.name, COUNT(orders.id) AS total_orders, SUM(orders.amount) AS revenue\n"
        "FROM customers\n"
        "INNER JOIN orders ON customers.id = orders.customer_id\n"
        "WHERE orders.created_at >= '2026-01-01'\n"
        "GROUP BY customers.name\n"
        "HAVING SUM(orders.amount) > 1000\n"
        "ORDER BY revenue DESC;\n"
    ),
]


def load_wikitext_split(split: str) -> list[str]:
    """Load WikiText-2 (raw) passages longer than 60 characters."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return [row["text"].strip() for row in ds if len(row["text"].strip()) > 60]


def pack_token_chunks(tokenizer, texts: list[str], num_chunks: int, seq_len: int) -> torch.Tensor:
    """Join passages with the EOS token and cut the result into `num_chunks` fixed-length chunks."""
    all_ids: list[int] = []
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    needed = num_chunks * seq_len
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        all_ids.extend(ids)
        all_ids.append(eos_id)
        if len(all_ids) >= needed:
            break
    if len(all_ids) < needed:
        all_ids = all_ids * ((needed // max(len(all_ids), 1)) + 1)
    return torch.tensor(all_ids[:needed], dtype=torch.long).view(num_chunks, seq_len)


def calibration_chunks(tokenizer, num_chunks: int, seq_len: int = 256) -> torch.Tensor:
    """Calibration tokens: the passages above followed by the WikiText-2 training split."""
    texts = CALIBRATION_PASSAGES + load_wikitext_split("train")
    return pack_token_chunks(tokenizer, texts, num_chunks=num_chunks, seq_len=seq_len)


def wikitext_test_chunks(tokenizer, num_chunks: int, seq_len: int = 256) -> torch.Tensor:
    return pack_token_chunks(tokenizer, load_wikitext_split("test"), num_chunks, seq_len)


def load_c4_validation_docs(max_docs: int = 300) -> list[str]:
    """The first `max_docs` English C4 validation documents longer than 100 characters.

    Used for the C4 evaluations of Table 3 (Phi-tiny-MoE) and Table B.7.
    """
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    texts: list[str] = []
    for row in ds:
        if len(row.get("text", "")) > 100:
            texts.append(row["text"])
        if len(texts) >= max_docs:
            break
    return texts
