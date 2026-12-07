"""Assistant answer of a training record: a header naming the output type, the target list as JSON, <|seg|>."""
import json

TARGET = 'Target:'           # one entry for all regions of the instruction
CATEGORIES = 'Categories:'   # one entry per category
INSTANCES = 'Instances:'     # one entry per instance, with its box [x1, y1, x2, y2] in [0, 1]


def format_answer(head, items):
    """items: [{"cls": k, "label": ..., ["bbox": ...]}], k = 1, 2, ... in list order."""
    return f'{head}\n{json.dumps(items, ensure_ascii=False)}<|seg|>'
