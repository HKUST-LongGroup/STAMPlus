"""LLaVA-1.5 instruction data (llava_v1_5_mix665k.json) in the record format of the other sources: one image per
sample, attached to the first user turn, "<image>" placeholders removed; samples without an image are skipped.

    python -m data_tools.builders.llava       # images/llava/llava_v1_5_mix665k.json -> instructions/llava.json
"""
import json
import os

from stamplus_paths import INSTRUCTIONS, LLAVA_IMAGES

SRC = os.path.join(LLAVA_IMAGES, 'llava_v1_5_mix665k.json')
DST = os.path.join(INSTRUCTIONS, 'llava.json')


def convert(item):
    if not item.get('image'):
        return None
    msgs = []
    for turn in item['conversations']:
        role = 'user' if turn['from'] == 'human' else 'assistant'
        text = turn['value'].replace('<image>\n', '').replace('\n<image>', '').replace('<image>', '').strip()
        content = [{'type': 'text', 'text': text}]
        if role == 'user' and not msgs:
            content = [{'type': 'image'}] + content
        msgs.append({'role': role, 'content': content})
    return {'images': [os.path.join(LLAVA_IMAGES, item['image'])], 'messages': msgs}


def main():
    data = json.load(open(SRC))
    out = [r for r in map(convert, data) if r is not None]
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    json.dump(out, open(DST, 'w'), ensure_ascii=False)
    print(f'{len(out)} of {len(data)} LLaVA samples -> {DST}')


if __name__ == '__main__':
    main()
