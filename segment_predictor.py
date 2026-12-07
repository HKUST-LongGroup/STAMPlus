import torch
torch.backends.cuda.enable_cudnn_sdp(False)   # the cuDNN attention backend gives wrong generations on some GPUs
from PIL import Image
from transformers import AutoProcessor
from model.seg_qwen_vl import SegQwenVL


def find_image_patch_info(image_pad_id, input_ids: torch.Tensor):
    """Number of consecutive <|image_pad|> tokens, searched from the end of input_ids."""
    input_ids_list = input_ids.squeeze().tolist()

    reversed_input_ids_list = input_ids_list[::-1]

    try:
        start_idx_rev = reversed_input_ids_list.index(image_pad_id)
        end_idx_rev = start_idx_rev

        while end_idx_rev + 1 < len(reversed_input_ids_list) and reversed_input_ids_list[
            end_idx_rev + 1] == image_pad_id:
            end_idx_rev += 1

        num_patches = (end_idx_rev - start_idx_rev) + 1
        return num_patches
    except ValueError:
        raise RuntimeError("no <|image_pad|> tokens in input_ids")


class GenerativeSegmenter:
    """STAMPlus inference: Phase 1 generates the target list, Phase 2 predicts all mask tokens in one pass."""

    def __init__(self, model_path: str, min_pixels, max_pixels, **kwargs):
        self.device = kwargs.get("device_map", "cuda" if torch.cuda.is_available() else "cpu")
        self.model = SegQwenVL.from_pretrained(model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, **kwargs)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, min_pixels=min_pixels,
                                                       max_pixels=max_pixels)
        self.tokenizer = self.processor.tokenizer
        self._add_special_tokens()

        # ids of the special tokens
        self.yes_token_id = self.tokenizer.convert_tokens_to_ids("<|yes|>")
        self.no_token_id = self.tokenizer.convert_tokens_to_ids("<|no|>")
        self.seg_token_id = self.tokenizer.convert_tokens_to_ids("<|seg|>")
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids("<|mask|>")
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        self.eos_token_id = self.tokenizer.eos_token_id
        self.model.mask_token_id = self.mask_token_id
        if hasattr(self.model, "base_model"):
            self.model.base_model.config.mask_token_id = self.mask_token_id
        # the mask block is followed by '<|im_end|>\n', as in the training sequences
        self.tail_ids = torch.tensor(self.tokenizer.encode('<|im_end|>\n', add_special_tokens=False),
                                     dtype=torch.long, device=self.device)

    def _add_special_tokens(self):
        special_tokens = {'additional_special_tokens': ["<|seg|>", "<|mask|>", "<|yes|>", "<|no|>"]}
        num_added = self.tokenizer.add_special_tokens(special_tokens)
        if num_added > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    @torch.no_grad()
    def generate_with_segmentation(self, image: Image.Image, prompt: str, assistant_prefix=None):
        """-> (one array of class logits [1, 200, h, w] per <|seg|> on the visual-token grid, or None;
        response text)."""
        messages = [{"role": "user", "content": [{"image": image}, {"text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if assistant_prefix:   # the answer starts with this text, e.g. a given target list
            text += assistant_prefix
        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        merge_size = self.processor.image_processor.merge_size

        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_len = inputs['input_ids'].shape[1]
        image_grid_thw = inputs['image_grid_thw']
        attention_mask_raw = inputs['attention_mask']

        # Phase 1 stops at <|seg|> or at the end of the turn
        if isinstance(self.eos_token_id, (list, tuple)):
            eos_ids = list(self.eos_token_id) + [self.seg_token_id]
        else:
            eos_ids = [self.eos_token_id, self.seg_token_id]
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=1024,
            use_cache=True,
            return_dict_in_generate=True,
            eos_token_id=eos_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,
        )
        sequence = outputs.sequences[0]
        response_text = self.tokenizer.decode(sequence[prompt_len:], skip_special_tokens=True)

        seg_indices = torch.where(sequence == self.seg_token_id)[0].tolist()
        if not seg_indices:  # text-only answer
            return None, response_text

        num_patches = find_image_patch_info(self.image_pad_id, inputs['input_ids'])
        h_grid, w_grid = [int(v) // merge_size for v in image_grid_thw[-1][1:]]

        # Phase 2: one forward pass per <|seg|> over the prefix, the mask tokens and the tail
        all_segmentation_masks = []
        for idx in seg_indices:
            sliced_len = idx + 1
            attention_mask = attention_mask_raw[:, :sliced_len]
            mask_query_ids = torch.full((num_patches,), self.mask_token_id, dtype=torch.long, device=self.device)
            mask_ids = torch.cat([sequence[:sliced_len], mask_query_ids, self.tail_ids])[None]
            n_new = num_patches + sliced_len - int(attention_mask[0].sum()) + self.tail_ids.numel()
            mask_attention = torch.cat(
                [attention_mask, torch.ones((1, n_new), dtype=torch.long, device=self.device)], dim=1)

            seg_forward_outputs = self.model(
                input_ids=mask_ids,
                attention_mask=mask_attention,
                image_grid_thw=image_grid_thw,
                pixel_values=inputs['pixel_values'],
                return_dict=True,
                do_classification=True
            )
            mask_logits = seg_forward_outputs.bi_logits[0].permute(1, 0).view(1, -1, h_grid, w_grid)
            all_segmentation_masks.append(mask_logits.float().detach().cpu().numpy())

        return all_segmentation_masks, response_text


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True, help='Hugging Face id (e.g. JiaZL/STAMPlus-2B) or local directory')
    ap.add_argument('--image', required=True)
    ap.add_argument('--prompt', default='Please segment "the person on the left" in the image.')
    args = ap.parse_args()
    seg = GenerativeSegmenter(args.model_path, device_map='cuda', min_pixels=1024 * 28 * 28, max_pixels=1280 * 28 * 28)
    masks, text = seg.generate_with_segmentation(Image.open(args.image).convert('RGB'), args.prompt)
    print(text)
    print('mask logits:', [tuple(getattr(m, 'shape', ())) for m in masks or []])
