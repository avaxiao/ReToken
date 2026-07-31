"""Data adapter for ReToken training on InternVL3.5-8B.

Consumes the SAME MIRAGE files the Qwen pipeline uses (no data edits): each
example is multi-image with a per-image relevance list:

    {
      "image": ["coco/.../a.jpg", "gqa/.../b.jpg", ...],   # N image paths
      "relevant_images": [1, 0, 0, ...],                    # N labels (0/1)
      "conversations": [{"from":"human","value":"<image>\\n<image>...question"},
                        {"from":"gpt","value":"answer..."}]
    }

We build the FULL conversation (prompt + answer) so a future `combination`
(retrieval + LM) loss has answer tokens + labels, and record `answer_start`
(the boundary where the answer begins). The model's two-pass forward
(retoken_patch.py) uses:
  * tokens [0, answer_start)  + X_r  -> retrieval BCE  (X_r sits right BEFORE
    the answer and never sees answer tokens),
  * the full sequence + labels       -> LM loss (combination only).

Each image is one 448x448 tile (num_image_token=256), so image i == the i-th
256-token run of <IMG_CONTEXT> -- a clean frame->token-span map for per-frame
value-mean pooling.
"""

import json
import os

import torch
from torch.utils.data import Dataset

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from internvl.conversation import get_conv_template
from internvl.train.constants import (IMG_CONTEXT_TOKEN, IMG_END_TOKEN,
                                       IMG_START_TOKEN, IMAGENET_MEAN, IMAGENET_STD)

IGNORE_INDEX = -100


def _build_transform(input_size):
    """Picklable eval transform (the repo's build_transform uses lambdas, which
    DataLoader workers can't pickle). RGB conversion is done in _load_image."""
    return T.Compose([
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class ReTokenDataset(Dataset):
    def __init__(self, anno_path, data_root, tokenizer, num_image_token=256,
                 image_size=448, template_name='internvl2_5', system_message=None,
                 max_images=30, pad2square=False, normalize_type='imagenet'):
        with open(anno_path) as f:
            self.data = json.load(f)
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.num_image_token = num_image_token
        self.image_size = image_size
        self.template_name = template_name
        self.system_message = system_message
        self.max_images = max_images
        self.transform = _build_transform(image_size)
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        # internvl2_5 is ChatML; the user/question turn ends with <|im_end|>.
        self.im_end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
        assert self.im_end_id is not None and self.im_end_id != tokenizer.unk_token_id, \
            "could not resolve <|im_end|> id for the retrieval-token boundary"

    def __len__(self):
        return len(self.data)

    def _load_image(self, rel_path):
        from PIL import Image
        path = rel_path if os.path.isabs(rel_path) else os.path.join(self.data_root, rel_path)
        return Image.open(path).convert('RGB')

    def _build_template(self, question, answer):
        t = get_conv_template(self.template_name)
        if self.system_message is not None:
            t.system_message = self.system_message
        t.append_message(t.roles[0], question)
        t.append_message(t.roles[1], answer)
        return t

    def __getitem__(self, idx):
        item = self.data[idx]
        images = list(item['image'])
        labels_rel = list(item['relevant_images'])
        assert len(images) == len(labels_rel), \
            f"image/relevant_images length mismatch at idx {idx}"

        # Cap #images to keep N*num_image_token within model_max_length, while
        # preserving positives (relevant frames) + some negatives.
        if len(images) > self.max_images:
            pos = [i for i, y in enumerate(labels_rel) if y]
            neg = [i for i, y in enumerate(labels_rel) if not y]
            keep = sorted(pos[:self.max_images]
                          + neg[:max(0, self.max_images - len(pos[:self.max_images]))])
            images = [images[i] for i in keep]
            labels_rel = [labels_rel[i] for i in keep]

        n_img = len(images)
        pixel_values = torch.stack([self.transform(self._load_image(p)) for p in images])

        # Human turn already has one <image> per image -> expand to image blocks.
        question = item['conversations'][0]['value']
        answer = item['conversations'][1]['value'] if len(item['conversations']) > 1 else ''
        image_block = f'{IMG_START_TOKEN}{IMG_CONTEXT_TOKEN * self.num_image_token}{IMG_END_TOKEN}'
        for _ in range(n_img):
            question = question.replace('<image>', image_block, 1)

        # Full conversation (prompt + answer) and the prompt-only prefix, so we
        # can mask labels and locate the answer boundary.
        full_prompt = self._build_template(question, answer).get_prompt()
        prompt_only = self._build_template(question, None).get_prompt()

        ids = self.tokenizer(full_prompt, return_tensors='pt',
                             add_special_tokens=False).input_ids[0]
        prompt_ids = self.tokenizer(prompt_only, return_tensors='pt',
                                    add_special_tokens=False).input_ids[0]
        ans_start = prompt_ids.size(0)            # where the answer begins (LM pass)
        labels = ids.clone()
        labels[:ans_start] = IGNORE_INDEX

        # Retrieval boundary: the QUESTION's <|im_end|> (end of the user turn,
        # BEFORE the assistant header), matching the Qwen reference which
        # positions the retrieval token at that im_end. prompt_only ends with the
        # assistant header, so the LAST <|im_end|> in it is the user turn's.
        imend_pos = (prompt_ids == self.im_end_id).nonzero(as_tuple=False).flatten()
        assert imend_pos.numel() > 0, "no <|im_end|> found in prompt"
        q_imend_idx = int(imend_pos[-1])         # index of the question's im_end
        question_end = q_imend_idx + 1           # retrieval pass uses ids[:question_end]

        # all image tokens must lie within the question region
        n_ctx = int((ids[:question_end] == self.img_context_token_id).sum())
        assert n_ctx == n_img * self.num_image_token, \
            f"question IMG_CONTEXT count {n_ctx} != {n_img}*{self.num_image_token} at idx {idx}"

        return dict(
            input_ids=ids,
            labels=labels,
            attention_mask=torch.ones_like(ids),
            answer_start=torch.tensor(ans_start, dtype=torch.long),
            question_end=torch.tensor(question_end, dtype=torch.long),
            pixel_values=pixel_values,
            image_flags=torch.ones(n_img, dtype=torch.long),
            relevant_images=torch.tensor(labels_rel, dtype=torch.long),
            num_images=n_img,
        )


class ReTokenCollator:
    """Right-pads input_ids/labels/attention_mask, concatenates per-image tensors
    across the batch, keeps relevant_images / answer_start / num_images per sample."""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(f['input_ids'].size(0) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            ids = f['input_ids']
            pad = max_len - ids.size(0)
            input_ids.append(torch.cat([ids, ids.new_full((pad,), self.pad_token_id)]))
            attn.append(torch.cat([f['attention_mask'], f['attention_mask'].new_zeros(pad)]))
            labels.append(torch.cat([f['labels'], f['labels'].new_full((pad,), IGNORE_INDEX)]))
        return dict(
            input_ids=torch.stack(input_ids),
            labels=torch.stack(labels),
            attention_mask=torch.stack(attn),
            answer_start=torch.stack([f['answer_start'] for f in features]),
            question_end=torch.stack([f['question_end'] for f in features]),
            pixel_values=torch.cat([f['pixel_values'] for f in features], dim=0),
            image_flags=torch.cat([f['image_flags'] for f in features], dim=0),
            relevant_images=[f['relevant_images'] for f in features],
            num_images=[f['num_images'] for f in features],
        )
