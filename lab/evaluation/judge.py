import torch
from core.runtime import device


class Judge:
    def __init__(self, judge_id="qwen25"):
        from core.settings import EXTRA, JUDGES
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        path = JUDGES[judge_id]
        model_cls = Qwen2_5_VLForConditionalGeneration
        kwargs = {}
        if judge_id in EXTRA:
            from transformers import AutoModelForImageTextToText

            model_cls = AutoModelForImageTextToText
        if judge_id == "qwen3":
            from transformers import Qwen3VLForConditionalGeneration

            model_cls = Qwen3VLForConditionalGeneration
            free = torch.cuda.mem_get_info()[0] // 2**30
            kwargs = dict(
                device_map="auto", max_memory={0: f"{max(1, free - 5)}GiB", "cpu": "76GiB"}
            )
        self.processor = AutoProcessor.from_pretrained(
            path, local_files_only=True, use_fast=False
        )
        self.model = model_cls.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **kwargs,
        ).eval()
        if not kwargs:
            self.model.to(device)

    def __call__(self, im, question, max_tokens=12):
        return self._generate([im], question, max_tokens, batch=False)[0]

    def predict(self, images, question):
        return self._generate(images, question, 6, batch=True)

    @torch.inference_mode()
    def _generate(self, images, question, max_tokens, *, batch):
        p = self.processor
        msg = [
            dict(role="user", content=[dict(type="image"), dict(type="text", text=question)])
        ]
        text = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        generation = {}
        if batch:
            p.tokenizer.padding_side = "left"
            generation["pad_token_id"] = p.tokenizer.eos_token_id
        inputs = p(
            text=[text] * len(images), images=images, return_tensors="pt", padding=batch
        ).to(device)
        tokens = self.model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False, **generation
        )
        answers = tokens[:, inputs.input_ids.shape[1] :]
        return [s.strip() for s in p.batch_decode(answers, skip_special_tokens=True)]
