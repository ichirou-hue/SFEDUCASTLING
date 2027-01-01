"""Локальная LLaVA 1.5. Импорт тяжёлых зависимостей только в потоке распознавания."""


def load(directory):
    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration, StoppingCriteria, StoppingCriteriaList

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    options = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(directory, **options)
    model = LlavaForConditionalGeneration.from_pretrained(
        directory, use_safetensors=True, torch_dtype=dtype, **options,
    ).to(device).eval()

    def predict(image, *, prompt, generate_kwargs, stop=None):
        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop is not None and stop.is_set()

        with torch.inference_mode():
            inputs = processor(images=image, text=f"USER: <image>\n{prompt}\nASSISTANT:",
                               return_tensors="pt").to(device, dtype)
            tokens = model.generate(**inputs, do_sample=False,
                                    stopping_criteria=StoppingCriteriaList([Cancelled()]),
                                    **generate_kwargs)
            answer = tokens[0, inputs["input_ids"].shape[1]:]
            return [{"generated_text": processor.decode(answer, skip_special_tokens=True)}]

    return predict
