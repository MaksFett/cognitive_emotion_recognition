import torch

from transformers import AutoTokenizer

from multitask_model import MultiTaskRoberta


tokenizer = AutoTokenizer.from_pretrained(
    "roberta-base"
)

model = MultiTaskRoberta()

text = "I was extremely happy after receiving the award."

batch = tokenizer(
    text,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=128
)

with torch.no_grad():

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"]
    )

print(
    outputs["emotion_logits"].shape
)

print(
    outputs["appraisal_scores"].shape
)