from transformers import AutoModelForCausalLM, AutoTokenizer

from swift_gen.constants import FINAL_DIR, SYSTEM_MESSAGE


def generate(
    instruction: str,
    model_name_or_path: str = str(FINAL_DIR),
    max_new_tokens: int = 1024,
) -> str:
    """Generate a response using the fine-tuned model"""
    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, dtype="auto", device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    # Apply chat template
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": instruction},
    ]
    texts = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Tokenize instructions
    tok = tokenizer(
        texts,
        return_tensors="pt",
        return_length=True,
    )

    # Generate responses
    input_ids = tok.input_ids.to(model.device)
    attention_mask = tok.attention_mask.to(model.device)
    generated_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
    )

    # Truncate the responses
    generated_ids = [
        gen_ids[input_len:] for gen_ids, input_len in zip(generated_ids, tok.length)
    ]

    # Decode the reponse token ids
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response
