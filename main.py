from transformers import Qwen2ForCausalLM, Qwen2Tokenizer

cache_dir = "./.cache"


def main():
    model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

    model = Qwen2ForCausalLM.from_pretrained(
        model_name,
        dtype="auto",
        device_map="auto",
        cache_dir=cache_dir,
    )
    tokenizer = Qwen2Tokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
    )

    prompt = "write a quick sort algorithm."
    system_message = (
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    )
    messages = [
        {
            "role": "system",
            "content": system_message,
        },
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(**model_inputs, max_new_tokens=512)
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
