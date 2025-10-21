#  Copyright (c) 2025, Zhihao Dai
#  SPDX-License-Identifier: Apache-2
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from transformers import Qwen2ForCausalLM, Qwen2Tokenizer

from swift_gen.constants import CACHE_DIR


def main():
    model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

    model = Qwen2ForCausalLM.from_pretrained(
        model_name,
        dtype="auto",
        device_map="auto",
        cache_dir=CACHE_DIR,
    )
    tokenizer = Qwen2Tokenizer.from_pretrained(
        model_name,
        cache_dir=CACHE_DIR,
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
