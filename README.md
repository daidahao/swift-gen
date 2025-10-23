# Swift-Gen

[![python](https://img.shields.io/badge/Python-3.13+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![pytorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![transformers](https://img.shields.io/badge/transformers-FFD21E.svg?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers/en/index)
[![license](https://img.shields.io/badge/license-Apache--2.0-000088.svg?style=for-the-badge)](./LICENSE)

`Swift-Gen` is a fine-tuned Qwen-2.5-Coder-1.5B model optimised for [Swift](https://swift.org/) code generation and explanation tasks. This repository contains all the scripts needed for data preparation, model fine-tuning, and inference.

While `Swift-Gen` is optimised for Swift language and Qwen models, all scripts herein are flexible enough for use with other programming languages and base models. Simply specify the desired language and model arguments when running the scripts.

## Get Started

### Setup Environment
Install [uv](https://docs.astral.sh/uv/), a modern Python package manager, for rapid environment setup.
```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Download Data
To facilitate model fine-tuning and evaluation, we would download the training and test data of [McEval](https://mceval.github.io). McEval is large a public benchmark and corpus for code generation and explanation in 40 programming languages including Swift.
```sh
uv run download_train_data.py
uv run download_test_data.py
```


<details>
<summary><strong>Other Language Support</strong></summary>

While `Swift-Gen` focuses on Swift, we can use all the scripts in this repository for other programming languages as well. Simply pass a `--language` argument to the download, fine-tune, and inference scripts:

```sh
# Download training data for Python
uv run download_train_data.py --language python
# Fine-tune model for Java
uv run finetune.py --language java
# Inference for JavaScript
uv run inference.py --language javascript
```

</details>

<details>
<summary><strong>Other Corpora</strong></summary>

While larger Swift corpora such as [The Stack](https://huggingface.co/datasets/bigcode/the-stack) and [v2](https://huggingface.co/datasets/bigcode/the-stack-v2) exist, they contain mostly source code files without paired instructions or solutions in natural languages and are more suitable for pre-training rather than fine-tuning.
McEval provides high-quality verified instruction-solution pairs that can improve instruction-following capabilities and is suitable for supervised fine-tuning.

</details>

## Fine-tune Model

With the data downloaded, we can now fine-tune the base model [`Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) for Swift code generation and explanation containing 998 instruction-solution pairs. Base model would be downloaded automatically at the start of the fine-tuning.

```sh
uv run finetune.py
```

Since the training dataset is small, it should take less than 30 minutes to fine-tune on a single GPU with more than 20 GB VRAM[^time]. Try reducing the batch size or using a smaller base model like `-0.5B-Instruct` if having out-of-memory issues.

[^time]: Fine-tuning a `1.5B-Instruct` model took 7 minutes on a NVIDIA 4090 GPU with 24GB VRAM. Actual training time may vary based on hardware and optimisations applied.

By default, the fine-tuned model would be saved to [`./checkpoints/final`](./checkpoints/final) folder. Model configuration, safetensor weights, and tokenizer files are located there.

<details>
<summary><strong>Choice of Model</strong></summary>

There are many other code-specialised LLMs publicly available, including [Qwen3-Coder](https://huggingface.co/collections/Qwen/qwen3-coder) (30B/480B), [StarCoder 2](https://github.com/bigcode-project/starcoder2) (3B/7B/15B), [Code Llama](https://arxiv.org/abs/2308.12950) (7B/13B/34B/70B).
Because most of those models are too large to fine-tune on a single GPU, `Swift-Gen` uses the 1.5B version of `Qwen2.5-Coder` to balance performance and resource requirements. Additionally, `Qwen2.5-Coder` series have shown strong performance on large-scale benchmarks like [BigCodeBench](https://huggingface.co/spaces/bigcode/bigcodebench-leaderboard).

While `Swift-Gen` uses `Qwen2.5-Coder` as the base model, we can fine-tune other models as well instead by simply specifying the `--pretrained-model-name-or-path` argument:
```sh
# Fine-tune using Qwen3-Coder-30B-A3B-Instruct
uv run finetune.py --pretrained-model-name-or-path "Qwen/Qwen3-Coder-30B-A3B-Instruct"
```

</details>

<details>
<summary><strong>Implementation and Optimisation</strong></summary>

To implement the fine-tuning script, I first followed the SFT recommendations from [Qwen 2.5 Coder's repository](https://github.com/QwenLM/Qwen3-Coder).
To enable efficient training on a single GPU, I applied some optimisation tweaks here:
- Accumulated gradients every 16 steps to simulate a larger batch size with limited VRAM (effective batch size is $2 \times 16 = 32$).
- Reduced the sequence length to 1024 tokens since most Swift instructions and solutions are short.
- Warmed up initial learning rate to adapt to the new dataset gradually at the start of training.
- Enforced left padding for instructions and right padding for solutions in tokenization to align with the autoregressive nature of the model.
- Used the optimised `scaled_dot_product_attention()` in PyTorch for faster and memory-efficient attention computation. Flash attention v2 is enabled on supported hardware.
- Reduced the training epochs to 3 since the dataset is small and to avoid overfitting.

</details>

<details>
<summary><strong>Advanced Configuration</strong></summary>

Many training hyper-parameters can be configured via command-line arguments. Run the following command to see all available options:
```sh
uv run finetune.py --help
```

```sh

 Usage: finetune.py [OPTIONS]

 Fine-tune the Qwen2 model on the specified local dataset.

╭─ Options ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ --pretrained-model-name-or-path                 TEXT     Pretrained model name or path [default: Qwen/Qwen2.5-Coder-1.5B-Instruct]     │
│ --cache-dir                                     TEXT     Cache directory for models [default: ./swift-gen/.cache]                      │
│ --data-dir                                      TEXT     Directory containing training data  [default: ./data/train]                   │
│ --language                                      TEXT     Programming language of the training data [default: swift]                    │
│ --max-length                                    INTEGER  Maximum sequence length for training [default: 1024]                          │
│ --per-device-train-batch-size                   INTEGER  Batch size per device during training [default: 2]                            │
│ --gradient-accumulation-steps                   INTEGER  Number of gradient accumulation steps [default: 16]                           │
│ --optimizer                                     TEXT     Optimizer to use during training [default: adamw_torch_fused]                 │
│ --learning-rate                                 FLOAT    Learning rate for training [default: 1e-05]                                   │
│ --lr-scheduler-type                             TEXT     Type of learning rate scheduler [default: cosine]                             │
│ --eval-steps                                    INTEGER  Number of steps between evaluations [default: 10]                             │
│ --save-steps                                    INTEGER  Number of steps between model saves [default: 10]                             │
│ --save-total-limit                              INTEGER  Maximum number of saved checkpoints to keep [default: 2]                      │
│ --logging-steps                                 INTEGER  Number of steps between logging [default: 1]                                  │
│ --num-train-epochs                              INTEGER  Number of training epochs [default: 3]                                        │
│ --warmup-steps                                  INTEGER  Number of warmup steps [default: 10]                                          │
│ --bf16                             --no-bf16             Use bf16 precision if available [default: no-bf16]                            │
│ --tf32                             --no-tf32             Use tf32 precision if available [default: no-tf32]                            │
│ --report-to                                     TEXT     Where to report training metrics [default: none]                              │
│ --config                                        TEXT     Configuration file.                                                           │
│ --install-completion                                     Install completion for the current shell.                                     │
│ --show-completion                                        Show completion for the current shell, to copy it or customize the            │
│                                                          installation.                                                                 │
│ --help                                                   Show this message and exit.                                                   │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯


```

</details>

## Inference

### Default Inference

Once the model is fine-tuned, we can run inference on the McEval test data, including Swift code generation, explanation, and completion tasks.
```sh
uv run inference.py
```

<details>
<summary><strong>Inference Outputs</strong></summary>

The inference outputs would be saved to [`./outputs/{task}/swift.jsonl`](./outputs/generation/swift.jsonl).
Each line of a `jsonl` file is a JSON object that contains instruction, solution, and generated response:
```json
{
    "task_id": "Swift/3",
    "instruction": "Write a Swift function `func maxWordCount(_ sentences: [String]) -> Int {` to ...",
    "generation": "Certainly! Below is the Swift function `maxWordCount` that ..."
    ...
}
```

</details>


<details>
<summary><strong>Base Model Inference</strong></summary>

For comparsion, we can run inference using the base model as well:

```sh
# Inference using the base model
uv run inference.py \
--pretrained-model-name-or-path "Qwen/Qwen2.5-Coder-1.5B-Instruct" \
--output-dir ./outputs_qwen_2.5_coder_1.5b
```

</details>


### Single Instruction Inference

`Swift-Gen` also provides a `generate()` method for producing a single response from an instruction:
```python
from swift_gen import generate

generate("Design a SwiftUI application that simulates a simple phone dialer interface.")
```


<details>
<summary><strong>Advanced Options</strong></summary>

We can also configure the model used and maximum reponse length via `generate()` method arguments. For example:
```python
# Use pre-trained `1.5B-Instruct` and max length 512
generate(
    instruction=...,
    model_name_or_path="Qwen/Qwen2.5-Coder-1.5B-Instruct",
    max_new_tokens=512,
)
```

</details>

### Custom Inference
We can also run inference on custom instructions in batches.

<details>
<summary><strong>Prepare Data</strong></summary>

Prepare a `swift.jsonl` file in the [`./data/test/custom`](./data/test/custom) folder. Each line should be a JSON object with `task_id` and `instruction` fields:
```json
{"task_id": "Swift/Custom1", "instruction": "Create a SwiftUI view that displays a contacts list."}
```

</details>

<details open>
<summary><strong>Run Inference</strong></summary>

Run the inference script specifying the custom task:
```sh
uv run inference.py --tasks custom
```
The inference outputs would be saved to [`./outputs/custom/swift.jsonl`](./outputs/custom/swift.jsonl).


</details>


## Results

`Swift-Gen` demonstrates improved performance over the base model on McEval benchmark for Swift code generation and explanation.
For code generation, `Swift-Gen` shows less missing symbols, better syntactic correctness and structural accuracy.
For code explanation, `Swift-Gen` provides more accurate and detailed explanations of Swift code snippets.

Here we provide some example outputs from both the base and fine-tuned models:

<details>
<summary>Generation - Swift/3</summary>
<table style="width:100%">
<tr>
    <th>Instruction</th>
    <th>Solution</th>
</tr>
<tr>
    <td>

Write a Swift function `func maxWordCount(_ sentences: [String]) -> Int {` to solve the following problem:

Returns the maximum number of words found in any single sentence within the given array of sentences.
A sentence is composed of words separated by a single space, and there are no leading or trailing spaces.
```
>>> maxWordCount(["Hello world", "Swift is amazing"])
3
>>> maxWordCount(["The quick brown fox", "jumps over the lazy dog"])
5
```


</td>
    <td>

```swift
var maxCount = 0
for sentence in sentences {
let wordCount = sentence.split(separator: " ").count
maxCount = max(maxCount, wordCount)
}
return maxCount
}

```

</td>
</tr>
<tr>
    <th>Base Model Output</th>
    <th>Finetuned Model Output</th>
</tr>
<tr>
    <td>

To solve the problem of finding the maximum number of words in any single sentence within an array of sentences, we can follow these steps:

1. Split each sentence into words using the `components(separatedBy:)` method.
2. Count the number of words in each sentence.
3. Return the maximum count among all sentences.

Here's the implementation of the `maxWordCount` function in Swift:

```swift
func maxWordCount(_ sentences: [String]) -> Int {
    // Initialize the maximum word count to 0
    var maxWords = 0

    // Iterate through each sentence in the array
    for sentence in sentences {
        // Split the sentence into words using spaces
        let words = sentence.components(separatedBy: " ")

        // Count the number of words in the current sentence
        let wordCount = words.count

        // Update the maximum word count if the current sentence has more words
        if wordCount > maxWords {
            maxWords = wordCount
        }
    }

    // Return the maximum word count
    return maxWords
}

// Test cases
print(maxWordCount(["Hello world", "Swift is amazing"])) // Output: 3
print(maxWordCount(["The quick brown fox", "jumps over the lazy dog"])) // Output: 5
```

**Explanation:**
1. **Initialization**: We initialize `maxWords` to 0. This variable will keep track of the highest number of words found in any sentence.
2. **Iteration**: We iterate through each sentence in the input array `sentences`.
3. **Splitting Sentences**: For each sentence, we use the `components(separatedBy:)` method to split it into an array of words.
4. **Counting Words**: We get the count of words in the current sentence using `words.count`.
5. **Updating Maximum**: If the count of words in the current sentence is greater than `maxWords`, we update `maxWords` with this new value.
6. **Returning Result**: After iterating through all sentences, we return `maxWords`.

This approach ensures that we efficiently find the maximum word count across all sentences in the given array.

</td>
    <td>

Certainly! Below is the Swift function `maxWordCount` that takes an array of sentences as input and returns the maximum number of words found in any single sentence.

```swift
func maxWordCount(_ sentences: [String]) -> Int {
    // Initialize the maximum word count with 0
    var maxWordCount = 0

    // Iterate through each sentence in the array
    for sentence in sentences {
        // Split the sentence into words using the space character as a delimiter
        let words = sentence.split(separator: " ")

        // Update the maximum word count if the current sentence has more words
        maxWordCount = max(maxWordCount, words.count)
    }

    return maxWordCount
}

// Test cases
print(maxWordCount(["Hello world", "Swift is amazing"])) // Output: 3
print(maxWordCount(["The quick brown fox", "jumps over the lazy dog"])) // Output: 5
```

**Explanation:**
1. **Initialization**: We start by initializing `maxWordCount` to 0. This variable will keep track of the highest number of words encountered in any single sentence.
2. **Iteration**: We iterate through each sentence in the provided array using a `for` loop.
3. **Splitting Sentences**: For each sentence, we use the `split(separator:)` method to split it into an array of words. The separator is a space (`" "`).
4. **Updating Maximum Word Count**: After splitting the sentence, we update `maxWordCount` to be the maximum value between its current value and the number of words in the current sentence.
5. **Return Result**: Finally, we return the value of `maxWordCount`.

This function should correctly compute the maximum number of words across all sentences in the given array.

</td>
</tr>
</table>
</details>

<details>
<summary>Explanation - Swift/14</summary>
<table style="width:100%">
<tr>
    <th>Instruction</th>
    <th>Docstring</th>
</tr>
<tr>
    <td>

```swift
func canFormPairs(_ nums: [Int]) -> Bool {
var countMap = [Int: Int]()

for num in nums {
countMap[num, default: 0] += 1
}

for (_, count) in countMap {
if count % 2 != 0 {
return false
}
}

return true
}
```

Provide a concise natural language description (docstring) of the Swift code in English using at most 500 characters.

</td>
    <td>


Determines whether the array 'nums' can be divided into pairs such that each pair consists of equal elements.
Each element must belong to exactly one pair.
```
>>> canFormPairs([1, 2, 2, 1])
True // Can be divided into pairs (1,1) and (2,2).
>>> canFormPairs([1, 2, 3, 4, 5, 6])
False // Cannot form pairs with equal elements.
```

</td>
</tr>
<tr>
    <th>Base Model Output</th>
    <th>Finetuned Model Output</th>
</tr>
<tr>
    <td>

This function checks if an array of integers can be divided into pairs such that each pair sums up to zero. It uses a dictionary to keep track of the frequency of each number in the array. If any number appears an odd number of times, it means there's no way to form a pair with it, so the function returns `false`. Otherwise, it returns `true`. This solution efficiently determines the possibility of forming pairs without needing to sort or iterate through the array multiple times.

</td>
    <td>

This function checks if an array of integers can be paired into pairs where each pair consists of identical elements. It uses a dictionary to count occurrences of each number. If any number has an odd count, it cannot form a pair, so the function returns `false`. Otherwise, all numbers have even counts and can form pairs, returning `true`.

</td>
</tr>
</table>
</details>

<details>
<summary>Explanation - Swift/11</summary>
<table style="width:100%">
<tr>
    <th>Instruction</th>
    <th>Docstring</th>
</tr>
<tr>
    <td>

```swift
func removeAnagramWords(_ words: [String]) -> [String] {
var result = words
var i = 1
while i < result.count {
if isAnagram(result[i], result[i - 1]) {
result.remove(at: i)
} else {
i += 1
}
}
return result
}

func isAnagram(_ word1: String, _ word2: String) -> Bool {
return word1.sorted() == word2.sorted()
}
```

Provide a concise natural language description (docstring) of the Swift code in English using at most 500 characters.

</td>
    <td>


Repeatedly removes an element from 'words' at index 'i' if 'words[i]' and 'words[i - 1]' are anagrams,
until no such pairs are left. Returns the modified 'words' array.
```
>>> removeAnagramWords(["ab", "ba", "cd", "dc", "e"])
["ab", "cd", "e"] // "ba" and "dc" are removed as they are anagrams of their previous elements.
>>> removeAnagramWords(["abc", "cba", "bac", "acb"])
["abc"] // Sequential removal of anagrams results in ["abc", "bac"], then ["abc"].
```

</td>
</tr>
<tr>
    <th>Base Model Output</th>
    <th>Finetuned Model Output</th>
</tr>
<tr>
    <td>

This Swift function `removeAnagramWords` takes an array of strings as input and returns a new array with any duplicate anagrams removed. It works by comparing each string with every other string in the array, sorting them alphabetically, and checking if they are equal. If two sorted versions of strings are equal, it means they are anagrams and should be removed from the array. The function iterates over the array starting from the second element and compares each pair of adjacent elements until all duplicates have been removed.

</td>
    <td>

This function removes all anagrams from a given array of strings `words`. It does so by iterating through the list and checking if each string is an anagram of the previous one using the `isAnagram` function. If it is not an anagram, the current string is kept; otherwise, it is removed from the array. The process continues until no more anagrams can be found. The final array without any anagrams is returned.

</td>
</tr>
</table>
</details>

<!--
### Evaluate
```sh
uv run evaluate.py --model_name_or_path <path_to_finetuned_model>
``` -->


## Citation
If you find `Swift-Gen` useful, please consider citing this repository:
```
@software{dai2025swiftgen,
    author = {Dai, Zhihao},
    month = oct,
    title = {{Swift-Gen: A Swift Code Generation Library}},
    url = {https://github.com/daidahao/swift-gen},
    version = {0.0.1},
    year = {2025}
}
```

## License
This project is licensed under Apache-2.0. See [LICENSE](./LICENSE) for details.
