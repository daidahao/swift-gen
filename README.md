# Project

### Download Data
```sh
uv run download_train_data.py
uv run download_test_data.py
```

### Fine-tune Model
```sh
uv run finetune.py
```

### Inference
```sh
uv run inference.py --pretrained-model-name-or-path "Qwen/Qwen2.5-Coder-0.5B-Instruct" --output_dir ./outputs_qwen_2.5_coder_0.5b
uv run inference.py --pretrained-model-name-or-path "Qwen/Qwen2.5-Coder-1.5B-Instruct" --output-dir ./outputs_qwen_2.5_coder_1.5b
uv run inference.py
```

### Examples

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


### Evaluate
```sh
uv run evaluate.py --model_name_or_path <path_to_finetuned_model>
```
