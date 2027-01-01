# Pico Pro | Results and sources

Final scorecard · Includes fixed samples · 2027-01-01 11:28:20 UTC

**Suggested launch wording**

Pico Pro fits in one 3.75 GB HTML file and runs offline. On a Mac, it scored above GPT-3.5’s published March 2023 figures on six of seven benchmarks. WinoGrande was the loss, at 72.1% versus 81.6%. Four public splits were complete. MMLU and HellaSwag used 2,048 questions each, and DROP used 8,192. The comparison uses different prompts, ranks the offered letters on multiple choice and tests both WinoGrande answer orders. OpenAI used a private HellaSwag holdout, so its score and this public validation result are not directly comparable.

## Seven benchmarks

Reference scores and demonstration counts come from [OpenAI’s GPT-4 Technical Report, March 2023, Table 2](https://arxiv.org/pdf/2303.08774v1#page=7). Higher is better. DROP reports F1 × 100, HumanEval reports pass@1 in percent, and the other rows report accuracy in percent. All gaps are in points. A count in parentheses is the number of questions scored.

| Benchmark | Shots | GPT-3.5 | Pico 9B (n) | Gap | Pico 4B (n) | Gap |
|---|---:|---:|---:|---:|---:|---:|
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | 5 | 70.0 | 77.5 (2,048)† | +7.5 | 69.5 (200)† | −0.5 |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) | 10 | 85.5 | 86.4 (2,048)† | +0.9 | 74.5 (200)† | −11.0 |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | 25 | 85.2 | 94.4 (1,172) | +9.2 | 90.5 (200)† | +5.3 |
| [WinoGrande](https://huggingface.co/datasets/allenai/winogrande) | 5 | 81.6 | 72.1 (1,267) | −9.5 | 67.5 (200)† | −14.1 |
| [HumanEval](https://github.com/openai/human-eval) | 0 | 48.1 | 84.1 (164) | +36.0 | 78.0 (164) | +29.9 |
| [DROP](https://allenai.org/data/drop) | 3 | 64.1 | 66.8 (8,192)† | +2.7 | 65.2 (200)† | +1.1 |
| [GSM8K](https://github.com/openai/grade-school-math) | 5 | 57.1 | 92.4 (1,319) | +35.3 | 86.5 (200)† | +29.4 |

- **Pico Pro 9B** · 6 above, 0 tied, 1 below. 16,210 questions across 4 complete splits and 3 fixed samples.
- **Pico Pro 4B** · 4 above, 0 tied, 3 below. 1,364 questions across 1 complete split and 6 fixed samples.

**WinoGrande was the only 9B loss.** The 9B file scored 72.1% against 81.6%, a gap of −9.5 points across all 1,267 public validation items. The 4B file scored 67.5% on its 200-item sample. Its other losses were MMLU and HellaSwag.

**Saved answers and counted answers.** All 16,496 saved 9B answers were graded. The table counts 16,210 under the predeclared rule that only finished stages qualify. DROP stopped at 8,478 of 9,536. Its last completed sample was 8,192. Including the 286 additional answers gives 66.7794 F1, also 66.8 when rounded. Those last answers belong to an incomplete, source-ordered batch. The table counts all 1,364 saved 4B answers.

**How much the gap means.** The HellaSwag lead is 0.9 points. Its sampling interval includes the historical 85.5, and the evaluation sets differ. The six higher point scores support a qualified historical comparison, not a general claim of superiority.

† A fixed sample of a larger split. Approximate 95% intervals below address sampling within the public split only. They do not measure other evaluation differences. The order and stage boundaries were fixed in advance.

| Edition | Sample | Coverage | Approx. 95% interval |
|---|---|---:|---:|
| 9B | MMLU | 2,048 / 14,042 | 75.8–79.2 |
| 9B | HellaSwag | 2,048 / 10,042 | 85.1–87.7 |
| 9B | DROP | 8,192 / 9,536 | 66.5–67.2 |
| 4B | MMLU | 200 / 14,042 | 63.1–75.9 |
| 4B | HellaSwag | 200 / 10,042 | 68.5–80.5 |
| 4B | ARC-Challenge | 200 / 1,172 | 86.8–94.2 |
| 4B | WinoGrande | 200 / 1,267 | 61.5–73.5 |
| 4B | DROP | 200 / 9,536 | 58.9–71.4 |
| 4B | GSM8K | 200 / 1,319 | 82.1–90.9 |

[Table 11](https://arxiv.org/pdf/2303.08774v1#page=31) identifies OpenAI’s HellaSwag holdout as private. These runs use public validation for HellaSwag and WinoGrande, the original development archive for DROP, and test splits for MMLU, ARC-Challenge, HumanEval and GSM8K. Scores are compared at the paper’s one-decimal precision. A narrow point lead does not establish a reliable advantage on unseen questions.

## How the files were measured

| Source model | Bytes | Parameters retained | Mac tok/s | Android emulator tok/s |
|---|---:|---:|---:|---:|
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | 3,746,615,796 | 7,590,654,464 | 58.211 | 4.205 |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | 1,892,767,138 | 3,821,710,336 | 87.407 | 6.796 |

The timing prompt was “Why does the Moon have phases? One short sentence.” The chat UI used normal sampling, with Think off. Decode speed is the number of tokens after the first divided by time from first to last token. Loading and prompt processing are excluded. Both files include all model weights, a compact tokenizer, WebGPU and WebAssembly engines, a 4,096-token context and the required notices.

- **9B on Mac** · WebGPU in offline Chrome 159.0.8154.113 on an Apple M5 Pro with 48 GiB. Three fresh profiles gave 57.03–58.82 tok/s. Median ready time was 33.05 s and median time to the first token after submission was 111 ms. A second, longer question gave a median 57.92 tok/s.
- **9B on the Android emulator** · One 20-token reply in Chrome 145.0.7632.218 on an ARM64 Android 17 Pixel 6 profile with 6 GiB. 69.65 s to load and 3.87 s to the first token. The file opened through Files with airplane mode on and Wi-Fi off. Backend was WebAssembly SIMD.
- **4B on Mac** · WebGPU in offline Chrome 159.0.8154.113 on an Apple M5 Pro with 48 GiB. Three fresh profiles gave 87.34–87.51 tok/s. Median ready time was 17.27 s and median time to the first token after submission was 65 ms. A second, longer question gave a median 88.45 tok/s.
- **4B on the Android emulator** · One 37-token reply in Chrome 145.0.7632.218 on an ARM64 Android 17 Pixel 6 profile with 6 GiB. 38.32 s to load and 1.99 s to the first token. The file opened through Files with airplane mode on and Wi-Fi off. Backend was WebAssembly SIMD.

On 1 January 2027, both delivered copies were hash-verified and reopened from Downloads in fresh offline Chrome profiles. Each finished loading via WebGPU, returned “OK” to a short chat check and made zero HTTP requests. See the two reopened.json receipts in the evidence bundle.

Emulation runs on the Mac. It establishes local file loading and one reply on the tested guest. It cannot establish physical phone speed or certify support for other devices. The benchmark columns use the Mac GPU. The CPU path also quantizes activations and can give different answers.

### A chat failure worth knowing about

The ordinary chat UI samples replies. In an interaction test we asked how many games nine teams play if each pair meets once, then interrupted Think using **Answer now**. The restart completed, but the larger file answered 45 in both runs and the smaller file answered 18 in one. The correct answer is 36. The other small-file response took 276 tokens despite the request for a number. The evidence includes these failures. They are separate from the fixed benchmark runs.

## What counts as an answer

Each column comes from a single identified HTML file running locally in a fresh sandboxed Chrome process with network access blocked. The runner used the file’s model, tokenizer and greedy decoding. Chat normally samples. No retrieval, fine-tuning on the tasks, calculator, external model, browser lookup or Think draft was used in the primary evaluation.

All four multiple-choice tasks use the highest next-token logit among the offered letters. HellaSwag used ten demonstrations spanning both source genres and asked for the authentic continuation. WinoGrande used two passes per question, once in each option order, and summed the aligned letter logits. Each pass had five examples. This differs from freely generating an arbitrary token. The ordinary first token and unrotated answer are also recorded.

| Edition | Task | Primary | First view, letters only | First free token | Valid free letters |
|---|---|---:|---:|---:|---:|
| 9B | MMLU | 77.5 | 77.5 | 72.3 | 1,899 / 2,048 |
| 9B | HellaSwag | 86.4 | 86.4 | 86.4 | 2,048 / 2,048 |
| 9B | ARC-Challenge | 94.4 | 94.4 | 94.4 | 1,170 / 1,172 |
| 9B | WinoGrande | 72.1 | 67.9 | 67.9 | 1,267 / 1,267 |
| 4B | MMLU | 69.5 | 69.5 | 69.5 | 199 / 200 |
| 4B | HellaSwag | 74.5 | 74.5 | 74.5 | 200 / 200 |
| 4B | ARC-Challenge | 90.5 | 90.5 | 90.5 | 200 / 200 |
| 4B | WinoGrande | 67.5 | 65.0 | 65.0 | 200 / 200 |

The first free token is a diagnostic. It counts only a single emitted option letter, so a response starting with a word or whitespace can fail even if a longer generated answer would eventually be correct. The primary method ranks all available letters without reading the correct label. The external evaluation harness applies the answer constraints and alternative order. Ordinary chat does neither.

GSM8K used five worked examples and the [OpenAI marked-number rule](https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py). HumanEval used one greedy completion per problem with no repairs, run in a fresh resource-limited Python WASI guest against the [original tests](https://github.com/openai/human-eval). All 164 canonical solutions passed and the negative control failed. DROP uses [the original archive](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip) and [number-aware span F1](https://github.com/allenai/allennlp-models/blob/main/allennlp_models/rc/tools/drop.py). It scores the entire short response.

The shot counts match Table 2. OpenAI’s exact prompt text and execution settings are unavailable. We chose the WinoGrande and HellaSwag settings on disjoint training examples. Before scoring, we replaced five MMLU demonstration questions that occurred in another subject’s test split and excluded 12 shared DROP passages from the training pool. Every evaluation question remained eligible. The compression calibration used WikiText-2 training prose and synthetic conversations. No matching 13-word fragments were found in the eligible public evaluation fields. Shorter matches and original pretraining overlap remain possible.

| Edition | HumanEval passed | Code outputs at 768 tokens | GSM8K correct | Valid GSM8K markers | DROP exact matches |
|---|---:|---:|---:|---:|---:|
| 9B | 138 / 164 | 6 | 1,219 / 1,319 | 1,307 / 1,319 | 5,008 / 8,192 |
| 4B | 128 / 164 | 2 | 173 / 200 | 198 / 200 | 122 / 200 |

GSM8K had a 512-token answer limit and DROP had 96. DROP exact matches are a diagnostic alongside the primary span F1. Outputs at the length limit were graded as produced. Every answer in a completed sample counted.

## Development checks

These experiments used training or validation data reserved for development. They do not contribute to any of the seven scores. The file names identify their source checkpoints. Both omit the vision and auxiliary prediction components, keep all 32 text layers and use a smaller English-oriented vocabulary with byte fallback.

| Edition | Vocabulary | Bits per retained parameter, entire file | Source precision | Nearest 4-bit | Calibrated 4-bit |
|---|---:|---:|---:|---:|---:|
| 9B | 81,920 | 3.949 | 9.929 | 10.513 | 10.094 |
| 4B | 98,304 | 3.962 | 10.758 | 11.415 | 11.217 |

The last three columns are perplexity on 3,072 [WikiText-2 validation](https://huggingface.co/datasets/Salesforce/wikitext) predictions per edition. Lower is better. Compare within a row only. Each source reference uses the same reduced vocabulary and token sequence as its two quantized variants. The calibrated build used activation statistics and rounding-error feedback. All HTML overhead, including scales, the app and tokenizer, counts toward the bits-per-parameter figure.

On 128 disjoint WinoGrande training questions, the larger file answered 98 correctly in source order, 98 with two completed sentences, and 107 with both option orders. On the same training check the smaller file went from 97 to 106 with the second order. On 128 HellaSwag training questions, the larger file answered 110 correctly with the initial demonstrations and 111 with examples from both genres. The extra correct answer in that comparison is weak evidence on its own. Both files used the same settings selected on the larger file.

## Audit trail

The [evidence bundle](Evidence.zip) contains the model and protocol hashes, locked data revisions, run receipts, exact numerators, per-item credits and answer digests, timing receipts, licensing and source code. It includes the output token IDs and offered-letter logits for independent regrading. Generated Python is stored only as token numbers. It omits benchmark prompts, upstream weights and browser profiles. The two HTML files work on their own.

After extracting the ZIP, run `python3 scripts/verify_release.py` from its root using Python 3.11 or newer. This independently recomputes all fourteen scores and the timing medians from the receipts. Give it the folder containing the two HTML files as an optional argument to verify their hashes. Repeating inference requires the steps in `docs/reproduce.md`.
