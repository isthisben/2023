# Selection rules for Pico Pro

## Target

The historical reference is the GPT-3.5 column of OpenAI's March 2023 [GPT-4 Technical Report, Table 2](https://arxiv.org/pdf/2303.08774v1#page=7). Use the same seven tasks, metrics and example counts. OpenAI reports the numbers to one decimal place. Compare at that precision, treating displayed ties as ties. Do not average the seven metrics. Attribute a count of higher scores only to one identified file and evaluation setting. Every extra configuration needs its own table or a separate development label.

## Separation

Use only the official Qwen text stacks in the first two builds. The only post-training calibration inputs are WikiText-2 training prose and generated conversations. No evaluated questions, keys, unit tests or generated benchmark answers go into the files. We cannot audit the original Qwen pretraining corpus for public benchmark overlap.

Develop with WikiText-2 validation, MMLU validation, and disjoint training examples of ARC-Challenge, WinoGrande XL, HellaSwag, DROP and GSM8K. Use unrelated programming probes for development. HumanEval is scored once per frozen primary model. Never run generated Python on the host. Exclude demonstrations and duplicate contexts from prompt pilots. Freeze the model HTML, sampling order, prompts, grading and inference code before generating test results. Any additional experiment after that point must be disclosed separately. Keep every failure.

## Sample order

Use the prior Pico CD ordering. Assign each ID the SHA-256 of the UTF-8 string `Pico CD | March 2023 | sample 1|task|id`, with the short task key and ID substituted. IDs for MMLU, WinoGrande, HellaSwag and GSM8K are decimal zero-based source indices. ARC and HumanEval use their source identifiers. DROP uses the passage key, a dot and the zero-based within-passage index. The official DROP archive includes 9,536 questions. Preserve the two rows with the same query ID. Take the smallest hashes without replacement. Batch by original source order within each stage to reuse demonstration and passage prefixes. Use staged totals of 200, 512, 1,024, 2,048, 4,096, 8,192 and full, capped by each split size. Only a completed stage can supply a score. Expand irrespective of observed accuracy. A complete split always replaces its samples. Record a fixed minimum stage for each model before inference and select further work by remaining time and speed, never by the sign of a score gap.

## Claims

Public HellaSwag validation differs from the private holdout described in [Table 11](https://arxiv.org/pdf/2303.08774v1#page=31). WinoGrande uses public validation, DROP uses original development, MMLU uses the test split and all other tasks use public test. Exact OpenAI prompts, model snapshot and inference details are unavailable. A published threshold is a historical point of reference, not a simultaneous head-to-head experiment. A sampled result must name its denominator. Show uncertainty separately from the point gap. Physical phones must not be inferred from emulator measurements.
