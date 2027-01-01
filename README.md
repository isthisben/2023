# chatgpt (2023)

remember when you had to wait for a spot on the server? now you just wait for a file to open.

## [download chatgpt (2023)](https://huggingface.co/benbykovski/2023/resolve/main/chatgpt-2023.html?download=true)

**9b · 3.75 gb** · [get mini instead (4b, 1.89 gb)](https://github.com/isthisben/2023/releases/download/v1.0/chatgpt-2023-mini.html)

system requirements: a laptop and some patience. save the html file, open it in chrome and turn off wi-fi. you can type while it loads.

this is the open Qwen3.5 model in a single html file, packaged as pico pro. it’s not affiliated with OpenAI.

![pico pro scores against the march 2023 gpt-3.5 reference](Pico%20Pro%20Scorecard.png)

9b scored above [the published march 2023 gpt-3.5 numbers](https://arxiv.org/pdf/2303.08774v1#page=7) on **6 of 7** benchmarks. it lost winogrande, 72.1% to 81.6%. mini scored higher than the reference on **4 of 7**.

* **9b** · 16,210 questions. all of arc-challenge (1,172), winogrande (1,267), humaneval (164) and gsm8k (1,319), plus 2,048 each from mmlu and hellaswag and 8,192 from drop.
* **4b** · 1,364 questions. all 164 humaneval problems and 200 per other task.

different prompts, ranked answer choices and both answer orders on winogrande. openai used a private hellaswag set. our 0.9 point lead on the public sample is within sampling uncertainty.

[scores and sources](Scores%20and%20sources.md) · [evidence](Evidence.zip) · [checksums](SHA256SUMS.txt) · [build it](docs/reproduce.md#build-from-public-snapshots) · [licenses and credits](NOTICE.md)
