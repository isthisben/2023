# licenses and credits

| download | original file in the evidence | source checkpoint |
|---|---|---|
| chatgpt-2023.html | Pico-Pro-9B.html | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| chatgpt-2023-mini.html | Pico-Pro-4B.html | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) |

The Qwen Team’s models and tokenizers are copyright 2026 Alibaba Cloud and distributed under [Apache 2.0](docs/Apache-2.0.txt). In December 2026, Pico Pro retained all 32 text decoder layers, removed vision and auxiliary prediction components, reduced the vocabulary to 81,920 entries for 9B and 98,304 for 4B, and quantized the main projections to four bits. The labels refer to the source models.

The WebGPU and WebAssembly engines derive from Pico CD and Chonk under the [MIT license](LICENSE). The fallback digest implementation includes [hash-wasm 4.12.0](docs/hash-wasm-LICENSE.txt) and its [SHA-256 notice](docs/sha256-NOTICE.txt). Each file includes the notices in its information panel.

Only the filenames changed. The app still says Pico Pro. For the evidence verifier, use copies with the original names in the table. The [build scripts](scripts/) use those names too.
