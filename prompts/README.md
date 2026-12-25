# Inference prompts

The default inference YAML uses Self-Forcing's expanded Movie Gen Video Bench list. Inference downloads the pinned revision on first use and verifies the file before reading it. Later runs use the verified local copy, including on offline machines. For an offline first run, copy the same file to `prompts/MovieGenVideoBench_extended.txt` beforehand. [Pinned prompt list](https://github.com/guandeh17/Self-Forcing/blob/33593df3e81fa3ec10239271dd2c100facac6de1/prompts/MovieGenVideoBench_extended.txt)

| File | Nonempty lines | SHA-256 |
| --- | ---: | --- |
| `MovieGenVideoBench_extended.txt` | 1,003 | `50293c2717c8f2df5773154d4680c74e636ecb08eb4fe13cdce7357d0ab9d121` |

The first 20 entries are the paper's timing prompts. Set `prompt_limit: 0` to use the full list or pass `--prompt-limit N` to read the first N entries. To use your own prompts, point `prompt_file` or `--prompt-file` to a different UTF-8 file with one prompt per line. [Inference configuration](../configs/longlive.yaml)

Meta licenses the original Movie Gen Video Bench under CC BY-NC 4.0. The expanded list is third-party text and remains subject to its upstream terms. [Original benchmark license](https://github.com/facebookresearch/MovieGenBench/blob/bab7753fce1108def167a1efb4c1ae1d69b8f03a/LICENSE) · [Third-party notices](../THIRD_PARTY_NOTICES.md#benchmark-prompts)
