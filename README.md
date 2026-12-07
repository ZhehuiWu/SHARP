# SHARP: A Self-Improving Hyperspectral Agent for Restoration and Planning

Zhehui Wu, [Yong Chen](https://chenyong1993.github.io/yongchen.github.io/), He Huang, Yu Sheng, [Wei He](https://prowdiy.github.io/weihe.github.io/)<sup>†</sup>, [Naoto Yokoya](https://naotoyokoya.com/)<sup>†</sup>

[![arXiv](https://img.shields.io/badge/arXiv-2612.07138-b31b1b.svg)](https://arxiv.org/abs/2612.07138)

## Abstract

Hyperspectral images often contain several degradations at once, challenging restoration methods with fixed capabilities. SHARP measures where its tool pool performs poorly and where its decision model overlooks useful tools. A coding agent addresses coverage gaps by building specialist tools, spatial–spectral coordinators that fuse tool outputs, and adapters that improve tool chaining. New tools enter the pool after staged validation. A shared decision model predicts the effect of candidate tools and assesses their outputs without a clean reference. It is updated when selection regret reveals a decision gap. Experiments on natural-scene and remote-sensing images evaluate restoration quality, generalization to new sensors and degradations, and real-world applicability.

## Method

[![SHARP method overview](results/figure_2_sharp_overview.png)](results/figure_2_sharp_overview.pdf)

## Installation

Use Linux with Bubblewrap and a CUDA-enabled NVIDIA GPU. Use Python 3.8 and PyTorch 2.0.1 with CUDA 11.7. Install the Codex CLI on the training machine. [Codex CLI](https://learn.chatgpt.com/docs/cli)

```sh
python -m pip install -e .
```

## Training

Place the prepared S1/S2 training data next to `SHARP/` as `training_data/`, with `protocol/` and `scenes/` directly inside it. Place the design-prior source and weights under `priors/code/` and `priors/weights/`. The training data must be obtained separately. [Design priors](priors/README.md)

Create an API key. Set `cli_auth_credentials_store = "file"` in `~/.codex/config.toml` and enter the key at the Bash prompt below. [API keys](https://platform.openai.com/api-keys) · [Authentication guide](https://learn.chatgpt.com/docs/auth?surface=cli)

```bash
read -rs -p 'OpenAI API key: ' sharp_api_key
printf '\n'
printf '%s\n' "$sharp_api_key" | codex login --with-api-key
unset sharp_api_key
```

Start training from `SHARP/` and choose a new output directory for each run.

```sh
python train.py \
  --training-data ../training_data \
  --output training_runs/construction
```

The default budget is 72 hours on GPUs 0–7. Use `--gpus` to select devices or `--model` to select a Codex model. Admitted tools and decision checkpoints are saved under the output directory.

## Testing

### 1. Download and extract

[Download checkpoints](https://drive.google.com/drive/folders/1nI4HpLG6qO8bAuQh9WybVzSJ4ch2akvv) · [Download test data](https://drive.google.com/drive/folders/1CoOPXQdi-9PLh2pstAWY2qlD7udQQhSh)

Unpack the downloads if needed and place `checkpoints/` and `test_data/` under `assets/` with this layout:

```text
assets/
├── checkpoints/
│   ├── layout.json
│   └── table1_inference.tar
└── test_data/
    ├── manifest.json
    ├── S1/
    └── S2/
```

From the repository root, extract the inference archive once:

```sh
mkdir -p assets/checkpoints/runtime
tar -xf assets/checkpoints/table1_inference.tar -C assets/checkpoints/runtime
```

When updating an existing download, replace both checkpoint files and extract the archive into an empty `runtime/` directory.

The archive contains `tool_weights/`, `decision_model.pth`, and `support/`. `tool_weights/`
contains the restoration tools and their weights, with shared weights in `tool_weights/shared/`.
`support/` contains model definitions, the tool registry, and the frozen evaluation protocol and records.

### 2. Run the test

From the repository root, run both test sets on GPU 0. The script generates the A/B/C degradations for 210 natural-scene (S1) and 180 remote-sensing (S2) cases.

```sh
python test.py final --gpus 0 --max-workers 1 --output results/final
```

Restored images and the comparison with the frozen records (`parity.json`) are saved under `results/final/`.

If you store the downloads elsewhere, pass `--asset-root /path/to/bundle` before `final`. This path points to the parent folder that contains both `checkpoints/` and `test_data/`. Extract `table1_inference.tar` into that folder's `checkpoints/runtime/`.

## Results

<details>
<summary>Figure 3 · Natural-scene and remote-sensing visual comparison (click to expand)</summary>

[![Figure 3 · Natural-scene and remote-sensing visual comparison](results/previews/figure_3_main_test_visual_comparison.png)](results/figure_3_main_test_visual_comparison.pdf)

</details>

<details>
<summary>Figure 4 · Unseen and real-world degradation results (click to expand)</summary>

[![Figure 4 · Unseen and real-world degradation results](results/previews/figure_4_unseen_and_real_degradations.png)](results/figure_4_unseen_and_real_degradations.pdf)

</details>

<details>
<summary>Figure 5 · Self-improvement during tool construction (click to expand)</summary>

[![Figure 5 · Self-improvement during tool construction](results/previews/figure_5_self_improvement.png)](results/figure_5_self_improvement.pdf)

</details>

<details>
<summary>Figure 6 · Samson abundance maps (click to expand)</summary>

[![Figure 6 · Samson abundance maps](results/previews/figure_6_samson_abundance_maps.png)](results/figure_6_samson_abundance_maps.pdf)

</details>

<details>
<summary>Table 1 · Main test results (click to expand)</summary>

[![Table 1 · Main test results](results/previews/table_1_main_test_results.png)](results/table_1_main_test_results.pdf)

</details>

<details>
<summary>Table 2 · Sensor generalization, unseen degradation, and real-world degradation (click to expand)</summary>

[![Table 2 · Sensor generalization, unseen degradation, and real-world degradation](results/previews/table_2_generalization_and_degradations.png)](results/table_2_generalization_and_degradations.pdf)

</details>

<details>
<summary>Table 3 · Ablation study (click to expand)</summary>

[![Table 3 · Ablation study](results/previews/table_3_ablation.png)](results/table_3_ablation.pdf)

</details>

<details>
<summary>Table 4 · Samson restoration and unmixing (click to expand)</summary>

[![Table 4 · Samson restoration and unmixing](results/previews/table_4_samson_restoration_and_unmixing.png)](results/table_4_samson_restoration_and_unmixing.pdf)

</details>

## Citations

If you use SHARP in your research, please cite the following paper.

```bibtex
@misc{wu2026sharpselfimprovinghyperspectralagent,
  title         = {{SHARP}: A Self-Improving Hyperspectral Agent for Restoration and Planning},
  author        = {Zhehui Wu and Yong Chen and He Huang and Yu Sheng and Wei He and Naoto Yokoya},
  year          = {2026},
  eprint        = {2612.07138},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.07138}
}
```
