# Beyond Magic Words: Sharpness-Aware Prompt Evolving for Robust Large Language Models with TARE
*Guancheng Wan, Lucheng Fu, Haoxin Liu, Yiqiao Jin, Hui Yi Leong, Eric Hanchen Jiang, Hejia Geng, Jinhe Bi, Yunpu Ma, Xiangru Tang, B. Aditya Prakash, Yizhou Sun, Wei Wang*

[![arXiv](https://img.shields.io/badge/arXiv-2509.24130-B31B1B.svg)](https://arxiv.org/abs/2509.24130)
[![Paper](https://img.shields.io/badge/PDF-TARE-blue.svg)](TARE.pdf)
[![Project](https://img.shields.io/badge/Project-Repository-0a65c7.svg)](https://github.com/GuanchengWan/TARE)
[![Framework](https://img.shields.io/badge/Framework-Overview-ff9f1c.svg)](#framework-overview)

## Framework Overview
![TARE framework diagram](image.png)

## Abstract
The performance of Large Language Models (LLMs) hinges on carefully engineered prompts. However, prevailing prompt optimization methods, ranging from heuristic edits and reinforcement learning to evolutionary search, primarily target point-wise accuracy. They seldom enforce paraphrase invariance or neighborhood stability, and therefore cannot remedy this brittleness in practice. Automated prompt search remains brittle: small, semantically preserving paraphrases often cause large performance swings. We identify this brittleness as the textual sharpness of the prompt landscape. In this work, we provide the first formal treatment of textual sharpness in the discrete, semantic space of prompts, together with an operational robustness criterion over a semantic neighborhood; the design is black-box or API-only, requiring no gradients to update the model's parameters. Then we introduce TARE (Textual Sharpness-Aware Evolving), a derivative-free framework that alternates between an inner, sampling-based adversarial search that stresses a prompt with hard paraphrases and an outer, robust selection that prefers candidates whose neighborhoods remain strong. We further propose ATARE, which learns anisotropic weights to shape the semantic neighborhood and adapts its radius over time to balance exploration and fidelity. Diverse tasks evaluate our methods, whose design for minimizing textual sharpness gap leads to prompts that preserve accuracy under paraphrasing, outperforming accuracy-only prompt search while remaining computationally practical.


## 🚀 Quick Start
1. Clone the repository and create a fresh Python ≥3.10 environment.
2. Install base dependencies:
   ```bash
   pip install -U "textgrad[openai,anthropic,azure]" numpy tqdm
   ```
   Add extras such as `textgrad[vllm]` or provider-specific SDKs as needed.
3. Point your API keys to the environment (export what you need, e.g. `OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `GOOGLE_API_KEY`).
4. (Optional) Add the project root to `PYTHONPATH` or run modules with `python -m ...`.

## 🧪 Prompt Optimization
Run TARE against a selected task and backbone using the evaluation script:
```bash
python -m evaluation.prompt_optimization \
  --task BBH_object_counting \
  --backbone_engine azure-gpt4o \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --batch_size 3 \
  --max_epochs 3 \
  --k_perturbations 3 \
  --k_update_perturbations 3 \
  --method tare \
  --run_robust_validation
```
- Switch to ATARE with `--method atare` to enable anisotropic neighborhood shaping.
- Increase `--num_threads` when your provider backend supports parallel requests.
- Check `./results/` for JSON logs keyed by task, engine, model, and timestamp.

## 🧠 Test-Time Solution Adaptation
The script `evaluation/solution_optimization.py` adapts an individual solution at inference time:
```bash
python -m evaluation.solution_optimization \
  --task GPQA_diamond \
  --engine gpt-4o \
  --max_iterations 3 \
  --k_perturbations 3
```
This routine bootstraps a zero-shot answer, performs SAM-style textual gradient descent updates, and ensembles predictions with majority voting for stability.

## 📚 Citation
```
@article{wan2025beyond,
  title={Beyond Magic Words: Sharpness-Aware Prompt Evolving for Robust Large Language Models with TARE},
  author={Wan, Guancheng and Fu, Lucheng and Liu, Haoxin and Jin, Yiqiao and Leong, Hui Yi and Jiang, Eric Hanchen and Geng, Hejia and Bi, Jinhe and Ma, Yunpu and Tang, Xiangru and Prakash, B. Aditya and Sun, Yizhou and Wang, Wei},
  journal={arXiv preprint arXiv:2509.24130},
  year={2025},
  url={https://arxiv.org/abs/2509.24130}
}
```
