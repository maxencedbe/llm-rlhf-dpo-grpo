# LLM Alignment: DPO & GRPO

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![HuggingFace](https://img.shields.io/badge/🤗-TRL%20%26%20PEFT-yellow)
![Status](https://img.shields.io/badge/Status-Completed-success)

This repository contains implementations of modern **LLM Alignment** techniques, moving beyond traditional Supervised Fine-Tuning (SFT) to align models with human preferences.

Developed as part of the **ALTeGraD (Advanced Learning for Text and Graph Data)** course, part of the **Master MVA (Mathématiques Vision Apprentissage)** at **École Polytechnique** within the *Institut Polytechnique de Paris*.

## 🧠 Project Overview

Standard Language Models are trained to predict the next token, but they often fail to follow instructions safely or helpfully. This lab implements algorithms to align these models using preference data.

The implementation focuses on two cutting-edge methods:
1.  **DPO (Direct Preference Optimization):** A stable alternative to RLHF (PPO) that optimizes the policy directly on preference pairs (chosen vs. rejected) without needing a separate reward model.
2.  **GRPO (Group Relative Policy Optimization):** A method that eliminates the need for a value function critic by normalizing advantages within a group of sampled outputs (a technique notably used in DeepSeek-R1/Math models).

## 📂 Structure

The notebook explores the following steps:

* **Dataset Loading:** Processing preference datasets (e.g., Anthropic/HH-RLHF or custom pairs) containing `(prompt, chosen, rejected)` tuples.
* **SFT (Supervised Fine-Tuning):** Establishing a baseline by fine-tuning the model on high-quality responses.
* **DPO Training:** Using the `DPOTrainer` from Hugging Face's `trl` library to maximize the likelihood margin between preferred and rejected responses.
* **GRPO Implementation:** Exploring group-based optimization to improve reasoning capabilities and stability.
* **Evaluation:** Comparing the win-rate or log-probabilities of the aligned model versus the base model.

## 🛠️ Technologies

* **Library:** [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl)
* **Efficiency:** [PEFT (Parameter-Efficient Fine-Tuning)](https://github.com/huggingface/peft) using LoRA/QLoRA to train on consumer GPUs.
* **Models:** Llama-3, Mistral, or smaller distilled models depending on compute constraints.

## 🚀 Key Concepts

* **Ref model vs. Policy model:** Maintaining a frozen reference model to prevent the policy from drifting too far (KL-Divergence penalty).
* **Bradley-Terry Model:** The mathematical foundation for modeling preference probabilities in DPO.
* **Group Advantage:** How GRPO estimates the quality of a generation relative to other generations for the same prompt.

## 🛠️ Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/llm-alignment-dpo-grpo.git](https://github.com/YOUR_USERNAME/llm-alignment-dpo-grpo.git)
    cd llm-alignment-dpo-grpo
    ```

2.  **Install dependencies:**
    ```bash
    pip install torch transformers trl peft datasets bitsandbytes
    ```

3.  **Run the notebook:**
    Open `notebooks/DPO_GRPO_Alignment.ipynb` to start the alignment process.

---
*This lab was originally designed by Prof. Michalis Vazirgiannis, Dr. Hadi Abdine, and Yang Zhang for the APM 53674 course.*