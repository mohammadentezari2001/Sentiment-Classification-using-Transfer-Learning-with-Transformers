## Sentiment Classification using Transfer Learning with Transformers (BERT & RoBERTa)
### Setup and Installation

This project was implemented in Python using Hugging Face's `transformers` and `datasets` libraries, along with `scikit-learn` for evaluation metrics.

To set up the environment, run the following commands:

```bash
pip install datasets transformers scikit-learn torch
```
### Dataset

The project utilizes the **IMDb dataset** for movie review sentiment classification (Positive/Negative).

To expedite the experimentation process, a small, balanced subset of **1,000 samples for training** and **1,000 samples for testing** was randomly selected from the original dataset.

### Experiments and Results

We compared the performance of `bert-base-uncased` and `roberta-base` under various training configurations. All fine-tuning runs used a learning rate of `2e-5`, a batch size of 16, 3 epochs, and a weight decay of 0.01.

The models were evaluated using **Accuracy**, **Precision**, **Recall**, and **F1 Score**.

#### Metrics Comparison Table

| Model | Fine-Tuning Status | Warmup Steps | Eval Loss | Accuracy | F1 Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **BERT** | No Fine-Tuning | N/A | 0.776 | 0.513 | 0.004 |
| **BERT** | Fine-Tuning | 500 (Baseline) | 0.403 | 0.819 | 0.781 |
| **BERT** | Fine-Tuning | **100** | 0.311 | **0.880** | **0.883** |
| **BERT** | Fine-Tuning | 1000 | 0.586 | 0.728 | 0.694 |
| **RoBERTa** | No Fine-Tuning | N/A | 0.693 | 0.496 | 0.606 |
| **RoBERTa** | Fine-Tuning | 500 (Baseline) | 0.357 | 0.876 | 0.859 |
| **RoBERTa** | Fine-Tuning | **100** | 0.329 | **0.909** | **0.910** |
| **RoBERTa** | Fine-Tuning | 1000 | 0.460 | 0.846 | 0.817 |

***

### Key Findings and Conclusion

#### 1. Impact of Fine-Tuning
As expected, fine-tuning the pre-trained models yielded a massive performance boost. For example, BERT's accuracy jumped from **51.3% (No Fine-Tuning)** to **88.0% (Warmup 100)**, demonstrating the effectiveness of Transfer Learning for NLP tasks.

#### 2. BERT vs. RoBERTa
The **RoBERTa** model consistently outperformed BERT across all tested `warmup_steps` configurations, achieving the highest overall performance with an **Accuracy of 90.9%** and an **F1 Score of 0.910**. This confirms RoBERTa's typical advantage, often attributed to its improved pre-training methodology (e.g., using larger datasets, different masking strategies, and training without the next-sentence prediction objective).

#### 3. Effect of `warmup_steps`
The number of warm-up steps played a crucial role:

*   **Low Warmup (100 Steps):** This setting resulted in the **best performance** for both BERT (88.0% Acc) and RoBERTa (90.9% Acc). A shorter warmup phase allowed the learning rate to increase rapidly, which was beneficial for optimizing the model on this specific task subset.
*   **High Warmup (1000 Steps):** This setting resulted in the **worst fine-tuning performance** for both models. For a small dataset of only 1,000 samples, 1000 warmup steps represent a large portion of the total training (3 epochs * 1000 samples / 16 batch size ≈ 189 total steps/batch updates). This overly long warmup likely kept the learning rate too low for most of the training process, leading to underfitting.

In conclusion, for this specific sentiment classification task and small dataset, **fine-tuning RoBERTa with a relatively low `warmup_steps` value (100)** delivered the optimal result.
