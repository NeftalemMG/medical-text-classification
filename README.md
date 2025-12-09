# Medical Text Classification - Hyperparameter Analysis

Classification of medical transcriptions into 5 specialties using deep learning.

## What This Does

Takes medical transcription text → Classifies into one of 5 specialties:
- Surgery
- Consult - History and Physical
- Cardiovascular / Pulmonary
- Orthopedic
- Radiology


## Results

- **Best accuracy:** 67.01% (extreme dropout 0.9 or no dropout)
- **Worst accuracy:** 20.00% (learning rate too low)
- **Range:** 47.01%

Learning rate is the most critical hyperparameter. Wrong value = complete failure.

## Models Tested

1. BioBERT-BiLSTM-Attention (complex): 63.90%
2. BioBERT-Simple (simple): 67.01%
3. LSTM baseline: 65.45%
4. Frozen BioBERT: 60.26%
5. Tiny LSTM: 55.58%
6. TF-IDF + Logistic Regression: 63.12%
7. TF-IDF + Random Forest: 52.73%
8. + 3 extreme configs (testing failure modes)

## Key Findings

- Deep learning beats traditional ML by 4-14%
- Extreme dropout (0.9) works surprisingly well on medical text
- Simple architectures beat complex on small datasets (2,562 samples)
- Fine-tuning is essential - frozen BERT fails

## Hardware

**Run on Kaggle with NVIDIA Tesla T4 GPU (16GB)**

Training time: ~1 hour total for all experiments

## Dataset

Medical Transcriptions from Kaggle: 2,562 documents after filtering and preprocessing

Split: 70% train / 15% val / 15% test

Dataset available at: [Medical Transcriptions Dataset](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)


## Requirements
```
torch==2.0.1
transformers==4.36.0
scikit-learn==1.3.2
pandas==2.1.4
numpy==1.26.2
matplotlib==3.8.2
seaborn==0.13.0
```

## Usage

Run on Kaggle:
1. Upload notebook to Kaggle
2. Enable GPU (Settings → Accelerator → GPU T4 x2)
3. Add dataset: Medical Transcriptions
4. Run all cells
