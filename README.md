# Environmental Sound Classification
A comparative study of Simple RNN, LSTM, and GRU architectures for environmental sound classification using MFCC and Log-Mel audio features from the UrbanSound8K dataset.

## Project Overview
Environmental sound classification is the task of identifying sounds from audio recordings and assigning them to predefined categories.

This project explores how different recurrent neural network architectures perform when classifying environmental sounds. It compares three deep learning models — Simple RNN, LSTM, and GRU — using two audio feature representations: MFCC and Log-Mel Spectrograms.

![RNN Architectures](images/architectures.png)

A total of six model configurations are trained and evaluated to compare their classification performance.

## Dataset
This project uses the UrbanSound8K Dataset.

- Total audio recordings: 8,732
- Number of classes: 10
- Number of folds: 10

Sound Classes:
- Air Conditioner
- Car Horn
- Children Playing
- Dog Bark
- Drilling
- Engine Idling
- Gun Shot
- Jackhammer
- Siren
- Street Music

The dataset has an uneven distribution of recordings across classes, making macro-averaged evaluation metrics useful for comparing model performance.

## Technologies and Libraries
- Python
- PyTorch
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- tqdm

## Methodology

1. Audio Processing
Audio recordings are processed using Librosa.
- Convert audio to mono.
- Resample to 22,050 Hz.
- Fix audio duration to 4 seconds by padding or truncating recordings.

2. Feature Extraction
Two feature representations are extracted from each audio recording:
- MFCC - Mel-Frequency Cepstral Coefficients, using 40 coefficients
- Log-Mel Spectrogram - Log-scaled Mel spectrogram, using 64 Mel frequency bins

Both feature representations produce sequences of 173 time frames, which are used as input to the recurrent neural networks.

3. Dataset Splitting
The dataset is divided using the predefined UrbanSound8K folds:
- Training (1-8 folds) - 7,079 samples
- Validation (9 folds) - 816 samples
- Testing (10 folds) - 837 samples

Feature normalization is performed using the training set's mean and standard deviation, which are then applied to the validation and test sets.

4. RNN Models
Three recurrent neural network architectures are implemented using PyTorch.
- Simple RNN - A basic recurrent neural network for sequential audio features
- LSTM - Long Short-Term Memory network designed to learn long-term dependencies
- GRU - Gated Recurrent Unit, which uses gating mechanisms to learn sequential patterns

Each model uses:
- One recurrent layer
- Hidden size of 128
- A fully connected classification layer
- 10 output classes

5. Model Training
The following training configuration is used:
- Optimizer - Adam
- Learning Rate - 0.001
- Loss Function - Cross-Entropy Loss
- Batch Size - 32
- Maximum Epochs - 30
- Early Stopping Patience - 5

Early stopping is based on validation loss, and the best model weights are restored before test evaluation.

## Experiments and Results

Six model configurations are evaluated using the test dataset.
The following metrics are taken from the notebook's final test comparison table.

![Test Performance Comparison](images/results.png)

## Key Findings
- GRU with Log-Mel features achieved the best overall performance, with 63.80% accuracy, 68.47% precision, 65.86% recall, and 66.19% macro F1-score.
- GRU outperformed both Simple RNN and LSTM architectures with both feature extraction techniques.
- Log-Mel features performed better than MFCC features across all three architectures in terms of accuracy and macro F1-score.
- LSTM with Log-Mel features showed a considerable improvement over LSTM with MFCC, increasing accuracy from 45.28% to 55.91%.
- Simple RNN with MFCC recorded the lowest performance, with 34.53% accuracy and 33.76% macro F1-score.
- Overall, the results indicate that GRU combined with Log-Mel features is the most effective configuration among the six models evaluated.

## Conclusion
This project presented a comparative study of three deep learning architectures — Simple RNN, LSTM, and GRU — for environmental sound classification using MFCC and Log-Mel features.

The study highlights the importance of selecting both an appropriate neural network architecture and an effective audio feature representation. Among the evaluated configurations, GRU with Log-Mel features emerged as the best-performing model for classifying the 10 environmental sound categories.
