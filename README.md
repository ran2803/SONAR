# SONAR: A Synthetic AI-Audio Detection Framework and Benchmark
An unofficial implementation of "SONAR: A Synthetic AI-Audio Detection Framework and Benchmark"

This adaptation is focused on the effects of varying noise levels on the performance of foundation model synthetic audio detection.

## Enviroment

- ``conda env export > environment.yml``
- ``conda activate sonar``

## Datasets

Please download the following datasets and extract them in ``/data/``  or change the database path correspondingly in the code.

- [Wavefake](https://zenodo.org/records/5642694) 
- [LibriSeVoc](https://github.com/csun22/Synthetic-Voice-Detection-Vocoder-Artifacts)
- [In-the-wild](https://deepfake-total.com/in_the_wild)
- [LJ-Speech](https://keithito.com/LJ-Speech-Dataset/)
- [SONAR](https://drive.google.com/drive/folders/1kSqjuHiElNigCvGxD6sVKiyVaXA3xO5A?usp=sharing)

The structure should look like

```
data
├── LJSpeech-1.1
│ 	├── wavs
│	├── metadata.csv
│ 	└── README
├── wavefake
│ 	├── ljspeech_full_band_melgan
│	├── ljspeech_hifiGAN
│	├── ...
│ 	└── ljspeech_waveglow
├── LibriSeVoc
│ 	├── diffwave
│	├── gt
│	├── ...
│ 	└── wavernn
├── in_the_wild
│ 	├── 0.wav
│	├── ...
│	├── 31778.wav
│ 	└── meta.csv
```



## Usage

For this specific use case we will only utilize the foundational models, therefore we will ignore ``main_tm.py``

To fine-tune and evaluate foundation models, please run ``main_fm.py``. The following are essential arguments necessary to do so (not a comprehensive list):

- ``--eval`` When this flag is given, evaluates given model and exits
- ``--dataset DATASET`` Dataset to use for training and evaluation. Options: Wavefake, LibriSeVoc, In-the-wild, SONAR
- ``--model MODEL`` Model to use for training and evaluation. Options: wave2vec2, wave2vec2bert, hubert, whisper-small, whisper-large
- ``--epochs INT`` Number of epochs for training
- ``--eval_ckpt PATH_TO_CKPT`` When given will reload checkpoint (model and weights - required for evaluation)

Examples:

- Fine-tune Wave2Vec2BERT

  ```
  python main_fm.py --model wave2vec2bert
  ```

- Evaluate whisper-small

  ```
  python main_fm.py --eval --model whisper-small --eval_ckpt path/to/whisper_small_weights.pth
  ```

- Evaluate Hubert on In-the-wild dataset

  ```
  python main_fm.py --eval --dataset In-the-wild --model hubert --eval_ckpt path/to/hubert_weights.pth
  ```  

## Acknowledgements

This repository is built on top of the following open source projects.

- [AASIST](https://github.com/clovaai/aasist)
- [wavefake](https://github.com/RUB-SysSec/WaveFake/tree/main)
- [SONAR](https://github.com/Jessegator/SONAR)
