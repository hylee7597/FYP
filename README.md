# FYP Project Setup

This folder contains notebooks for AI-vs-human text detection experiments, including classical machine learning, deep learning, and transformer-based models.

## Python version

Use Python 3.10.x.

## Recommended environment

The project was tested with the Anaconda environment named `tf` (Python 3.10.19). The key packages and the versions found in that environment are listed below — this list is intentionally aligned with the `requirements.txt` file in this folder.

- numpy==2.2.6
- pandas==2.3.3
- scikit-learn==1.7.2
- tensorflow==2.20.0
- keras==3.12.2
- torch==2.12.0+cu126
- transformers==5.10.2
- spacy==3.8.11
- nltk==3.9.2
- xgboost==3.1.3
- scipy==1.15.3
- seaborn==0.13.2
- matplotlib==3.10.8
- datasets==4.4.2
- torchvision==0.27.0+cu126
- wordcloud==1.9.6
- joblib==1.5.3
- streamlit==1.58.0
- ipykernel==7.1.0
- boruta 
- textblob 

## Install main packages

Preferred (reproducible): install from the pinned `requirements.txt` created from `tf`:

```powershell
conda activate tf
pip install -r requirements.txt
```

Alternative (single-line installer matching verified pins):

```powershell
conda activate tf
pip install -U "numpy==2.2.6" "pandas==2.3.3" "scikit-learn==1.7.2" "tensorflow==2.20.0" "keras==3.12.2" "torch==2.12.0+cu126" "transformers==5.10.2" "spacy==3.8.11" "nltk==3.9.2" "xgboost==3.1.3" "scipy==1.15.3" "seaborn==0.13.2" "matplotlib==3.10.8" "datasets==4.4.2" "torchvision==0.27.0+cu126" "wordcloud==1.9.6" "joblib==1.5.3" "streamlit==1.58.0" "ipykernel==7.1.0" boruta textblob 
```

## Download NLTK and spaCy resources

```powershell
python -m nltk.downloader punkt stopwords wordnet
python -m spacy download en_core_web_sm
```

## Run the notebooks

Open the notebooks in Jupyter Notebook or VS Code and run them from this folder.

## Run the demo app

For the demo, transformer(Bert) text+ selected_features mutual-information.ipynb artifacts is exported.

```powershell
streamlit run web_demo.py
```

## Notes

- Some notebooks may require a GPU-capable PyTorch setup, but CPU mode is usually sufficient for experimentation.
- If you encounter package conflicts, create a fresh conda environment and install the versions above.
