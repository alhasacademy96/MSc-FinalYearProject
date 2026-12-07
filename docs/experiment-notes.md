# Experiment notes

The three Python scripts are the original experiments submitted in 2020. Each one loads data, trains a model, and displays plots and evaluation output. To inspect the recorded runs, see Chapter 5 of the [dissertation](dissertation.pdf).

## Inputs

Place the inputs in the repository root. The scripts open filenames relative to the directory from which Python is started.

| File | Used by | Contents |
| --- | --- | --- |
| `True.csv` | All three models | English-language examples assigned label 1 (original). Required columns are `title`, `text`, `subject` and `date`. |
| `Fake.csv` | All three models | Examples assigned label 0 (fake), with the same four columns. |
| `glove.twitter.27B.200d.txt` | GloVe LSTM only | The 200-dimensional vectors from the Twitter 27B archive on the [Stanford GloVe project page](https://nlp.stanford.edu/projects/glove/). |

The dissertation describes a corpus of roughly 40,000 labelled examples (§4.2). The original repository does not specify a dataset revision or include the input files. A public copy with the expected filenames is available on [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset). The scripts drop row index 8970 from the original-news table, so substituting a small sample or reordering the data can change the behaviour.

## Running a model

Use a Python environment compatible with the 2020 scripts. The shared imports include TensorFlow, standalone Keras, NumPy, pandas, scikit-learn, Matplotlib and seaborn. The Word2Vec model also imports Gensim, NLTK and TensorBoard. The GloVe model uses NLTK stopwords and Beautiful Soup (`beautifulsoup4`). Exact dependency versions were not recorded. Calls such as Gensim’s `Word2Vec(size=...)`, Keras’s `predict_classes` and pandas’s `DataFrame.append` require older APIs.

From the repository root, choose the command for the model you want to train.

```bash
# Model 1 downloads its NLTK resources in the script.
python models/lstm_word2vec.py

# Model 2 also needs the GloVe file listed above.
python -m nltk.downloader stopwords
python models/lstm_glove.py

# Model 3 learns its embeddings during training.
python models/cnn.py
```

## Evaluation

These counts reproduce the confusion matrices in the [dissertation](dissertation.pdf), Figures 5.3, 5.7 and 5.11 (printed pp. 42, 45 and 48). Accuracy is the sum of the two correct cells divided by all examples in that row. The abstract gives different summary percentages. The table and README figure both use the Chapter 5 counts.

| Model | Fake → fake | Fake → original | Original → fake | Original → original | Examples | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word2Vec + LSTM | 5,869 | 74 | 140 | 5,142 | 11,225 | 98.09% |
| GloVe + stacked LSTM | 5,849 | 9 | 26 | 5,341 | 11,225 | 99.69% |
| CNN | 4,677 | 1 | 1 | 4,301 | 8,980 | 99.98% |

The arrows read from dataset label to prediction. The scripts encode fake as 0 and original as 1. Their printed classification reports pass the class names in reverse order, so use the numeric encoding and confusion matrices to interpret class-specific counts.

The evaluation procedure differs across the three implementations.

- **Word2Vec + LSTM.** Word2Vec and the tokenizer see the full corpus before the train/test split. The model uses a separate validation fraction of its training data.
- **GloVe + stacked LSTM.** The tokenizer is fitted on the training split. The test split is also used for validation and early stopping.
- **CNN.** The tokenizer sees the full corpus before the 80/20 split. The same 20% is used for validation and evaluation. The checked-in script specifies one epoch, while Figure 5.10 shows a multi-epoch run.

These design choices limit comparisons between architectures. A follow-up experiment could assign every model the same publisher-separated train, validation and test sets, and fit each tokenizer on training data alone.
