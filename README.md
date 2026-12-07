# Fact or Fiction? Classifying news articles with machine learning

Can a model recognise a misleading article from the way it is written? For my MSc in Artificial Intelligence at King’s College London, I built three Python models to explore that question. I trained them on English-language news articles labelled *fake* or *original* and compared where their predictions went wrong.

**Ibrahim Alhas** · September 2020 · [Browse the Python code](models/) · [Read the dissertation (PDF)](docs/dissertation.pdf)

## What I built

I tried two ways of reading an article. The first follows the words in sequence, keeping track of what came before. The second scans for short groups of words that might give away the label, wherever they appear in the article.

| Model | How it reads the news |
| --- | --- |
| [Word2Vec + LSTM](models/lstm_word2vec.py) | The model learned which words appeared in similar contexts in the news collection. It used those relationships to read each headline and article in sequence. |
| [GloVe + stacked LSTM](models/lstm_glove.py) | I started with word relationships learned from tweets. Two layers read the headline and article in sequence, with the second building on patterns found by the first. |
| [Convolutional neural network (CNN)](models/cnn.py) | I trained filters to look at five words at a time in the article body. Each filter kept its strongest match anywhere in the text. |

## What I found

**The CNN matched the dataset label for 8,978 of 8,980 articles in its evaluation.** Its two mistakes went in opposite directions. It classified one *fake* article as *original* and one *original* article as *fake*. The other two models made 214 and 35 mistakes respectively, each on its own set of 11,225 articles.

![Article classification errors for each model. Word2Vec made 214 errors out of 11,225, GloVe made 35 out of 11,225, and the CNN made 2 out of 8,980.](docs/figures/confusion-matrices.png)

One detail in the data matters here. Some articles open with a dateline such as “Washington (Reuters)”. A model could learn to recognise a publisher’s style and use it as a clue. The scores measure agreement with the labels in this collection. A stronger test would be to see how well the models handle publishers they have never seen. [How the models were evaluated](docs/experiment-notes.md#evaluation)

## Explore the project

- **Run an experiment.** The [experiment notes](docs/experiment-notes.md) cover the data files, Python libraries and command for each model.
- **Read the research.** Chapter 4 of the [dissertation](docs/dissertation.pdf) explains the design decisions. Chapter 5 shows the original results and the kinds of mistakes each model made.

This MSc project was supervised by Josh Murphy and awarded Distinction (top 10% of cohort). The Python code is available under the [MIT licence](LICENSE).
