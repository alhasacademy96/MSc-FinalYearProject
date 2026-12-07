# Fact or Fiction Classification

**Ibrahim Alhas** · MSc Artificial Intelligence · King’s College London · September 2020  
Supervised by Josh Murphy · Awarded Distinction (top 10% of cohort)

How well can a neural network distinguish English-language texts labelled *factual* or *fictitious*? For my MSc final-year project, I built three classifiers and compared the mistakes they made on the same news corpus. Two models read words in sequence. The third searched for short patterns of words anywhere in an article.

[Read the dissertation (PDF)](docs/dissertation.pdf) · [Explore the model scripts](models/) · [Set up an experiment](docs/experiment-notes.md)

## The three models

| Implementation | What the model learns |
| --- | --- |
| [1. Word2Vec + LSTM](models/lstm_word2vec.py) | Word2Vec learns 100-dimensional word vectors from the project corpus. A single long short-term memory (LSTM) layer reads the headline and article using those fixed vectors. |
| [2. GloVe + stacked LSTM](models/lstm_glove.py) | Two LSTM layers read the headline and article using fixed, 200-dimensional word vectors pretrained on Twitter. |
| [3. Convolutional neural network](models/cnn.py) | The CNN learns its own word vectors from the article body. Its 128 filters each read five words at a time, and global max pooling keeps the strongest response from each filter. |

## Results

The CNN made two errors among 8,980 examples in its evaluation split. One article labelled *fake* was classified as *original*, and one labelled *original* was classified as *fake*. The two LSTMs made 214 and 35 errors respectively, each on its own split of 11,225 examples.

![Confusion matrices for the three models. Rows are dataset labels and columns are predictions. Word2Vec LSTM accuracy was 98.09%, GloVe LSTM 99.69%, and CNN 99.98%.](docs/figures/confusion-matrices.png)

The counts come from Chapter 5 of the dissertation (Figures 5.3, 5.7 and 5.11). Each model used its own split, and publishers’ names or writing styles could provide clues to the labels. Whether the models perform as well on articles from new publishers remains an open question. [Evaluation details and counts](docs/experiment-notes.md#evaluation)

## A three-minute walkthrough

1. **Start with one article.** Table 4.1 (p. 32) shows the headline, opening words, subject and date of a factual example. Its Washington dateline illustrates how a model might recognise a source’s writing style.
2. **Trace a prediction.** Follow the embedding, convolution and pooling layers in the [CNN script](models/cnn.py), then look at the two off-diagonal cells in Figure 5.11 (p. 48).
3. **Close with the next experiment.** Section 6.3 (p. 50) proposes testing on an unseen dataset. Holding out whole publishers would help test how well the learned patterns transfer.

Page numbers refer to the printed pages in the [dissertation](docs/dissertation.pdf). The Python code is available under the [MIT licence](LICENSE).
