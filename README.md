# NLP Sentiment Analysis

A progression through NLP techniques for sentiment analysis — from classical bag-of-words to word embeddings to transformer models. Also includes an NLI (Natural Language Inference) project with ensemble-based debiasing.

## Notebooks

| Notebook | Technique | Description |
|---|---|---|
| `product-review-sentiment-bow.ipynb` | Bag-of-Words | TF-IDF + classical ML classifiers on product reviews |
| `product-review-sentiment-embeddings.ipynb` | Word Embeddings | Word2Vec/GloVe representations for sentiment |
| `product-review-sentiment-transformers.ipynb` | Transformers | BERT/DistilBERT fine-tuning for sentiment |
| `nlp-sentiment-capstone.ipynb` | Full Pipeline | End-to-end NLP project combining all approaches |
| `nlp-final-project.ipynb` | NLI + Debiasing | Natural Language Inference with ELECTRA, artifact detection, and ensemble debiasing |

## Key Results

- **Bag-of-Words baseline** establishes benchmark with TF-IDF + logistic regression
- **Word embeddings** improve generalization with dense vector representations
- **Transformers** achieve best performance with fine-tuned pre-trained models
- **NLI debiasing** improves hypothesis-only accuracy by +7.2% through ensemble artifact removal

## Tech Stack

- **NLP:** scikit-learn (TF-IDF), Gensim (Word2Vec), Hugging Face Transformers (BERT, ELECTRA)
- **ML:** Logistic Regression, SVM, Random Forest, Neural Networks
- **Data:** Product review datasets, SNLI/MultiNLI
