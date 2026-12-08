# Original thesis code (2018)

The scripts written for the thesis, kept as they were for reference. They are not maintained and do not run as is:
they open file dialogs (tkinter), call SentiStrength and Stanford CoreNLP from fixed Windows paths, and look up
source reputation in the Web of Trust API, which has since been shut down.

The reproducible version of the experiment is the `fakenews` package at the root of the repository.

| Path | What it did |
| --- | --- |
| `Normalizer/` | Cleaned the FakeNewsNet articles (stop words, non-alphanumerics) and unified the files |
| `Ranking/` | Word frequency ranking with the Snowball stemmer, keyword counts per article |
| `Sentiment_Analysis/` | Sentiment per paragraph and per sentence with VADER, plus SentiStrength and Stanford CoreNLP |
| `Source_Analyze/` | Source reputation from Web of Trust; `allSources.txt` holds the scores collected at the time |
| `process.py` | Feature vectors and a one-class SVM (RBF kernel, nu = 0.1) with a gamma sweep |
| `Normalizer/FakeNewsNet-master/` | Raw data from the [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) project, under its own license |
| `TCC_Fake_News_Bibliografia/` | Papers used as references |
