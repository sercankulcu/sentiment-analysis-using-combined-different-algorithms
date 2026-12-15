# Sentiment Analysis Using Combined Algorithms

[![build](https://github.com/sercankulcu/sentiment-analysis-using-combined-different-algorithms/actions/workflows/ci.yml/badge.svg)](https://github.com/sercankulcu/sentiment-analysis-using-combined-different-algorithms/actions/workflows/ci.yml)
![Java](https://img.shields.io/badge/Java-7%2B-orange)
![Weka](https://img.shields.io/badge/Weka-3.6-blue)

Positive/negative sentiment classification of **Turkish tweets** with five
[Weka](https://waikato.github.io/weka-wiki/) classifiers (Naive Bayes, Complement and Multinomial
Naive Bayes, SVM, J48) and a **majority vote** that combines them. Everything needed is in the
repository: labelled tweets, a 3,553-tweet word-vector data set, eleven trained models and the
libraries. One command compiles it and one runs it.

What it shows: on separate tweets every model reaches 64–68% accuracy and finds negative tweets far
more reliably than positive ones, and voting does not beat the best single model. On the
word-vector set, Multinomial Naive Bayes is the strongest (89.4%).

## What it does

`src/CombineAlgorithmResults/CombineAlgorithmResults.java` runs two experiments with the same five
classifiers: Naive Bayes, Complement Naive Bayes, Multinomial Naive Bayes, SVM (LibSVM) and the J48
decision tree. A tweet is labelled positive when at least three of the five models say positive.

1. **Raw tweets.** The tweets in `training/positive.txt` (57) and `training/negative.txt` (128) are
   lower-cased with Turkish rules, reduced to letters, and classified by the `filtered*.model`
   files: `FilteredClassifier`s with a string-to-word-vector filter in front of each classifier.
2. **Word-vector data set.** `training/data.arff` holds 3,553 tweets already converted to word-count
   vectors (class `-1` negative, `1` positive). They are classified by the unfiltered models
   (`naivebayes.model`, `complementnaivebayes.model`, `naivebayesmultinomial.model`,
   `libsvm.model`, `j48.model`).

For every model and for the vote, the program prints the confusion counts, precision, recall and
F1 for both classes, and the accuracy.

## Layout

```
src/CombineAlgorithmResults/   the program
models/                        serialized Weka models
training/positive.txt          positive tweets, one per line (windows-1254)
training/negative.txt          negative tweets, one per line (windows-1254)
training/data.arff             word-vector data set (windows-1254)
lib/weka.jar                   Weka 3.6.15
lib/libsvm.jar                 LIBSVM 3.17 (BSD licence, Chang & Lin), needed by the SVM models
```

## Running

Run from the repository root, since the model and data paths are relative:

```
javac -encoding UTF-8 -cp lib/weka.jar:lib/libsvm.jar -d bin src/CombineAlgorithmResults/CombineAlgorithmResults.java
java -cp lib/weka.jar:lib/libsvm.jar:bin CombineAlgorithmResults.CombineAlgorithmResults
```

On Windows use `;` instead of `:` in the class path. The repository is also an Eclipse project
with both jars on the build path. The code uses the Weka 3.6 API (`FastVector`, `new Instance(2)`),
so it needs the bundled jars, not a current Weka release. It compiles for Java 7 and later and was
run with JDK 21. The data files are in the Windows Turkish encoding; the program reads them in that
encoding itself, whatever the platform default is.

## Results

**Experiment 1: raw tweets** (57 positive, 128 negative)

| Model | Positive F1 | Negative F1 | Accuracy |
|---|---|---|---|
| Naive Bayes | 0.407 | 0.756 | 65.4% |
| Complement Naive Bayes | 0.472 | 0.724 | 63.8% |
| Multinomial Naive Bayes | 0.432 | 0.757 | 65.9% |
| SVM (LibSVM) | 0.400 | 0.778 | 67.6% |
| J48 | 0.318 | 0.787 | 67.6% |
| **Majority vote** | 0.436 | 0.762 | **66.5%** |

**Experiment 2: word-vector data set** (3,553 tweets)

| Model | Positive F1 | Negative F1 | Accuracy |
|---|---|---|---|
| Naive Bayes | 0.404 | 0.833 | 73.9% |
| Complement Naive Bayes | 0.811 | 0.916 | 88.4% |
| Multinomial Naive Bayes | 0.807 | 0.927 | 89.4% |
| SVM (LibSVM) | 0.705 | 0.908 | 86.0% |
| J48 | 0.438 | 0.854 | 76.8% |
| **Majority vote** | 0.695 | 0.900 | **84.9%** |

The models appear to have been trained on this word-vector set, so the second table measures how
well they fit their training data rather than how they generalize. The first experiment, on
separate tweets, is the fairer test: there the vote is about as accurate as the best single model,
and all models find negative tweets much more reliably than positive ones.

## History

Written as a course assignment during my Ph.D. studies in Computer Engineering at TOBB ETU
(TOBB University of Economics and Technology, 2014-2017).

## Changes in December 2026

The earlier version of the program had several problems, fixed now:

- The SVM models could not be loaded because the LIBSVM library was missing, so the code loaded the
  J48 model in the SVM's place and J48 voted twice. `lib/libsvm.jar` is added and the real SVM
  models are used.
- The vote in the first experiment used different thresholds for the two classes (a tweet with
  three positive votes still counted as a correct negative), which made the combined accuracy look
  higher (73.0%) than it is. Both classes now use the same majority rule.
- The second experiment swapped false positives and false negatives, so its precision and recall
  were swapped too.
- Values printed as "F-measure" were per-class recall; real precision, recall and F1 are printed now.
- Text files were read in the platform's default encoding, which broke Turkish letters on systems
  that do not use windows-1254. The source file is now UTF-8.

## Related

- [sentiment-analysis-of-tweets-in-Turkish](https://github.com/sercankulcu/sentiment-analysis-of-tweets-in-Turkish):
  a sentiment analysis framework for Turkish tweets built on Weka models, with a web interface.

## License

The program, data and models in this repository are released under the [MIT License](LICENSE).
The bundled libraries keep their own licenses: Weka (`lib/weka.jar`) is GPL, and LIBSVM
(`lib/libsvm.jar`) is under the BSD-style LIBSVM license.
