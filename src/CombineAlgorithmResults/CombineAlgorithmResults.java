package CombineAlgorithmResults;

/**
 * Classifies Turkish tweets as positive or negative with several Weka models and combines
 * their predictions with a majority vote.
 *
 * Experiment 1: raw tweets from training/positive.txt and training/negative.txt, classified by
 * FilteredClassifier models (a string-to-word-vector filter in front of each classifier).
 * Experiment 2: the word-vector data set training/data.arff, classified by the unfiltered models.
 * All text files are read in the Windows Turkish encoding (windows-1254).
 */

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.Charset;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.FastVector;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;

public class CombineAlgorithmResults {

	/** The tweet files are in the Windows Turkish encoding. */
	static final Charset TWEET_CHARSET = Charset.forName("windows-1254");
	static final Locale TURKISH = new Locale("tr", "TR");

	/** Class index of a positive prediction; negative is 0. */
	static final double POSITIVE = 1.0;

	static final String[] NAMES = { "Naive Bayes", "Complement Naive Bayes",
			"Multinomial Naive Bayes", "SVM (LibSVM)", "J48" };
	static final String[] FILTERED_MODELS = { "models/filterednaivebayes.model",
			"models/filteredcomplement.model", "models/filteredmultinomial.model",
			"models/filteredlibsvm.model", "models/filteredj48.model" };
	static final String[] PLAIN_MODELS = { "models/naivebayes.model",
			"models/complementnaivebayes.model", "models/naivebayesmultinomial.model",
			"models/libsvm.model", "models/j48.model" };

	/** Confusion counts with "positive" as the positive class. */
	static class Confusion {
		int truePositive, falsePositive, trueNegative, falseNegative;

		void add(boolean actualPositive, boolean predictedPositive) {
			if (actualPositive && predictedPositive) truePositive++;
			else if (actualPositive) falseNegative++;
			else if (predictedPositive) falsePositive++;
			else trueNegative++;
		}

		double accuracy() {
			return ratio(truePositive + trueNegative,
					truePositive + trueNegative + falsePositive + falseNegative);
		}

		void print(String title) {
			double precisionPos = ratio(truePositive, truePositive + falsePositive);
			double recallPos = ratio(truePositive, truePositive + falseNegative);
			double precisionNeg = ratio(trueNegative, trueNegative + falseNegative);
			double recallNeg = ratio(trueNegative, trueNegative + falsePositive);
			System.out.println(title);
			System.out.printf("  TP %d  FP %d  TN %d  FN %d%n", truePositive, falsePositive,
					trueNegative, falseNegative);
			System.out.printf(Locale.ROOT, "  positive: precision %.3f  recall %.3f  F1 %.3f%n",
					precisionPos, recallPos, f1(precisionPos, recallPos));
			System.out.printf(Locale.ROOT, "  negative: precision %.3f  recall %.3f  F1 %.3f%n",
					precisionNeg, recallNeg, f1(precisionNeg, recallNeg));
			System.out.printf(Locale.ROOT, "  accuracy %.3f%n%n", accuracy());
		}

		static double ratio(double a, double b) {
			return b == 0 ? 0 : a / b;
		}

		static double f1(double p, double r) {
			return p + r == 0 ? 0 : 2 * p * r / (p + r);
		}
	}

	static List<String> readLines(String fileName) throws IOException {
		List<String> lines = new ArrayList<String>();
		BufferedReader in = new BufferedReader(
				new InputStreamReader(new FileInputStream(fileName), TWEET_CHARSET));
		try {
			String line;
			while ((line = in.readLine()) != null) {
				if (line.trim().length() > 0) lines.add(line);
			}
		} finally {
			in.close();
		}
		return lines;
	}

	/** A one-instance data set in the layout the filtered models were trained on. */
	static Instance makeInstance(String tweet) {
		String text = tweet.toLowerCase(TURKISH).replaceAll("[^a-zçğıöşü ]", " ");

		FastVector classValues = new FastVector(2);
		classValues.addElement("Negative");
		classValues.addElement("Positive");
		Attribute textAttribute = new Attribute("text", (FastVector) null);
		Attribute classAttribute = new Attribute("class", classValues);
		FastVector attributes = new FastVector(2);
		attributes.addElement(textAttribute);
		attributes.addElement(classAttribute);

		Instances instances = new Instances("Test relation", attributes, 1);
		instances.setClassIndex(1);
		Instance instance = new Instance(2);
		instance.setValue(textAttribute, text);
		instances.add(instance);
		return instances.firstInstance();
	}

	/** Majority vote: positive when more than half of the models say positive. */
	static boolean votePositive(Classifier[] models, Instance instance) throws Exception {
		int positiveVotes = 0;
		for (Classifier model : models) {
			if (model.classifyInstance(instance) == POSITIVE) positiveVotes++;
		}
		return positiveVotes * 2 > models.length;
	}

	static Classifier[] loadModels(String[] fileNames) throws Exception {
		Classifier[] models = new Classifier[fileNames.length];
		for (int i = 0; i < fileNames.length; i++) {
			models[i] = (Classifier) SerializationHelper.read(fileNames[i]);
		}
		return models;
	}

	static void rawTweets() throws Exception {
		List<String> negativeTweets = readLines("training/negative.txt");
		List<String> positiveTweets = readLines("training/positive.txt");
		List<Instance> instances = new ArrayList<Instance>();
		List<Boolean> labels = new ArrayList<Boolean>();
		for (String t : negativeTweets) { instances.add(makeInstance(t)); labels.add(false); }
		for (String t : positiveTweets) { instances.add(makeInstance(t)); labels.add(true); }

		System.out.printf("Experiment 1: %d positive and %d negative tweets%n%n",
				positiveTweets.size(), negativeTweets.size());
		Classifier[] models = loadModels(FILTERED_MODELS);
		for (int m = 0; m < models.length; m++) {
			Confusion c = new Confusion();
			for (int i = 0; i < instances.size(); i++) {
				c.add(labels.get(i), models[m].classifyInstance(instances.get(i)) == POSITIVE);
			}
			c.print(NAMES[m]);
		}
		Confusion vote = new Confusion();
		for (int i = 0; i < instances.size(); i++) {
			vote.add(labels.get(i), votePositive(models, instances.get(i)));
		}
		vote.print("Combined (majority of " + models.length + ")");
	}

	static void wordVectors() throws Exception {
		BufferedReader arff = new BufferedReader(new InputStreamReader(
				new FileInputStream("training/data.arff"), TWEET_CHARSET));
		Instances data;
		try {
			data = new Instances(arff);
		} finally {
			arff.close();
		}
		if (data.classIndex() == -1) data.setClassIndex(0);
		System.out.printf("Experiment 2: %d tweets as word vectors%n%n", data.numInstances());

		Classifier[] models = loadModels(PLAIN_MODELS);
		Confusion[] single = new Confusion[models.length];
		for (int m = 0; m < models.length; m++) single[m] = new Confusion();
		Confusion vote = new Confusion();
		for (int i = 0; i < data.numInstances(); i++) {
			Instance instance = data.instance(i);
			boolean actual = instance.classValue() == POSITIVE;
			for (int m = 0; m < models.length; m++) {
				single[m].add(actual, models[m].classifyInstance(instance) == POSITIVE);
			}
			vote.add(actual, votePositive(models, instance));
		}
		for (int m = 0; m < models.length; m++) single[m].print(NAMES[m]);
		vote.print("Combined (majority of " + models.length + ")");
	}

	public static void main(String[] args) throws Exception {
		rawTweets();
		wordVectors();
	}
}
