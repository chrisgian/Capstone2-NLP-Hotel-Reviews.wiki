## Problem: 
Many aggregator websites and online marketplaces face the problem of fake reviews. Think Yelp and its attempts to thwart fake reviews by restaurants attempting to increase its popularity among consumers. This capstone project focuses on using natural language algorithms to detect the likelihood of paid versus genuine reviews. 

## Client: 
A hotel booking aggregator is trying to improve the quality and reliability of its hotel booking information for its users. It has noticed complaints after users of the voiced concerns that some reviews may be fake. In an effort to alleviate this, the client seeks to build a predictive model to flag whether reviews are genuine or fake. By the end of this project, the client will be able to use this algorithm as part of their fake review deterrence strategy. 

## Data Set Deep Dive:
#### Fields and Information:
The data set includes six columns:
- deceptive: Either "Deceptive" (indicating that this is fake) or "Truthful" (indicating a genuine review)
- hotel: The name of a hotel the review is associated with.
- polarity: Whether the review is positive or negative
- source: what source the review comes from
- text: the content of the review.

The data for this project comes from a Kaggle Competition ([here](https://www.kaggle.com/rtatman/deceptive-opinion-spam-corpus))

20 reviews for each of the 20 most popular Chicago hotels where:
- 400 Truthful Positive, 400 Truthful Negative
- 400 Deceptive Positive, 400 Deceptive Negative

#### Limitations / Questions
1. Is there a difference in review lengths by polarity, deception, and hotel?
2. Is there a difference in terms of words across hotels?

## Log of data wrangling steps:

* Read Data in using read_table from pandas
* Feature Selection
    * acquire list of stopwords
    * Tokenize using list comprehension, becomes a list of lists
    * remove symbols using regular expression
    * join list of symbols into one string for regular expression use
    * Do frequency counts of words
* Create dictionary using gensim's document to bag of words function
    * test that in the bow that my stop words do not appear
* Create corpus
* Create the term frequency, inverse document frequency object
* Create functions to tidy up each of the above steps.


#### Preliminary Exploration:
Exploring the data, I look at a few differences in word lengths across polarity and deceptiveness:
![](https://github.com/chrisgian/Capstone2-NLP-Hotel-Reviews/blob/master/Images/deceptive%20vs%20truthful%20length.PNG?raw=true)
![](https://github.com/chrisgian/Capstone2-NLP-Hotel-Reviews/blob/master/Images/hotel_polarity_length.PNG?raw=true)

Initial hypothesis tests show the following results:
1. Length does not differ across deceptiveness: 0.211, where our threshold is at the .025 level via two tail. 
2. Length does differ across polarity: 0.00189, where our threshold is at the .025 level via two tail

I also look at the top words in both truthful and genuine reviews

**Deceptive word**|**freq**|**Truthful word**|**freq**
:-----:|:-----:|:-----:|:-----:
hotel|1804|hotel|1477
room|1387|room|1377
chicago|1015| |622
stay|702|stay|597
would|473|great|541
service|428|chicago|483
staff|396|would|443
one|350|staff|437
…|…|…|…
stare|2|suitcases|2
david|2|truely|2
sour|2|advertized|2
virtual|2|celebrated|2
scale|2|recieved|2
milk|2|compare|2
accent|2|rethink|2
lebron|2|scored|2
awaiting|2|cause|2
**los**|**2**|**remain**|**2**


#### Prep
During this stage, I will perform feature selection. This means choosing what type of stop words, and making various business rules as to which symbols are included or excluded. When I head into the model optimization phase, I may come back and include or exclude certain business rules as I benchmark efficiency. 

* Read Data in using read_table from pandas
* Feature Selection
    * acquire list of stopwords
    * Tokenize using list comprehension, becomes a list of lists
    * remove symbols using regular expression
    * join list of symbols into one string for regular expression use
    * Do frequency counts of words
* Create dictionary using gensim's document to bag of words function
    * test that in the bow that my stop words do not appear
* Create corpus
* Create the term frequency, inverse document frequency object
* Create functions to tidy up each of the above steps.


#### Model
During this phase, I utilize LSI to to detect the relationships within documents and words. 

* Perform latent semantic indexing using gensim

Six Models are compared:
1. Logistic Regression
2. Linear Discriminant Analysis
3. K Nearest Neighbor Classification
4. Decision Trees
5. Naive Bayes
6. Support Vector Classifier

10-Folds Cross validation is executed for each model above. Where the idea is that the model is trained 10 different ways, using 10 slices of evenly separated data once each as tests data sets. The results are averaged and scores are output below for each of the following datasets:

X1. Topic Vectors Only (300)

X2. Topic Vectors + Parts of Speech Tagging

X3. Topic Vectors + Parts of Speech Tagging + Dummy variables of hotel and polarity.

## Benchmark Model

![](https://github.com/chrisgian/Capstone2-NLP-Hotel-Reviews/blob/master/Images/set_1_results.PNG?raw=true)
![](https://github.com/chrisgian/Capstone2-NLP-Hotel-Reviews/blob/master/Images/set_2_results.PNG?raw=true)
![](https://github.com/chrisgian/Capstone2-NLP-Hotel-Reviews/blob/master/Images/set_3_results.PNG?raw=true)

# Recommendations for further research
The results above suggest that the model performs fairly well under Latent Discriminant Analysis, yet here are some areas of improvement and/or further areas of research. 

1. Word misspellings in feature engineering. Train the models with a misspelling indicator, as this could be a feature that might be important. 

2. Look at this data across time -- there could be difference in detecting spam based on information around the time period -- for example, will adding month pick up information about holidays and the holiday vacation experience that could help detect fake reviews. 

3. Would having transaction data on each review show interesting results -- for example, the time of each post, and location of the IP address that sent the post. 

## Conclusion
The above work shows that this model is promising, that LSI itself does a lot of work in allowing the model to predict deceptive and genuine reviews. Interestingly, adding additional variables does not do a whole lot in improving the models. This could change as features that are derived from each post (such as IP and time of posting). 

