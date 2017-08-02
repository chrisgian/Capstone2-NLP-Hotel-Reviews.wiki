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
**ndex**|**freq**
:-----:|:-----:
85|hotel
22|room
3|chicago
92|stay
54|would
8|service
108|staff
98|one
156|rooms
43|like
47|stayed
240|great
10|time
263|get
548|desk
60|even
120|us
99|could
75|experience
389|night
284|back
231|place
297|nice
35|also
94|clean

101	hotel	1477
13	room	1377
69		622
241	stay	597
64	great	541
56	chicago	483
52	would	443
174	staff	437
36	service	377
1	one	353
0	stayed	347
32	location	346
27	us	338
109	rooms	338
2	night	307
434	nice	284
145	get	281
81	bed	269
199	desk	257
49	good	254
43	even	227
497	like	224
61	also	222
292	bathroom	221
394	could	215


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
During this phase, I utilize LSI to to detect the relationships within documents and words. I then use LDA to do prediction and fit my model. 
* Perform latent semantic indexing using gensim
* Create a dependent and independent variable objets
    * create a "mask" which is an array of non-missing observations
    * apply "mask" to dependent and indepdent arrays
* use scikit-learn's Latent Dirichlet Allocation

## Benchmark Model
![](https://github.com/chrisgian/Capstone2-NLP-Hotel-Reviews/blob/master/Images/initial_benchmark.PNG?raw=true)
