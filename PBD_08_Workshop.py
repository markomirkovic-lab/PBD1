
# coding: utf-8

# In[1]:


#PBD_08_Workshop - start ---------------------------------------------------------
#Association rules (Apriori)


# In[2]:


#Preliminary import of libraries
from apyori import apriori
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# In[3]:


#Import data form Darrins_Baskets1.csv file in to panda dataframe
dataset = pd.read_csv("Darrins_Baskets1.csv", header=None)


# In[4]:


#File dataset check of content and size
dataset
#7501 rows × 20 columns (appears in the end)


# In[5]:


#Checking about the data using function head()
print("* dataset.head()", dataset.head(), sep="\n", end="\n\n")


# In[6]:


#Checking about the data using function tail()
print("* dataset.tail()", dataset.tail(), sep="\n", end="\n\n")


# In[7]:


#Creation of a simple list in preparation to use apriori
baskets = []


# In[8]:


baskets


# In[9]:


#Two loops (one for the rows and one for the columns) creation with for,
#by putting the results in to the file "basket"
# i = basket of rows
# j = columns or items in  baskets
# append = allows appending each rowth into the list
# values = allows us to take the actual values to store in the list
# str = sets the items in the basket as string which allows further creation or listing
for i in range(0,7501):
    baskets.append([str(dataset.values[i,j]) for j in range(0,20)])


# In[10]:


#Checking if the doubble loop has filled in basket file
# review of the basket file before applying apriori
# baskets


# In[11]:


#Checking the file "baskets" lenght
len(baskets)


# In[12]:


#Starting criteria
# min_lift=3
# min_lenght=3
# min_support=0.004
# min_confidence=0.4 (40%)
rules = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=3, min_lenght=3)


# In[13]:


results = list(rules)


# In[14]:


results


# In[15]:


#Summary of items basket - 1st apriori
# 1 RelationRecord(items=frozenset({'spaghetti', 'cooking oil', 'ground beef'})
# 2 RelationRecord(items=frozenset({'olive oil', 'frozen vegetables', 'milk'})
# 3 RelationRecord(items=frozenset({'shrimp', 'spaghetti', 'ground beef'})
# 4 RelationRecord(items=frozenset({'tomatoes', 'spaghetti', 'olive oil'})
# 5 RelationRecord(items=frozenset({'spaghetti', 'nan', 'cooking oil', 'ground beef'})
# 6 RelationRecord(items=frozenset({'olive oil', 'nan', 'frozen vegetables', 'milk'})
# 7 RelationRecord(items=frozenset({'shrimp', 'nan', 'spaghetti', 'ground beef'})
# 8 RelationRecord(items=frozenset({'tomatoes', 'spaghetti', 'nan', 'olive oil'})


# In[16]:


#Exercise 2
# 1. Run apriori changing the value of minlenght to 2 and then 4
#    What changes can be observed?
# 2. What happens if you look for a very high confidence value?
# 3. Are there any lift rules above 6?


# In[17]:


#-----------------------------------------------------------


# In[18]:


#Running apriori changing the value of min_lenght=2


# In[19]:


rules_2 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=3, min_lenght=2)


# In[20]:


results_2 = list(rules_2)


# In[21]:


results_2


# In[22]:


#No changes can be observed as results = results_2


# In[23]:


#---


# In[24]:


#Running apriori changing the value of min_lenght=4


# In[25]:


rules_4 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=3, min_lenght=4)


# In[26]:


results_4 = list(rules_4)


# In[27]:


results_4


# In[28]:


#No changes can be observed as results = results_2 = results_4


# In[29]:


#-----------------------------------------------------------


# In[30]:


# 2. What happens if you look for a very high confidence value?


# In[31]:


rules_mc08_ml3 = apriori(baskets, min_support=0.004, min_confidence=0.8, min_lift=3, min_lenght=3)


# In[32]:


results_mc08_ml3 = list(rules_mc08_ml3)


# In[33]:


results_mc08_ml3


# In[34]:


#---


# In[35]:


#With high confidence level of 0.8 no results are displayed


# In[36]:


#Retrying with confidence level of 0.7


# In[37]:


rules_mc07_ml3 = apriori(baskets, min_support=0.004, min_confidence=0.7, min_lift=3, min_lenght=3)


# In[38]:


results_mc07_ml3 = list(rules_mc07_ml3)


# In[39]:


results_mc07_ml3


# In[40]:


#---


# In[41]:


#Retrying with minimum confidence level of 0.6


# In[42]:


rules_mc06_ml3 = apriori(baskets, min_support=0.004, min_confidence=0.6, min_lift=3, min_lenght=3)


# In[43]:


results_mc06_ml3 = list(rules_mc06_ml3)


# In[44]:


results_mc06_ml3


# In[45]:


#With minimum confidence level of 0.6 two rules outputed and same are different from previous outputs in items and metrics


# In[46]:


#-----------------------------------------------------------


# In[47]:


# 3. Are there any lift rules above 6 while keeping original settings?


# In[48]:


rules_ml_7 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=7, min_lenght=3)


# In[49]:


results_ml_7 = list(rules_ml_7)


# In[50]:


results_ml_7


# In[51]:


# No rules output with min_lift=7


# In[52]:


#---


# In[53]:


rules_ml_6 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=6, min_lenght=3)


# In[54]:


results_ml_6 = list(rules_ml_6)


# In[55]:


results_ml_6


# In[56]:


# No rules output with min_lift=6


# In[57]:


rules_ml_5 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=5, min_lenght=3)
results_ml_5 = list(rules_ml_5)
results_ml_5


# In[58]:


# No rules output with min_lift=5


# In[59]:


rules_ml_4 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=4, min_lenght=3)
results_ml_4 = list(rules_ml_5)
results_ml_4


# In[60]:


# No rules output with min_lift=4


# In[61]:


rules_ml_3 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=3, min_lenght=3)
results_ml_3 = list(rules_ml_3)
results_ml_3


# In[62]:


# Rules output starts when/with min_lift=3


# In[63]:


# In order to complete, redoing with min_lift=2


# In[64]:


rules_ml_2 = apriori(baskets, min_support=0.004, min_confidence=0.4, min_lift=2, min_lenght=3)
results_ml_2 = list(rules_ml_2)
results_ml_2


# In[65]:


# As expected the rules number incrased considerably


# In[66]:


#-----------------------------------------------------------------------------------


# In[67]:


#Excercise 2
# Taking eight the initial dataset or the list created, selet top 3000 baskets
# and perform the same analysis
# compare the outputs
# - Are there more or less rules
# - Are the rules similar, different, the same as before?


# In[68]:


#Creation of a simple list in preparation to use apriori
baskets_3000 = []


# In[69]:


#Two loops (one for the rows and one for the columns) creation with for,
#by putting the results in to the file "basket"
# i = basket of rows
# j = columns or items in  baskets
# append = allows appending each rowth into the list
# values = allows us to take the actual values to store in the list
# str = sets the items in the basket as string which allows further creation or listing
for i in range(0,2999):
    baskets_3000.append([str(dataset.values[i,j]) for j in range(0,20)])


# In[70]:


# baskets_3000


# In[71]:


#Checking the file "baskets" lenght
len(baskets_3000)


# In[72]:


#Running the apriori based on initial settings basis data contained in baskets_3000 file


# In[73]:


rules_bf3000 = apriori(baskets_3000, min_support=0.004, min_confidence=0.4, min_lift=3, min_lenght=3)


# In[74]:


result_bf3000 = list(rules_bf3000)


# In[75]:


result_bf3000


# In[76]:


#By using basket_3000 as data input
# the number of rules has considerably increased and quite different from basket results
# The question is why is so? By having a look at the excel sheet the data appears random i.e. without any pattern,
# thus perhaps some data in the first 3000 rows are more frequent in baskets than the distribution of same in the
# 7000+ rows? Or is it due to some other influential factors?


# In[77]:


#----------------------------------------------------------------------------------------


# In[78]:


#Excercise 3
# Do research and figure out a method to visualise these outputs


# In[79]:


# There are various methods which depend on settings, libraries adopted, code used and input sources.
# The inputs sources may have particular settings as same depend on ERP and linked cash machine and
# its data collection methods
# it is also realted to how the code is build from begging and which type of apriori library is used
# libraries: networkx, mlxtend, etc
# http://intelligentonlinetools.com/blog/2018/02/10/how-to-create-data-visualization-for-association-rules-in-data-mining/
# Language R use as most forum post are showing use of R with apriori for visualization


# In[80]:


#Quick and dirty trial of visualization based on result_bf3000
#Output of the 1st rule:
# RelationRecord(items=frozenset({'pasta', 'shrimp'}), support=0.008002667555851951,
# ordered_statistics=[OrderedStatistic(items_base=frozenset({'pasta'}),
# items_add=frozenset({'shrimp'}), confidence=0.4705882352941177, lift=6.0831643002028395)])


# In[81]:


pd_result_bf3000 = pd.DataFrame(result_bf3000) #, columns="items=frozenset", "support", "confidence", "lift"


# In[82]:


pd_result_bf3000


# In[83]:


#Above visualization is more comprehensive than the list(rules) output that is ranked but not
# satisfactory as min con/lift/lenght aren't clearly visible but important for rules interpreation
# a tuple cascade would be good as output
# applications like rodeo or spyder or other more sophisticated tools are very usefull in making visualization on
# data manipulation


# In[84]:


#2nd trial of visualization
# made many researched but found only complex coding examples and no tool that automatically can use and convert
# the apriori rules output
# consequently there are two options: rewrite the rules by converting data in to a tuple or use code that does that
# in order to have data ready for plotting
# would appreciate suggestion about the best approach and and indication of a source of the solution in order to
# investigate futher to produce an acceptable visualization output


# In[85]:


#PBD_08_Workshop - end ---------------------------------------------------------

