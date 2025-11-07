
# coding: utf-8

# In[1]:


#PBD_06_Workshop


# In[2]:


#Preliminary import of required libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn import datasets


# In[3]:


#Setting up random seed to ensure we can duplicate the work later
np.random.seed(200)


# In[4]:


#Importing our dataset
iris = datasets.load_iris()


# In[5]:


#Wiewing the data in different ways


# In[6]:


iris.data


# In[7]:


iris.feature_names


# In[8]:


iris.target


# In[9]:


iris.target_names


# In[10]:


#Creation of Panda dataframe basesd on iris.data
x = pd.DataFrame(iris.data)

#Setting data column names
x.columns = ["SepalLength","SepalWidth","PetalLength","PetalWdth"]


# In[11]:


#Creation of target dataframe
y = pd.DataFrame(iris.target)

#Setting target column names
y.columns = ["Targets"]


# In[12]:


#Creation of a colormap
colormap = np.array(["red", "blue", "green"])


# In[13]:


#Plotting scatter plot named "Petal" (plt.scatter(x, y, s=area/size, c=colors, alpha=___))
plt.scatter(x.PetalLength, x.PetalWdth, c=colormap[y.Targets], s=40)
plt.title("Petal")
plt.show()


# In[14]:


#Building our K-Means model


# In[15]:


#K-Means number of clusters 3
model = KMeans(n_clusters=3)


# In[16]:


#Fitting the model to our dataframe data (iris)
model.fit(x)


# In[17]:


#Output or the predicted classes on which our iris data belongs to on its petal lenght and petal width
model.labels_


# In[18]:


#Checking how does the predicted match the actual (Petal)
#Using similar plot code and altering the colours based on acteual and model output
plt.subplot(1,2,1) #1,2 is the matrix/size of the plot, last 1 is the first plot
plt.scatter(x.PetalLength, x.PetalWdth, c=colormap[y.Targets], s=40) #colormap based on original targets
plt.title("Actuals")
plt.subplot(1,2,2) #1,2 is the matrix/size of the plot, last 2 is the second plot
plt.scatter(x.PetalLength, x.PetalWdth, c=colormap[model.labels_], s=40) #colormap based on model (predicted) labels
plt.title("Predicted form KMeans")
plt.show()


# In[19]:


#New model


# In[20]:


#K-Means number of clusters 2
model2 = KMeans(n_clusters=2)


# In[21]:


#Fitting the model to our dataframe data (iris)
model2.fit(x)


# In[22]:


#Output or the predicted classes on which our iris data belongs to on its petal lenght and petal width
model2.labels_


# In[23]:


#Checking how does the predicted (model2) match the actual
#Using similar plot code and altering the colours based on acteual and model2 output
plt.subplot(1,2,1) #1,2 is the matrix/size of the plot, last 1 is the first plot
plt.scatter(x.PetalLength, x.PetalWdth, c=colormap[y.Targets], s=40) #colormap based on original targets
plt.title("Actuals")
plt.subplot(1,2,2) #1,2 is the matrix/size of the plot, last 2 is the second plot
plt.scatter(x.PetalLength, x.PetalWdth, c=colormap[model2.labels_], s=40) #colormap based on model (predicted) labels
plt.title("Predicted form KMeans - model2")
plt.show()


# In[24]:


#Q: Is this a better cluster selection? Why?
#A: Yes it is a btter cluster selection as is differentiate better the clusters are better defined except for the model 2,
#   two red points (middle-left area) that had been erroneously associated to the red cluster whith same belong more
#   to the blue cluster


# In[25]:


#------------------------------------------------------------------


# In[26]:


#Performing the same all above process for Sepal instead of Petal


# In[27]:


#Checking how does the predicted match the actual
#Using similar plot code and altering the colours based on actual and model output


# In[28]:


x.columns


# In[29]:


#Plotting scatter plot named "Sepal" (plt.scatter(x, y, s=area/size, c=colors, alpha=___))
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[y.Targets], s=40)
plt.title("Sepal")
plt.show()


# In[30]:


plt.subplot(1,2,1) #1,2 is the matrix/size of the plot, last 1 is the first plot
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[y.Targets], s=40) #colormap based on original targets
plt.title("Actuals")
plt.subplot(1,2,2) #1,2 is the matrix/size of the plot, last 2 is the second plot
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[model.labels_], s=40) #colormap based on model (predicted) labels
plt.title("Predicted form KMeans - model1")
plt.show()


# In[31]:


plt.subplot(1,2,1) #1,2 is the matrix/size of the plot, last 1 is the first plot
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[y.Targets], s=40) #colormap based on original targets
plt.title("Actuals")
plt.subplot(1,2,2) #1,2 is the matrix/size of the plot, last 2 is the second plot
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[model2.labels_], s=40) #colormap based on model (predicted) labels
plt.title("Predicted form KMeans - model2")
plt.show()


# In[32]:


#Q: Is this a better cluster selection? Why?
#A: No, model 1 based on 3 clusters is a btter cluster selection as is differentiate better the clusters as same are better
#   defined except for few red/blue points (mid area) that had been erroneously associated to the
#   red and green cluster (same issue like with Petal)


# In[33]:


# Is there an expalantion for this?


# In[34]:


#Q: Why is the best cluster value different for Petal and for Sepal data?
#A: It is because the data-points of iris.data are having different distribution coordinates
#   in the area between Petal and Seapl data


# In[35]:


#Additional excercises--------------------------------------------


# In[36]:


#Ploting last with a different maker and shape
plt.subplot(1,2,1) #1,2 is the matrix/size of the plot, last 1 is the first plot
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[y.Targets], s=40, marker="+") #colormap based on original targets
plt.title("Actuals")
plt.subplot(1,2,2) #1,2 is the matrix/size of the plot, last 2 is the second plot
plt.scatter(x.SepalLength, x.SepalWidth, c=colormap[model2.labels_], s=40, marker="+")
plt.title("Predicted form KMeans - model2")
plt.show()


# In[37]:


#Plotting 3D plot
# https://matplotlib.org/mpl_toolkits/mplot3d/tutorial.html
# matplotlib mplot3d axes3d


# In[38]:


from mpl_toolkits.mplot3d import Axes3D


# In[39]:


#Ploting last with 3D shape
#plt.subplot(1,2,1) #1,2 is the matrix/size of the plot, last 1 is the first plot
fig = plt.figure()
ax = Axes3D(fig)
ax.scatter(x.SepalLength, x.SepalWidth, x.SepalWidth, c=colormap[y.Targets], s=40) #colormap based on original targets
plt.title("Actuals")
plt.show()

fig2 = plt.figure()
ax2 = Axes3D(fig2)
#plt.subplot(1,2,2) #1,2 is the matrix/size of the plot, last 2 is the second plot
ax2.scatter(x.SepalLength, x.SepalWidth, x.SepalWidth, c=colormap[model2.labels_], s=40)
plt.title("Predicted form KMeans - model2")
plt.show()


# In[40]:


#End PBD_06_Workshop


# In[41]:


#--------------------------------------------------------------

