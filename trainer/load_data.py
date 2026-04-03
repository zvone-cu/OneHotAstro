'''
Created : 2018.09.28
Modified: 2026.03.26 - code optimization  

@author: zvone
'''

#import pandas as pd
#from numpy.f2py.tests import test_size
#from sklearn.linear_model.tests.test_passive_aggressive import random_state

# List of column names in the astrological data file
names=['zanimanje', 'jednako', 'ime', 'datum', 'vrijeme', 'long', 'lat', 'gmt', 'kuce', 'spol', 'asc', 'sun', 'mje', 'mer', 'ven', 'mar','jup','sat', 'ura', 'nep', 'plu']

import csv, numpy as np         # Import csv for file reading and numpy for array operations
import matplotlib.pyplot as plt # Import matplotlib for data visualization
from sklearn import preprocessing # Import sklearn for data encoding and scaling

def loadData (train: bool, fajl : str )  -> object: # Function to load and preprocess data from a file

    datasetFajl=[] # List to store raw data rows from the file

    with open(fajl, newline='') as csvfile: # Open the data file
        spamreader = csv.reader(csvfile, delimiter=' ', quotechar='|') # Create a CSV reader with space delimiter
        for data in spamreader: # Iterate through each row in the CSV
            datasetFajl.append(data) # Add each row to the dataset list

    x,y =[],[] # Initialize lists for input features (x) and target labels (y)

    # Initialize One-Hot Encoder for 10 planets, each having 12 possible zodiac sign categories (0-11)
    #ohe_zodiac = preprocessing.OneHotEncoder(categories=[range(12)]*10, sparse=False, handle_unknown='ignore') 
    ohe_zodiac = preprocessing.OneHotEncoder(categories=[range(12)]*10, sparse_output=False, handle_unknown='ignore') 

    for data in datasetFajl: # Iterate through the loaded dataset
        subx_degrees = [] # List to temporarily store planet degrees for a single person

        for data2 in data[11:21]: # Extract indices 11 to 20 which correspond to 10 planet positions in degrees
            subx_degrees.append(float(data2)) # Convert the degree string to float
        
        # Transform degrees (0-360) into zodiac sign indices (0-11) by floor dividing by 30
        subx_zodiac = [int(degree // 30) for degree in subx_degrees]

        x.append(subx_zodiac) # Append the zodiac sign indices to the feature list

        if (train): # If in training mode
            y.append(data[0]) # Target label is at index 0 (profession)
        else: # If in prediction/testing mode
            y.append(data[2]) # Label might be at index 2 (e.g., name or different target)


    x = np.array(x) # Convert feature list to a numpy array
    y = np.array(y) # Convert label list to a numpy array


    if ( train): # Print debug information if training
        print ("x.shape",x.shape) # Print dimensions of features
        print ("x.type", x.dtype) # Print data type of features

        print ("y.shape",y.shape) # Print dimensions of labels
        print ("y.type", y.dtype) # Print data type of labels

        print ("x=",x[:5]) # Show first 5 feature rows
        print ("y=",y[:5]) # Show first 5 label rows

    # Fit the One-Hot Encoder on the zodiac indices and transform the features into binary vectors
    ohe_zodiac.fit(x)
    x = ohe_zodiac.transform(x) # Resulting shape will be (samples, 120)

    print("x preprocessed =", x[:5]) # Show first 5 rows of preprocessed binary features

    if (not train): # If not training, return the features and labels as is
        return (x, y)

    # Label processing for classification:
    le = preprocessing.LabelEncoder() # Initialize label encoder to convert text labels to integers
    #oh = preprocessing.OneHotEncoder(sparse=False) # Initialize one-hot encoder for target classes
    oh = preprocessing.OneHotEncoder(sparse_output=False) # Initialize one-hot encoder for target classes
 
    le.fit(y) # Fit label encoder on unique profession names
    
    ylabels = y # Store original labels for histogram or reference
    
    print ("y classes=", le.classes_) # Print unique profession classes found
    
    y=le.transform(y) # Convert text labels (e.g., 'Engineer') to integers (e.g., 5)
    
    print ("lables transformed y=",y) # Print the integer labels
    print ("lables transformed , size y=",y.shape) # Print shape of integer labels
    
    y = y.reshape(len(y), 1) # Reshape y to (samples, 1) for the One-Hot Encoder
    
    print ("y reshaped =",y[:5,:]) # Show reshaped labels
    print ("y reshaped size =",y.shape)
       
    y= oh.fit_transform(y) # Convert integer labels to one-hot vectors (e.g., 16 binary digits)

    print ("one hot transformed y=",y[:5, :]) # Show one-hot encoded labels
    print ("one hot transformed size y=",y.shape)
        
    return (x,y, ylabels, le, oh) # Return processed features, encoded labels, original labels, and the encoder, and one hot encoder


def histogram (x) : # Function to plot a histogram of label distribution
   
    H = plt.hist(x, histtype ='stepfilled') # Create the histogram
    
    plt.xlabel('x') # Set x-axis label
    plt.ylabel('f(x)') # Set y-axis label
    plt.title('Histogram') # Set plot title
    
    plt.grid(True) # Enable grid lines
    
    plt.xticks(rotation='vertical') # Rotate x-axis labels vertically for better readability
    
    plt.show() # Display the plot
    
    return


#if __name__ == "__main__": # Run loadData if script is executed directly
#    loadData()
