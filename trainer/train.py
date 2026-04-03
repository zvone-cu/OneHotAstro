'''
Created : 2018.09.28
Modified: 2026.03.26 - model optimization with help of Gemini ai

@author: zvone
'''
import load_data as ld  # Import the custom data loading module
import numpy as np      # Import numpy for numerical and array operations


def train (histogram_YES: bool  ,   saveModel : bool, epohe : int)     :  # Define function to train the model with flags and epoch count

    baza = 'data/TRAIN_DATA.HOR'  # Define the path to the training data file

    x,y, ylabels, le, oh  = ld.loadData(True, baza )  # Load data, returning features (x), labels (y), original labels, and the label encoder
    
    if (histogram_YES) :  # Check if the user wants to see a histogram of the data distribution
        ld.histogram(ylabels)  # Call the histogram function from load_data


    print ("x.shape=", x.shape)  # Print the dimensions of the input feature matrix (samples, 120)
    print ("y.shape=", y.shape)  # Print the dimensions of the target output matrix (samples, 15)

    from sklearn.model_selection import  train_test_split  # Import utility to split data into training and testing sets
    xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.1, random_state=10 )  # Split 10% of data for testing/validation

    print ("xTest.shape=", xTest.shape)  # Print the shape of the testing feature set
    print ("yTest.shape=", yTest.shape)  # Print the shape of the testing label set

    import keras  # Import Keras API
    import tensorflow  # Import TensorFlow backend
    from keras.models import Sequential  # Import Sequential model for linear stack of layers
    from keras.layers import Dense, Dropout  # Import Dense (fully connected) and Dropout (regularization) layers
    from tensorflow.keras.optimizers import Adam  # Import Adam optimizer for gradient descent
    from keras.callbacks import EarlyStopping, ModelCheckpoint  # Import callbacks for training control

    classifier = Sequential();   # Initialize the neural network as a sequential model

    # Add the input layer: 256 neurons, normal distribution initialization, ReLU activation, 120 input dimensions (zodiac one-hot)
    classifier.add(Dense(units=256, kernel_initializer='random_normal',  activation='relu',  input_dim=120   )  );
    classifier.add(Dropout(0.3));  # Randomly deactivate 30% of neurons to prevent overfitting
    classifier.add(Dense(units=512, kernel_initializer='random_normal',  activation='relu'    )  );  # Hidden layer with 512 neurons
    classifier.add(Dropout(0.35));  # Randomly deactivate 35% of neurons
    classifier.add(Dense(units=512, kernel_initializer='random_normal',  activation='relu'    )  );  # Another hidden layer with 512 neurons
    classifier.add(Dropout(0.25));  # Randomly deactivate 25% of neurons
    classifier.add(Dense(units=256, kernel_initializer='random_normal',  activation='relu'  )  );  # Hidden layer with 256 neurons
    classifier.add(Dropout(0.2)); # Randomly deactivate 20% of neurons
    classifier.add(Dense(units=128, kernel_initializer='random_normal',  activation='relu'  )  );  # Hidden layer with 128 neurons

    classifier.add(Dense(units=15, kernel_initializer='random_normal',  activation='softmax'   )  );  # Output layer: 15 neurons (professions) with softmax for probability distribution

    # Compile the model specifying the loss function, optimizer, and metrics to track
    classifier.compile(loss=keras.losses.categorical_crossentropy, optimizer=Adam(), metrics=['accuracy'])


    # Define callback to stop training if validation accuracy doesn't improve for 10 epochs
    early_stopping = EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True)
    # Define callback to save the best performing model based on validation accuracy
    model_checkpoint = ModelCheckpoint('models/Astrolog1_best_zodiac_v1.keras', monitor='val_accuracy', save_best_only=True, verbose=1)

    # Execute the training process with specified batch size, epochs, and validation data
    classifier.fit(xTrain, yTrain, batch_size=32, epochs=epohe, verbose=1, validation_data=(xTest, yTest), callbacks=[early_stopping, model_checkpoint])

    # classifier.save('models/Astrolog1.keras')


    # The following block is for evaluation and prediction
    
    scores = classifier.evaluate(xTest, yTest, verbose=1)

    print ("\nEvaluation Scores: Loss, Accuracy =", scores)

    rezultat = classifier.predict(xTest) # Predict probabilities for the test set

    # Get actual and predicted labels for human-readable output
    actual_labels_indices = np.argmax(yTest, axis=1)
    predicted_labels_indices = np.argmax(rezultat, axis=1)

    actual_profession_names = le.inverse_transform(actual_labels_indices)
    predicted_profession_names = le.inverse_transform(predicted_labels_indices)

    print("\nDetailed Prediction Results for Test Set:")
    for i in range(len(xTest)):
        predicted_probability = rezultat[i, predicted_labels_indices[i]]
        print(f"Sample {i+1}: Correct: {actual_profession_names[i]}, Predicted: {predicted_profession_names[i]} (Probability: {predicted_probability:.10f})")

    np.save('models/profession_labels.npy', le.classes_) # Save the class names

    # Calculate overall success and failure percentages
    correct_predictions = np.sum(actual_labels_indices == predicted_labels_indices)
    total_samples = len(xTest)
    success_percentage = (correct_predictions / total_samples) * 100
    failure_percentage = 100 - success_percentage

    print(f"\nOverall Test Sample Prediction Success: {success_percentage:.2f}%")
    print(f"Overall Test Sample Prediction Failure: {failure_percentage:.2f}%")


    return le, ylabels

if __name__ == "__main__":  # Execution starts here if the script is run directly
    train(False, False, 400)     # Call the train function with 400 epochs, no histogram display, and default saving
