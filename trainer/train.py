'''
Created : 2018.09.28
Modified: 2026.03.26 - model optimization with help of Gemini ai

To enable runing under venv (enabling 'activate' script) in windows OS, for nonpermament solution (this session)  run in Powershel as admin:
>Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

or more permanently:
>Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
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
    from keras.layers import Dense, Dropout, Lambda, Rescaling  # Import Rescaling for weight application
    from tensorflow.keras.optimizers import Adam  # Import Adam optimizer for gradient descent
    from keras.callbacks import EarlyStopping, ModelCheckpoint  # Import callbacks for training control

    # Calculate planetary weights for the Lambda layer to adjust feature importance
    # 10 planets are used, each represented by 12 one-hot encoded inputs (total 120 features)
    num_planets = 10
    inputs_per_planet = 12
    # Define the range of influence (Sun = 5.0x, Pluto = 1.0x)
    start_weight = 5.0
    end_weight = 1.0
    
    # Calculate the step decrement for linear change across the 10 planets
    if num_planets > 1:
        weight_decrement_per_step = (start_weight - end_weight) / (num_planets - 1)
    else:
        weight_decrement_per_step = 0

    # Build a list of weights where each planet's 12 features get the same calculated weight
    weights_list = []
    for i in range(num_planets):
        current_weight = start_weight - (i * weight_decrement_per_step)
        weights_list.extend([current_weight] * inputs_per_planet)
    
    # Use numpy array for weights. Rescaling layer handles this correctly during serialization.
    weights_np = np.array(weights_list, dtype='float32')

    classifier = Sequential();   # Initialize the neural network as a sequential model

    # Use Rescaling layer as the first layer to apply the weights to the 120 input features.
    # This makes the astrological importance weighting a permanent and serializable part of the model.
    classifier.add(Rescaling(scale=weights_np, input_shape=(120,)))

    # Add the input layer: 256 neurons, normal distribution initialization, ReLU activation
    classifier.add(Dense(units=256, kernel_initializer='random_normal',  activation='relu'    )  );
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


    # The following block is for model evaluation, prediction, and final analysis of results
    
    # Calculate performance metrics on the test set (Loss and Accuracy)
    scores = classifier.evaluate(xTest, yTest, verbose=1)

    print ("\nEvaluation Scores: Loss, Accuracy =", scores)

    # Perform predictions on the test set and get probabilities for each class
    rezultat = classifier.predict(xTest) 

    # Determine the index of the class with the highest probability for actual and predicted labels
    actual_labels_indices = np.argmax(yTest, axis=1)
    predicted_labels_indices = np.argmax(rezultat, axis=1)

    # Use the label encoder to map indices back to the original human-readable profession names
    actual_profession_names = le.inverse_transform(actual_labels_indices)
    predicted_profession_names = le.inverse_transform(predicted_labels_indices)

    # Output detailed per-sample comparison between correct and predicted results
    print("\nDetailed Prediction Results for Test Set:")
    for i in range(len(xTest)):
        predicted_probability = rezultat[i, predicted_labels_indices[i]]
        print(f"Sample {i+1}: Correct: {actual_profession_names[i]}, Predicted: {predicted_profession_names[i]} (Probability: {predicted_probability:.10f})")

    # Save the label classes (profession names) for use by the prediction/inference scripts
    np.save('models/profession_labels.npy', le.classes_)

    # Calculate overall success and failure percentages based on exact label matches
    correct_predictions = np.sum(actual_labels_indices == predicted_labels_indices)
    total_samples = len(xTest)
    success_percentage = (correct_predictions / total_samples) * 100
    failure_percentage = 100 - success_percentage

    # Output the final performance summary
    print(f"\nOverall Test Sample Prediction Success: {success_percentage:.2f}%")
    print(f"Overall Test Sample Prediction Failure: {failure_percentage:.2f}%")


    return le, ylabels

if __name__ == "__main__":  # Execution starts here if the script is run directly
    train(False, False, 400)     # Call the train function with 400 epochs, no histogram display, and default saving
