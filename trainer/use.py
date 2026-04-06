'''
Created : 2018.09.28
Modified: 2026.03.25 - output more human readable


To enable runing under venv (enabling 'activate' script) in windows OS, for nonpermament solution (this session)  run in Powershel as admin:
>Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

or more permanently:
>Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

'''
import load_data as ld  # Import the custom data loading module
import numpy as np      # Import numpy for numerical and array operations
import keras           # Import Keras for loading and using the model

def use (): # Define function to load data and use the model for prediction
    # Load the profession names (classes) from the saved numpy file
    y_labels = np.load('models/profession_labels.npy', allow_pickle=True) 

    fajl = 'data/TEST_DATA.HOR' # Define the path to the test data file

    keras.config.enable_unsafe_deserialization()
    
    x, y = ld.loadData(False, fajl) # Load and preprocess the test data (x=features, y=names/identifiers)

    # Load the trained model from the specified file path
    classifier = keras.models.load_model("models/Astrolog1_best_zodiac_v1.keras", compile = True)

    # Set NumPy print options to suppress scientific notation and show full precision
    np.set_printoptions(suppress=True, precision=10)

    rezultat = classifier.predict(x) # Use the model to predict profession probabilities for the test data
    print("\nPredicted rezults, probabilities=", rezultat) # Print the raw probability distributions

    # Find the index of the highest probability for each prediction
    print("\nPredicted rezults, best fit position=", np.argmax(rezultat, axis=1))  # axis-0=y, axis-1=x

    print("\nPredicted rezults for:") # Print a header for the detailed prediction list
    # Iterate through each sample, its actual label (e.g., name), and the predicted class index
    for i, (actual_y, predicted_label_index) in enumerate(zip(y, np.argmax(rezultat, axis=1))):
        predicted_probability = rezultat[i, predicted_label_index] # Extract the probability of the predicted class
        # Print the person's name, their predicted profession index, the profession name, and the confidence (probability)
        print(f"Name: {actual_y}, Best fit Index: {predicted_label_index}, Best fit Label: {y_labels[predicted_label_index]}, Probability: {predicted_probability:.10f}")



if __name__ == "__main__": # Execution starts here if the script is run directly
    use() # Call the use function to perform predictions
