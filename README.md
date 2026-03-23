# Language Modeling using RNN with Stacking Layers in Bidirectional RNN

This is a beginner-friendly mini-project for college students to understand Language Modeling (specifically Next Word Prediction) using Stacked Bidirectional LSTMs.

## Project Structure
The code is written cleanly in a single script containing all the fundamental steps:
1. Data Preprocessing (Tokenization and Sequence Padding)
2. Model Building (Embedding -> Bidirectional LSTM -> Bidirectional LSTM -> Dense)
3. Training Process (Fitting the model on the small dataset)
4. Prediction Function (Taking an input trigger and completing the next word)

## Requirements
To run this project, make sure you have Python installed, along with TensorFlow and NumPy. 

You can install the dependencies via terminal/command prompt:
```bash
pip install tensorflow numpy
```

## How to Run the Project
1. Open your terminal or powershell.
2. Navigate to this directory (`c:/dl-lab/rnn_project/`).
3. Run the python script:
```bash
python next_word_prediction.py
```

## Expected Output
When you run the script, standard output will show:
1. Tokenization steps (Step 1)
2. The model architecture summary showing the Stacked Bidirectional Layers (Step 2)
3. Epochs training logging the loss and accuracy (Step 3) 
4. At the end, it will run example inputs through the trained model and output the predicted next word! 

Enjoy exploring Recurrent Neural Networks!
