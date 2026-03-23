import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense
import numpy as np
text_data = [
    "Deep learning is a subset of machine learning",
    "Machine learning is a subset of artificial intelligence",
    "Artificial intelligence is the future of technology",
    "Deep learning models require a lot of data",
    "Recurrent neural networks are good for sequence data",
    "Bidirectional RNNs read data in both directions"
]

print("Step 1: Tokenization and Sequence Creation...")
tokenizer = Tokenizer()
tokenizer.fit_on_texts(text_data)
total_words = len(tokenizer.word_index) + 1 

input_sequences = []
for line in text_data:
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))

X, y = input_sequences[:,:-1], input_sequences[:,-1]

y = tf.keras.utils.to_categorical(y, num_classes=total_words)



print("\nStep 2: Building the Stacked Bidirectional RNN Model...")

model = Sequential()

model.add(Embedding(input_dim=total_words, output_dim=64, input_length=max_sequence_len-1))


model.add(Bidirectional(LSTM(50, return_sequences=True)))


model.add(Bidirectional(LSTM(50)))

model.add(Dense(total_words, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()



print("\nStep 3: Training the Model...")

history = model.fit(X, y, epochs=100, verbose=1)
print("Training completed successfully!")



def predict_next_word(seed_text, model, tokenizer, max_sequence_len):
    """
    Given a starting text, predict the next possible word.
    """
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    
    predicted_probs = model.predict(token_list, verbose=0)
    
    predicted_word_index = np.argmax(predicted_probs, axis=-1)[0]
    
    output_word = ""
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            output_word = word
            break
            
    return output_word



print("\n--- Next Word Prediction Examples ---")

test_seeds = [
    "Deep learning is",
    "Artificial intelligence",
    "Recurrent neural",
    "Deep learning models require a",
]

for seed in test_seeds:
    next_word = predict_next_word(seed, model, tokenizer, max_sequence_len)
    print(f"User Input text:   '{seed}'")
    print(f"Predicted Next:    '{next_word}'")
    print("-" * 40)
