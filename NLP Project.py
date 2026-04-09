import pandas as pd

# Load the data
df_fake = pd.read_csv("fake.csv")
df_real = pd.read_csv("true.csv")

# Preview both datasets
print("FAKE NEWS SAMPLE:")
print(df_fake.head())

print("\nREAL NEWS SAMPLE:")
print(df_real.head())

# Step 2: Add label column
df_fake['label'] = 0  # Fake = 0
df_real['label'] = 1  # Real = 1

# Step 3: Combine both datasets
df = pd.concat([df_fake, df_real], ignore_index=True)

# Step 4: Display the first 5 rows
print(df.head())

# Step 5: Check data types
print(df.dtypes)

# Step 6: Display only the important columns
print(df[['title', 'text', 'label']].head())

######################################
#   Task 2: Preprocessing the Text   #
######################################

# Step 1: Drop missing values
df = df.dropna()
print("\nRows after dropping nulls:", df.shape[0])

# Step 2: Merge title + text into one column
df['content'] = df['title'] + " " + df['text']
df = df[['content', 'label']]  # Keep only necessary columns
print(df.head())

###################################################
#   Task 3: Feature Extraction + Data Splitting   #
###################################################

# Step 1: Split into X and y
X = df['content']
y = df['label']

# Step 2: TF-IDF Vectorization
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = vectorizer.fit_transform(X)

# Step 3: Train-test split (80/20)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

####################################################
#   Task 4: Train & Evaluate Logistic Regression   #
####################################################

# Step 1: Train the model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

# Step 2: Predict on test set
y_pred = model.predict(X_test)

# Step 3: Evaluate metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_pred))

print("\n\nOrganized Report:")
print(classification_report(y_test, y_pred))

# Model Saving
import joblib
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")


#############################################
#   Task 5: Advanced Models (LSTM & BERT)   #
#############################################

# Step 1: Prepare for LSTM

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Use 5000 most common words
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(X)

# Convert to sequences
sequences = tokenizer.texts_to_sequences(X)
padded_sequences = pad_sequences(sequences, maxlen=500, truncating='post')

# Train-test split
X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = train_test_split(padded_sequences, y, test_size=0.2, random_state=42)

model_lstm = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=5000, output_dim=64, input_length=500),
    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model_lstm.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train
history = model_lstm.fit(X_train_lstm, y_train_lstm, epochs=3, validation_data=(X_test_lstm, y_test_lstm), batch_size=64)

# Evaluating LSTM Model
loss, accuracy = model_lstm.evaluate(X_test_lstm, y_test_lstm)
print(f"LSTM Accuracy: {accuracy:.4f}")

from sklearn.metrics import classification_report

y_pred_lstm = (model_lstm.predict(X_test_lstm) > 0.5).astype("int32")
print(classification_report(y_test_lstm, y_pred_lstm))

# Step 2: Prepare for BERT

from transformers import BertTokenizer, TFBertForSequenceClassification
from sklearn.model_selection import train_test_split
import tensorflow as tf

# Tokenize inputs
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Optional: small sample to avoid out-of-memory
X_sample = list(X[:3000])  # convert to list
y_sample = y[:3000]

# Tokenize and get input_ids and attention masks
encoded_inputs = tokenizer(
    X_sample,
    truncation=True,
    padding=True,
    return_tensors='np',  # <<<--- convert to numpy for sklearn compatibility
    max_length=512
)

# Split into train/test
X_train_enc, X_test_enc, y_train_enc, y_test_enc = train_test_split(
    encoded_inputs['input_ids'], y_sample, test_size=0.2, random_state=42
)

# You also need attention masks:
X_train_mask, X_test_mask = train_test_split(
    encoded_inputs['attention_mask'], test_size=0.2, random_state=42
)

# Building and Training BERT
model = TFBertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

from transformers import create_optimizer

# Estimate training steps
steps_per_epoch = len(X_train_enc) // 8  # batch_size = 8
num_train_steps = steps_per_epoch * 2   # for 2 epochs

optimizer, _ = create_optimizer(
    init_lr=2e-5,
    num_warmup_steps=0,
    num_train_steps=num_train_steps
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

model.fit(
    [X_train_enc, X_train_mask], y_train_enc,
    validation_data=([X_test_enc, X_test_mask], y_test_enc),
    epochs=2,
    batch_size=8
)

# Evaluating BERT
loss, accuracy = model.evaluate([X_test_enc, X_test_mask], y_test_enc)
print(f"BERT Accuracy: {accuracy:.4f}")