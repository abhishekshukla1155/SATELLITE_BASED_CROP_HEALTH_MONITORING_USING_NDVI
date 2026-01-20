from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Conv1D, Flatten, LSTM, Input, Dropout

# Classical Machine Learning Models
def get_random_forest(n_estimators=100, random_state=42):
    return RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)

def get_xgboost(use_label_encoder=False, eval_metric='mlogloss', random_state=42):
    return XGBClassifier(use_label_encoder=use_label_encoder, eval_metric=eval_metric, random_state=random_state)

# Deep Learning Models
def get_cnn_model(input_shape, num_classes):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Conv1D, Flatten, Input, Dropout
    """
    1D CNN for time-series classification.
    input_shape: (time_steps, features) -> (6, 1) usually if we treat months as steps
    """
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(filters=32, kernel_size=2, activation='relu'),
        Conv1D(filters=64, kernel_size=2, activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def get_lstm_model(input_shape, num_classes):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM, Input, Dropout
    """
    LSTM for time-series classification.
    """
    model = Sequential([
        Input(shape=input_shape),
        LSTM(units=50, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
