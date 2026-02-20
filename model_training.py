import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (LSTM, GRU, Dense, Dropout, Input,
                                    Bidirectional, Conv1D, GlobalAveragePooling1D, MaxPooling1D)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import pickle
import os

class ModelTrainer:
    def __init__(self, sequence_length=12, n_features=40):
        self.sequence_length = sequence_length
        self.n_features = n_features

    def build_lstm_model(self):
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(self.n_features, activation='linear')
        ])

        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='mse',
                     metrics=['mae'])

        return model

    def build_gru_model(self):
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            Bidirectional(GRU(128, return_sequences=True, activation='tanh')),
            Dropout(0.1),
            Bidirectional(GRU(32, return_sequences=True, activation='tanh')),
            Dropout(0.1),
            Bidirectional(GRU(16, return_sequences=True, activation='tanh')),
            Dropout(0.1),
            GRU(8, return_sequences=False, activation='tanh'),
            Dropout(0.1),
            Dense(4, activation='relu'),
            Dense(self.n_features, activation='linear')
        ])

        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='mse',
                     metrics=['mae'])

        return model

    def build_cnn_model(self):
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            Conv1D(64, kernel_size=3, activation='relu', padding='same'),
            MaxPooling1D(pool_size=2),
            Conv1D(64, kernel_size=3, activation='relu', padding='same'),
            GlobalAveragePooling1D(),
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(self.n_features, activation='linear')
        ])

        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='mse',
                     metrics=['mae'])

        return model

    def get_callbacks(self):
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=0.00001,
            verbose=1
        )

        return [early_stopping, reduce_lr]

    def train_lstm(self, X_train, y_train, X_val, y_val, epochs=50):
        model = self.build_lstm_model()

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=self.get_callbacks(),
            verbose=1
        )

        return model, history

    def train_gru(self, X_train, y_train, X_val, y_val, epochs=50):
        model = self.build_gru_model()

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=self.get_callbacks(),
            verbose=1
        )

        return model, history

    def train_cnn(self, X_train, y_train, X_val, y_val, epochs=50):
        model = self.build_cnn_model()

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=self.get_callbacks(),
            verbose=1
        )

        return model, history

    def save_models(self, models_dict, scaler):
        os.makedirs('models', exist_ok=True)

        for model_name, data in models_dict.items():
            model = data['model']
            filename = f"models/{model_name.lower()}_model.h5"
            model.save(filename)

        with open('models/scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
