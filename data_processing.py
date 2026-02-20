import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self, sequence_length=12, train_split=0.7, val_split=0.15):
        self.sequence_length = sequence_length
        self.train_split = train_split
        self.val_split = val_split
        self.scaler = MinMaxScaler()

    def process_dataframe(self, df):
        try:
            df_pivoted = self.pivot_data(df)

            if df_pivoted is None:
                return None

            df_pivoted = df_pivoted.ffill().bfill()

            scaled_data = self.scaler.fit_transform(df_pivoted.values)

            X, y = self.create_sequences(scaled_data)

            train_size = int(len(X) * self.train_split)
            val_size = int(len(X) * self.val_split)

            X_train = X[:train_size]
            y_train = y[:train_size]

            X_val = X[train_size:train_size + val_size]
            y_val = y[train_size:train_size + val_size]

            X_test = X[train_size + val_size:]
            y_test = y[train_size + val_size:]

            return X_train, X_val, X_test, y_train, y_val, y_test, self.scaler, df_pivoted

        except Exception as e:
            print(f"Error processing dataframe: {e}")
            return None

    def pivot_data(self, df):
        try:
            df['month'] = pd.to_datetime(df['month'])

            provinces = [col for col in df.columns if col not in ['month', 'variable', 'sex']]

            df_melted = df.melt(id_vars=['month', 'variable', 'sex'],
                               value_vars=provinces,
                               var_name='province',
                               value_name='employment')

            df_filtered = df_melted[
                (df_melted['variable'].isin(['Full-time employment', 'Part-time employment', 'Part-time employment '])) &
                (df_melted['sex'].isin(['Females', 'Males']))
            ].copy()

            df_filtered['variable'] = df_filtered['variable'].str.strip()
            df_filtered['variable'] = df_filtered['variable'].map({
                'Full-time employment': 'FT',
                'Part-time employment': 'PT'
            })

            df_filtered['sex'] = df_filtered['sex'].map({'Females': 'F', 'Males': 'M'})

            df_filtered['province'] = df_filtered['province'].str.replace(' ', '_')

            df_filtered['metric'] = (df_filtered['province'] + '_' +
                                    df_filtered['variable'] + '_' +
                                    df_filtered['sex'])

            df_pivoted = df_filtered.pivot(index='month', columns='metric', values='employment')

            df_pivoted = df_pivoted.sort_index()

            return df_pivoted

        except Exception as e:
            print(f"Error pivoting data: {e}")
            return None

    def create_sequences(self, data):
        X, y = [], []

        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length])

        return np.array(X), np.array(y)
