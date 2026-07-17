import os
import joblib
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from preprocessing import load_data, preprocess_data
from model import build_lstm_model

DATA_FILE = 'household_power_consumption.txt'
MODELS_DIR = 'models'

def main():
    if not os.path.exists(DATA_FILE):
        print(f"CRITICAL: {DATA_FILE} not found!")
        return
        
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        print(f"Created {MODELS_DIR} directory.")

    print("--- 1. Loading and Preprocessing Data ---")
    df = load_data(DATA_FILE)
    X, y, scaler, cols = preprocess_data(df)
    
    # Save the scaler so the web app can use the exact same one
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    # We don't need the entire dataset to train a decent model for the demo,
    # let's use the last 5000 samples for faster training.
    # In a real scenario, you'd use much more data.
    TRAIN_SIZE = 5000
    if len(X) > TRAIN_SIZE:
        X_train = X[-TRAIN_SIZE:]
        y_train = y[-TRAIN_SIZE:]
    else:
        X_train = X
        y_train = y

    print("\n--- 2. Training LSTM Model ---")
    input_shape = (X_train.shape[1], X_train.shape[2])
    lstm_model = build_lstm_model(input_shape)
    
    # Training (more epochs for better accuracy)
    lstm_model.fit(X_train, y_train, epochs=5, batch_size=72, verbose=1)
    
    lstm_path = os.path.join(MODELS_DIR, 'lstm_model.keras')
    lstm_model.save(lstm_path)
    print(f"LSTM model saved to {lstm_path}")
    
    print("\n--- 3. Training Traditional Models ---")
    X_trad_train = X_train.reshape(len(X_train), -1)
    y_trad_train = y_train.flatten()

    print("Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_trad_train, y_trad_train)
    rf_path = os.path.join(MODELS_DIR, 'rf_model.pkl')
    joblib.dump(rf, rf_path)
    print(f"Random Forest model saved to {rf_path}")

    print("Training Decision Tree...")
    dt = DecisionTreeRegressor(random_state=42)
    dt.fit(X_trad_train, y_trad_train)
    dt_path = os.path.join(MODELS_DIR, 'dt_model.pkl')
    joblib.dump(dt, dt_path)
    print(f"Decision Tree model saved to {dt_path}")

    print("\nAll models trained and saved successfully! You can now start app.py")

if __name__ == "__main__":
    main()
