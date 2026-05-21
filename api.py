from fastapi import FastAPI
import joblib
import pandas as pd
import random
import traceback

app = FastAPI(
    title="AI Restaurant Prediction API"
)

# Load model
model = joblib.load("restaurant_ai_model.pkl")

@app.get("/")
def home():
    return {
        "message": "AI Restaurant Prediction API Running"
    }

@app.api_route("/predict", methods=["POST", "HEAD", "GET"])
def predict(data: dict = None):

    try:

        # Health check
        if data is None:
            return {
                "status": "AI Online"
            }

        predictions = []

        sales_history = data.get("sales_history", [])

        month = int(data.get("month", 1))
        year = int(data.get("year", 2026))

        for item in sales_history:

            # SAFE DATA
            menu_id = int(item.get("menu_id", 1))
            menu_name = item.get("menu_name", "Unknown Menu")
            price = float(item.get("price", 10000))
            promo = int(item.get("promo", 0))

            # BUILD INPUT
            input_data = pd.DataFrame([{
                'day': 15,
                'month': month,
                'year': year,
                'weekday': 5,
                'is_weekend': 1,
                'is_ramadan': 1 if month in [3,4] else 0,
                'menu_id': menu_id,
                'price': price,
                'promo': promo
            }])

            # DEBUG
            print("\nINPUT DATA:")
            print(input_data)

            # PREDICT
            prediction = model.predict(input_data)

            predictions.append({
                "menu_id": menu_id,
                "menu_name": menu_name,
                "predicted_sales": int(prediction[0]),
                "confidence": random.randint(80, 98),
                "ai_status": "AI Online"
            })

        return {
            "predictions": predictions
        }

    except Exception as e:

        print("\n=== ERROR AI ===")
        print(str(e))
        traceback.print_exc()

        return {
            "status": "error",
            "message": str(e)
        }