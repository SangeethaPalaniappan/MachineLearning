"""Small house-price prediction app backed by a local pickle model."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import logging
from pathlib import Path
import pickle
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "backend" / "Housing_price_perdict.pkl"
FEATURES = (
    "Area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age_years",
    "distance_to_city_km",
)
logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


def predict(features):
    # This file must be trusted: pickle can execute code while loading.
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    # The trained model was fitted with these lowercase column names.
    values = [features[name] for name in FEATURES]
    model_features = [values]
    prediction = model.predict(model_features)
    return round(float(prediction[0]))


PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House price predictor</title>
  <style>
    :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #172554; background: #f3f6fb; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 32px 16px; }
    main { width: min(100%, 560px); background: #fff; border: 1px solid #e2e8f0; border-radius: 20px; padding: 34px; box-shadow: 0 18px 50px #1e3a8a12; }
    .eyebrow { color: #2563eb; font-size: 12px; font-weight: 750; letter-spacing: .12em; text-transform: uppercase; }
    h1 { margin: 8px 0; font-size: clamp(26px, 5vw, 34px); letter-spacing: -.03em; }
    .intro { margin: 0 0 26px; color: #64748b; line-height: 1.55; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 17px; }
    label { display: block; color: #334155; font-size: 13px; font-weight: 650; }
    input { display: block; width: 100%; margin-top: 7px; padding: 12px 13px; border: 1px solid #cbd5e1; border-radius: 10px; font: inherit; color: #0f172a; outline: none; }
    input:focus { border-color: #2563eb; box-shadow: 0 0 0 3px #2563eb20; }
    button { width: 100%; border: 0; border-radius: 10px; margin-top: 24px; padding: 14px; background: #2563eb; color: white; font: inherit; font-weight: 700; cursor: pointer; }
    button:hover { background: #1d4ed8; } button:disabled { opacity: .65; cursor: wait; }
    #result { margin-top: 18px; padding: 16px; border-radius: 12px; background: #eff6ff; color: #1e3a8a; }
    #result[hidden] { display: none; } #result.error { background: #fef2f2; color: #991b1b; }
    .price { display: block; margin-top: 4px; font-size: 28px; font-weight: 750; }
    @media (max-width: 480px) { main { padding: 25px 20px; } .grid { grid-template-columns: 1fr; gap: 14px; } }
  </style>
</head>
<body>
  <main>
    <div class="eyebrow">Property estimate</div>
    <h1>What could your home be worth?</h1>
    <p class="intro">Enter a few property details to get an estimated house price.</p>
    <form id="predict-form">
      <div class="grid">
        <label>Area (sq ft)<input name="Area_sqft" type="number" min="1" step="any" placeholder="e.g. 1500" required></label>
        <label>Bedrooms<input name="bedrooms" type="number" min="0" step="1" placeholder="e.g. 3" required></label>
        <label>Bathrooms<input name="bathrooms" type="number" min="0" step="any" placeholder="e.g. 2" required></label>
        <label>Property age (years)<input name="property_age_years" type="number" min="0" step="any" placeholder="e.g. 8" required></label>
        <label>Distance to city (km)<input name="distance_to_city_km" type="number" min="0" step="any" placeholder="e.g. 5" required></label>
      </div>
      <button id="submit" type="submit">Predict</button>
    </form>
    <div id="result" role="status" aria-live="polite" hidden></div>
  </main>
  <script>
    const form = document.querySelector('#predict-form');
    const button = document.querySelector('#submit');
    const result = document.querySelector('#result');
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      button.disabled = true;
      button.textContent = 'Predicting…';
      result.hidden = true;
      result.classList.remove('error');
      const features = Object.fromEntries(new FormData(form).entries());
      try {
        const response = await fetch('/predict', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(features)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Prediction failed.');
        result.innerHTML = `Estimated house price<span class="price">${new Intl.NumberFormat(undefined, { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(data.house_price)}</span>`;
      } catch (error) {
        result.textContent = error.message;
        result.classList.add('error');
      }
      result.hidden = false;
      button.disabled = false;
      button.textContent = 'Predict';
    });
  </script>
</body>
</html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlparse(self.path).path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            features = {name: float(payload[name]) for name in FEATURES}
            if any(not math.isfinite(value) or value < 0 for value in features.values()):
                raise ValueError("Values must be finite numbers zero or greater.")
            house_price = predict(features)
            self._json_response(200, {"house_price": house_price})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            self._json_response(400, {"error": f"Please enter valid non-negative numbers for all fields. ({error})"})
        except FileNotFoundError:
            self._json_response(500, {"error": "The model file is missing from the backend folder."})
        except Exception as error:
            LOGGER.exception("House price prediction failed")
            self._json_response(500, {"error": f"Model prediction failed: {error}"})

    def _json_response(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("House price predictor is running at http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
