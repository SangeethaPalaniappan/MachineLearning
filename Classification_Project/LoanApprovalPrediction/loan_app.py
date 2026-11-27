"""Loan approval prediction page using a local scikit-learn pickle model."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import pickle
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "loan_approval_prediction.pkl"
FEATURES = (
    "Age", "Gender", "Married", "Education", "Self_Employed",
    "Credit_Score", "Annual_Income", "Loan_Amount", "Existing_Loans",
)
logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


def predict(features):
    # Pickle files can run code while loading. Only load a trusted model file.
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    row = [[features[name] for name in FEATURES]]
    prediction = model.predict(row)[0]
    return int(prediction)


PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Loan approval predictor</title>
  <style>
    :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #172554; background: #f3f6fb; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 32px 16px; }
    main { width: min(100%, 720px); background: #fff; border: 1px solid #e2e8f0; border-radius: 20px; padding: 34px; box-shadow: 0 18px 50px #1e3a8a12; }
    .eyebrow { color: #2563eb; font-size: 12px; font-weight: 750; letter-spacing: .12em; text-transform: uppercase; }
    h1 { margin: 8px 0; font-size: clamp(26px, 5vw, 34px); letter-spacing: -.03em; }
    .intro { margin: 0 0 26px; color: #64748b; line-height: 1.55; }
    .grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 17px; }
    label { display: block; color: #334155; font-size: 13px; font-weight: 650; }
    input, select { display: block; width: 100%; margin-top: 7px; padding: 12px 13px; border: 1px solid #cbd5e1; border-radius: 10px; font: inherit; color: #0f172a; outline: none; background: white; }
    input:focus, select:focus { border-color: #2563eb; box-shadow: 0 0 0 3px #2563eb20; }
    button { width: 100%; border: 0; border-radius: 10px; margin-top: 24px; padding: 14px; background: #2563eb; color: white; font: inherit; font-weight: 700; cursor: pointer; }
    button:hover { background: #1d4ed8; } button:disabled { opacity: .65; cursor: wait; }
    #result { margin-top: 18px; padding: 16px; border-radius: 12px; background: #eff6ff; color: #1e3a8a; font-weight: 700; }
    #result[hidden] { display: none; } #result.approved { background: #ecfdf5; color: #047857; } #result.denied, #result.error { background: #fef2f2; color: #991b1b; }
    .hint { margin: 7px 0 0; color: #64748b; font-size: 11px; font-weight: 400; }
    @media (max-width: 620px) { main { padding: 25px 20px; } .grid { grid-template-columns: 1fr 1fr; gap: 14px; } }
    @media (max-width: 420px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <div class="eyebrow">Loan estimate</div>
    <h1>Check your loan approval estimate</h1>
    <p class="intro">Enter the applicant and loan details to get a prediction from the loan model.</p>
    <form id="predict-form">
      <div class="grid">
        <label>Age<input name="Age" type="number" min="0" step="1" placeholder="e.g. 35" required></label>
        <label>Gender<select name="Gender" required><option value="" disabled selected>Select</option><option value="0">0</option><option value="1">1</option></select><p class="hint">Use the 0/1 encoding from your training data.</p></label>
        <label>Married<select name="Married" required><option value="" disabled selected>Select</option><option value="0">0</option><option value="1">1</option></select><p class="hint">Use the 0/1 encoding from your training data.</p></label>
        <label>Education<select name="Education" required><option value="" disabled selected>Select</option><option value="0">0</option><option value="1">1</option></select><p class="hint">Use the 0/1 encoding from your training data.</p></label>
        <label>Self-employed<select name="Self_Employed" required><option value="" disabled selected>Select</option><option value="0">0</option><option value="1">1</option></select><p class="hint">Use the 0/1 encoding from your training data.</p></label>
        <label>Credit score<input name="Credit_Score" type="number" min="0" step="1" placeholder="e.g. 700" required></label>
        <label>Annual income<input name="Annual_Income" type="number" min="0" step="any" placeholder="e.g. 60000" required></label>
        <label>Loan amount<input name="Loan_Amount" type="number" min="0" step="any" placeholder="e.g. 20000" required></label>
        <label>Existing loans<input name="Existing_Loans" type="number" min="0" step="1" placeholder="e.g. 1" required></label>
      </div>
      <button id="submit" type="submit">Predict approval</button>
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
      result.className = '';
      const features = Object.fromEntries(new FormData(form).entries());
      try {
        const response = await fetch('/predict', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(features)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Prediction failed.');
        result.textContent = data.approved ? 'Loan approved' : 'Loan not approved';
        result.classList.add(data.approved ? 'approved' : 'denied');
      } catch (error) {
        result.textContent = error.message;
        result.classList.add('error');
      }
      result.hidden = false;
      button.disabled = false;
      button.textContent = 'Predict approval';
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
                raise ValueError("All inputs must be finite numbers zero or greater.")
            prediction = predict(features)
            self._json_response(200, {"approved": bool(prediction), "prediction": prediction})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            self._json_response(400, {"error": f"Please enter valid non-negative numbers for all fields. ({error})"})
        except FileNotFoundError:
            self._json_response(500, {"error": "Model file not found: loan_approval_prediction.pkl"})
        except Exception as error:
            LOGGER.exception("Loan approval prediction failed")
            self._json_response(500, {"error": f"Model prediction failed: {error}"})

    def _json_response(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8001), Handler)
    print("Loan approval predictor is running at http://127.0.0.1:8001")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
