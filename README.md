
# Sentiment App - Ready Package

## Contents
- models_utils.py (custom ML classes)
- train_and_serialize.py (download data, train models, create pickles)
- app.py (Flask web app)
- templates/, static/ (UI)
- requirements.txt
- Dockerfile
- .github/workflows/ci-deploy.yml

## Quick start (local)

1. Create virtual env and activate:
   ```
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

2. Install requirements:
   ```
   pip install -r requirements.txt
   ```

3. Train models and create pickles (this downloads IMDB dataset):
   ```
   python train_and_serialize.py
   ```

4. Run the app:
   ```
   python app.py
   ```
   Open http://127.0.0.1:5000

## Docker
Build:
```
docker build -t sentiment-app .
docker run -p 5000:5000 sentiment-app
```

## CI/CD
- Add DOCKERHUB_USERNAME and DOCKERHUB_TOKEN to GitHub secrets to enable Docker push in CI workflow.
- Optionally use Render or Heroku for automatic deployments.

