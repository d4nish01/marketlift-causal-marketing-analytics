.PHONY: install data analysis models policy all test dashboard excel clean

install:
	pip install -r requirements.txt && pip install -e .

data:
	python -m marketlift.pipeline --stage ingest,sql

analysis: data
	python -m marketlift.pipeline --stage eda,stats

models: analysis
	python -m marketlift.pipeline --stage predictive --models logistic_regression,random_forest,lightgbm,xgboost
	python -m marketlift.pipeline --stage predictive
	python -m marketlift.pipeline --stage uplift --models s_learner,t_learner,x_learner,dr_learner,causal_forest
	python -m marketlift.pipeline --stage uplift

policy: models
	python -m marketlift.pipeline --stage policy,reports,excel

all: policy

test:
	pytest -q

dashboard:
	streamlit run dashboard/app.py

excel:
	python -m marketlift.pipeline --stage excel

clean:
	rm -rf data/processed/*.parquet data/*.duckdb artifacts/model_runs artifacts/uplift_runs
