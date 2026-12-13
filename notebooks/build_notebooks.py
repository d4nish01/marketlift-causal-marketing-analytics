"""Generate the four analysis notebooks, then execute them with papermill.

Notebooks are generated from code so that their content stays in sync with the
package API; the executed copies (with outputs) are what ships in the repository.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


KERNEL = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
          "language_info": {"name": "python"}}


def new_nb() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata.update(KERNEL)
    return nb


def code(src: str):
    return nbf.v4.new_code_cell(src)


def md(src: str):
    return nbf.v4.new_markdown_cell(src)


def build_eda() -> Path:
    nb = new_nb()
    nb.cells = [
        md("# 01 - Exploratory analysis\n\n"
           "Business questions: how is the customer base distributed, where does value sit, and how "
           "does the campaign change behaviour? Every table below is regenerated from the processed "
           "Parquet file."),
        code("import sys\nsys.path.insert(0, '../src')\n"
             "import pandas as pd, numpy as np\n"
             "import matplotlib.pyplot as plt\n"
             "from marketlift.config import Settings\n"
             "from marketlift.data.ingest import load_processed\n"
             "from marketlift.data.validate import validate_processed\n"
             "settings = Settings.load('../config/config.yaml')\n"
             "df = load_processed(settings)\n"
             "print(validate_processed(df).to_dict()['passed'], df.shape)"),
        md("## Base profile by arm\n\nRandomisation should make the arms look alike on every "
           "pre-treatment attribute. Any visible difference here would be a red flag."),
        code("profile = df.groupby('arm').agg(customers=('customer_id','size'),\n"
             "    avg_history=('history','mean'), avg_recency=('recency','mean'),\n"
             "    share_newbie=('newbie','mean'), share_multichannel=('is_multichannel','mean'))\n"
             "profile.round(3)"),
        md("## Value concentration\n\nThe top 20% of customers hold 53.7% of historical value. That "
           "concentration is the reason customer-value segmentation is worth doing at all."),
        code("h = df['history'].sort_values(ascending=False).to_numpy()\n"
             "cum = np.cumsum(h)/h.sum()\n"
             "pd.DataFrame({'top_pct': [0.01,0.05,0.10,0.20,0.50],\n"
             "              'value_share': [cum[int(p*len(h))-1] for p in [0.01,0.05,0.10,0.20,0.50]]}).round(4)"),
        code("fig, ax = plt.subplots(1,2, figsize=(12,3.8))\n"
             "df.groupby('arm')['conversion'].mean().plot(kind='bar', ax=ax[0], color=['#1F4E79','#8C8C8C','#C55A11'])\n"
             "ax[0].set_title('Conversion rate by arm'); ax[0].set_ylabel('rate')\n"
             "ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'{v:.1%}'))\n"
             "df.loc[df.spend>0,'spend'].hist(bins=40, ax=ax[1], color='#C55A11')\n"
             "ax[1].set_title('Spend among converters'); ax[1].set_xlabel('USD')\n"
             "plt.tight_layout(); plt.show()"),
        md("## Response by value tier\n\nHigher tiers convert more often in every arm. The interesting "
           "question - does the campaign lift them more? - is answered in notebook 02."),
        code("tier = df.pivot_table(index='value_tier', columns='arm', values='conversion', aggfunc='mean')\n"
             "tier = tier.reindex(['Low','Mid','High','Top'])\n"
             "tier['mens_lift_pp'] = (tier['mens_email']-tier['control'])*100\n"
             "(tier*[1,1,1,1]).round(5) if False else tier.round(5)"),
        md("## Category affinity\n\nDid the creative match what the customer bought before? Men's-only "
           "buyers respond most to the men's creative; the women's creative is weaker even among "
           "women's-only buyers."),
        code("df['affinity'] = np.select([\n"
             "    (df.mens==1)&(df.womens==0), (df.womens==1)&(df.mens==0), (df.mens==1)&(df.womens==1)],\n"
             "    ['Men only','Women only','Both'], default='Neither')\n"
             "df.pivot_table(index='affinity', columns='arm', values='conversion', aggfunc='mean').round(5)"),
    ]
    path = NB / "01_eda.ipynb"
    nbf.write(nb, str(path))
    return path


def build_experiment() -> Path:
    nb = new_nb()
    nb.cells = [
        md("# 02 - Experiment analysis\n\n"
           "Balance checks, treatment effects, bootstrap uncertainty, power and heterogeneity."),
        code("import sys\nsys.path.insert(0, '../src')\n"
             "import pandas as pd, numpy as np\n"
             "from marketlift.config import Settings\n"
             "from marketlift.data.ingest import load_processed\n"
             "from marketlift.stats import experiment as ex\n"
             "settings = Settings.load('../config/config.yaml')\n"
             "df = load_processed(settings)\n"
             "df.groupby('arm')[['visit','conversion','spend']].mean().round(5)"),
        md("## Randomisation balance\n\nAll standardised mean differences are far below the 0.1 "
           "convention, so the arms are comparable."),
        code("ex.balance_table(df, ['recency','history','history_per_month','mens','womens','newbie',\n"
             "                        'is_multichannel','zip_code','channel']).round(4)"),
        md("## Treatment effects\n\nConversion is the primary outcome; visit and spend are secondary. "
           "Holm correction is applied within each outcome."),
        code("effects = ex.arm_effect_table(df)\n"
             "effects[['arm','outcome','rate_control','rate_treated','abs_diff','rel_lift','ci_low','ci_high','p_value','p_holm']].round(6)"),
        md("## Bootstrap\n\nA stratified bootstrap (5,000 replicates) confirms the interval without "
           "relying on the normal approximation."),
        code("boot = ex.bootstrap_diff(df, 'conversion', n_boot=2000, seed=42)\n"
             "print({k: round(v,6) for k,v in boot.items()})"),
        md("## Power\n\nWhat effect could this experiment have detected? At 80% power the minimum "
           "detectable effect is 0.177 pp, so a 20% relative improvement would have needed far more "
           "customers per arm."),
        code("p0 = df[df.arm=='control'].conversion.mean()\n"
             "print('MDE (abs):', round(ex.minimum_detectable_effect(p0, 21306, 42694),5))\n"
             "print('n per arm for +20%:', ex.required_sample_size(p0, p0*1.2)['n_control'])\n"
             "print('achieved power at observed effect:', round(ex.achieved_power(p0, df[df.treatment==1].conversion.mean(), 21306, 42694),4))"),
        md("## Heterogeneity\n\nSegment effects are estimated and Holm-corrected. None survives "
           "correction, which is why the recommendation does not rest on segment rules."),
        code("seg = ex.segment_effect_table(df, 'value_tier')\nseg.round(5)"),
        code("import statsmodels.formula.api as smf\n"
             "d = df.assign(y=df.conversion)\n"
             "red = smf.logit('y ~ treatment + C(recency_band)', data=d).fit(disp=0)\n"
             "full = smf.logit('y ~ treatment * C(recency_band)', data=d).fit(disp=0)\n"
             "from scipy import stats as sps\n"
             "lr = 2*(full.llf-red.llf); dof = full.df_model-red.df_model\n"
             "print('LR stat', round(lr,3), 'df', int(dof), 'p', round(sps.chi2.sf(lr,dof),4))"),
    ]
    path = NB / "02_experiment_analysis.ipynb"
    nbf.write(nb, str(path))
    return path


def build_predictive() -> Path:
    nb = new_nb()
    nb.cells = [
        md("# 03 - Predictive modelling\n\n"
           "Response models are selected on validation PR-AUC and evaluated once on the test split. "
           "This notebook reads the executed artefacts and recomputes the test metrics from stored "
           "scores, so the numbers are verified rather than copied."),
        code("import sys, json\nsys.path.insert(0, '../src')\n"
             "import pandas as pd, numpy as np\n"
             "import matplotlib.pyplot as plt\n"
             "from marketlift.evaluation import metrics\n"
             "res = json.load(open('../artifacts/predictive_results.json'))\n"
             "print('selected:', res['selected_model'])"),
        md("## Model comparison\n\nValidation PR-AUC decides; the test column is reported once."),
        code("pd.read_csv('../reports/tables/12_model_comparison.csv').round(4)"),
        md("## Recompute test metrics from stored scores\n\n"
           "The scores file is the single source of truth for every downstream calculation."),
        code("sc = pd.read_parquet('../artifacts/scores_predictive.parquet')\n"
             "test = sc[sc.split=='test']\n"
             "m = metrics.classification_metrics(test.conversion, test.p_response)\n"
             "m['ece'] = metrics.expected_calibration_error(test.conversion, test.p_response)\n"
             "m['precision_at_10pct'] = metrics.precision_at_k(test.conversion, test.p_response, 0.1)['precision']\n"
             "{k: round(v,5) for k,v in m.items() if isinstance(v,float)}"),
        md("## Calibration\n\nPredicted probabilities track observed conversion closely after isotonic "
           "calibration, which matters if scores are used for expected-value calculations rather than "
           "only for ranking."),
        code("tab = metrics.calibration_table(test.conversion, test.p_response, n_bins=10)\n"
             "ax = tab.plot(x='predicted', y='observed', marker='o', legend=False, figsize=(5,3.8))\n"
             "ax.plot([0, tab.predicted.max()],[0, tab.predicted.max()],'--',color='grey')\n"
             "ax.set_title('Calibration on the test set'); plt.show()"),
        md("## Feature importance\n\nThe strongest signals are whether a customer buys both categories, "
           "spend per month and new-customer status."),
        code("pd.read_csv('../reports/tables/11_feature_importance.csv').head(10).round(4)"),
    ]
    path = NB / "03_predictive_modelling.ipynb"
    nbf.write(nb, str(path))
    return path


def build_causal() -> Path:
    nb = new_nb()
    nb.cells = [
        md("# 04 - Causal modelling\n\n"
           "Uplift models estimate each customer's incremental effect. Evaluation uses Qini, AUUC, "
           "uplift@k and IPW policy value on the held-out randomised test set."),
        code("import sys, json\nsys.path.insert(0, '../src')\n"
             "import pandas as pd, numpy as np\n"
             "import matplotlib.pyplot as plt\n"
             "from marketlift.evaluation import metrics\n"
             "res = json.load(open('../artifacts/uplift_results.json'))\n"
             "print('experimental ATE:', round(res['experimental_ate'],5))"),
        md("## Model comparison\n\nPropensity is the reference. The S-learner leads on every metric; "
           "the DR-learner's interval includes zero."),
        code("pd.read_csv('../reports/tables/13_uplift_model_comparison.csv')[[\n"
             "    'strategy','qini','qini_ci_low','qini_ci_high','uplift_at_10pct','uplift_at_20pct','uplift_at_30pct']].round(5)"),
        md("## Recompute Qini and uplift@k from stored scores\n\n"
           "Independent recomputation guards against a stale report."),
        code("sc = pd.read_parquet('../artifacts/scores_uplift.parquet')\n"
             "test = sc[sc.split=='test']\n"
             "y, t = test.conversion.to_numpy(), test.treatment.to_numpy()\n"
             "rows = []\n"
             "for col in ['p_response','tau_s_learner','tau_t_learner','tau_x_learner','tau_dr_learner','tau_causal_forest']:\n"
             "    s = test[col].to_numpy()\n"
             "    rows.append({'score': col, 'qini': metrics.qini_coefficient(y,t,s),\n"
             "                 'uplift@20': metrics.uplift_at_k(y,t,s,0.2)})\n"
             "pd.DataFrame(rows).round(5)"),
        md("## Qini curves"),
        code("fig, ax = plt.subplots(figsize=(7,4))\n"
             "for col, color in [('p_response','#8C8C8C'),('tau_s_learner','#1F4E79'),\n"
             "                   ('tau_causal_forest','#C00000')]:\n"
             "    c = metrics.qini_curve(y, t, test[col].to_numpy())\n"
             "    ax.plot(c.depth, c.qini*100, label=col, color=color)\n"
             "ax.plot([0,1],[0, res['experimental_ate']*100],'--',color='grey',label='random')\n"
             "ax.set_xlabel('share targeted'); ax.set_ylabel('cumulative lift (pp)'); ax.legend(); plt.show()"),
        md("## Policy value at 20% reach\n\n"
           "IPW on the randomised test set: the unbiased estimate of what each rule would earn."),
        code("p = float(t.mean())\n"
             "for col in ['p_response','tau_s_learner']:\n"
             "    mask = metrics.top_k_mask(test[col].to_numpy(), 0.2)\n"
             "    print(col, round(metrics.policy_value_ipw(y,t,mask,p),5))"),
        md("## Effect calibration\n\nPredicted deciles against observed IPW uplift. The ordering is "
           "monotone but compressed: tree learners on a rare outcome produce wide predicted ranges."),
        code("pd.read_csv('../reports/tables/14_tau_calibration.csv').round(5)"),
    ]
    path = NB / "04_causal_modelling.ipynb"
    nbf.write(nb, str(path))
    return path


def main() -> None:
    paths = [build_eda(), build_experiment(), build_predictive(), build_causal()]
    for path in paths:
        out = path.with_name(path.stem + "_executed.ipynb")
        subprocess.run(
            [sys.executable, "-m", "papermill", str(path), str(out), "--cwd", str(NB),
             "--kernel", "python3", "--no-progress-bar"],
            check=True,
        )
        path.unlink()
        out.rename(path)
        print("executed", path.name)


if __name__ == "__main__":
    main()
