# Wearable activity and hypertension classification
Megan Hillyer — NJIT, Topics in FinTech

Download DEMO_H, BMX_H, BPX_H, BPQ_H and PAXDAY_H from https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2013 into a local data folder. Install dependencies with `pip install -r requirements.txt`, then run `python analysis.py data`. The script prints descriptive statistics, regression and validation results and saves roc.png. The analysis is cross-sectional and exploratory; examination weights do not correct all monitor nonresponse or account for survey clustering in inference. No insurance pricing data are used.
