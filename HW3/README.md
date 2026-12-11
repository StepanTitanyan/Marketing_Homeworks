# Homework 3: Survival Analysis

Marketing course, instructor Karen Hovhannisyan. Student: Stepan Titanyan.

In this homework I look at why customers of a telecom company leave, using data about 1000 of them. I build AFT models with five distributions, choose the Log-Normal one, keep only the significant features, and then calculate the CLV of each customer and a yearly retention budget.

## Files

- `survival_analysis.ipynb` - the code and the report (report is at the end)
- `telco.csv` - the data
- `requirements.txt` - packages needed

## How to run

```
pip install -r requirements.txt
jupyter notebook survival_analysis.ipynb
```

## Results in short

- Customers with internet or voice service are more likely to leave. Older customers, married ones, those who have lived at the same address longer, and E-service, Plus or Total service customers (compared to Basic) are less likely to leave.
- The most valuable segment is Plus service and E-service customers without internet: 37% of customers and 42% of the total CLV.
- About 71 of the 726 active customers are expected to leave within a year, and I suggest a retention budget of about 240,000.
