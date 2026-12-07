# Estimate Okun's law by OLS with an intercept: regress the quarter-on-quarter change in the unemployment rate (percentage points) on annualised real GDP growth, defined as 400 times the change in log realgdp. What is the slope coefficient?

**Status:** answered | **model:** `scripted` | **model turns:** 3 | **tool calls:** 3 (0 errors) | **time:** 0.25 s

**Tool `describe_table(table='macrodata')`**

```text
macrodata: 203 rows x 14 columns (one row per quarter (columns year and quarter))
US macroeconomic series, 1959Q1-2009Q3. realgdp, realcons, realinv, realgovt and realdpi are in billions of chained 2005 dollars; cpi is the consumer price index; m1 is the money stock; tbilrate is the 3-month Treasury bill rate (%); unemp is the unemployment rate (%); pop is population (millions); infl is the annualised inflation rate (%); realint is the real interest rate (%).

columns:
            dtype  missing  unique
year        int64        0      51
quarter     int64        0       4
realgdp   float64        0     203
realcons  float64        0     202
realinv   float64        0     203
realgovt  float64        0     203
realdpi   float64        0     203
cpi       float64        0     203
m1        float64        0     200
tbilrate  float64        0     183
unemp     float64        0      56
pop       float64        0     203
infl      float64        0     179
realint   float64        0     177

summary statistics:
          count      mean       std       min       25%       50%       75%        max
year      203.0  1983.877    14.687  1959.000  1971.000  1984.000  1996.500   2009.000
quarter   203.0     2.493     1.119     1.000     1.500     2.000     3.000      4.000
realgdp   203.0  7221.172  3214.956  2710.349  4440.104  6559.594  9629.346  13415.266
realcons  203.0  4825.293  2313.346  1707.400  2874.100  4299.900  6398.150   9363.600
realinv   203.0  1012.864   585.102   259.764
... (1557 more characters)
```

**Tool `run_python`**

```python
g = 400 * np.log(macrodata.realgdp).diff()
du = macrodata.unemp.diff()
d = pd.concat([g, du], axis=1, keys=['g', 'du']).dropna()
result = sm.OLS(d.du, sm.add_constant(d.g)).fit().params['g']
result if isinstance(result, str) else float(result)
```

```text
-0.06713043237528254
```

## Final answer

The result is -0.06713043237528254

- **value:** -0.06713043237528254
- **method:** Reference computation.
- **caveats:** none stated
