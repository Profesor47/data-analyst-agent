# In the fair data, fit a logistic regression of having any affair (affairs > 0) on rate_marriage, age, yrs_married, children, religious and educ, with an intercept. What is the odds ratio for a one-point increase in rate_marriage?

**Status:** answered | **model:** `scripted` | **model turns:** 3 | **tool calls:** 3 (0 errors) | **time:** 0.1 s

**Tool `describe_table(table='fair')`**

```text
fair: 6366 rows x 9 columns (one row per respondent)
Survey of married women (Redbook magazine, 1974). rate_marriage 1 (very poor) to 5 (very good); age and yrs_married in years; children count; religious 1 (not) to 4 (strongly); educ in years; occupation codes 1-6; affairs is a measure of time spent in extramarital affairs (0 = none).

columns:
                   dtype  missing  unique
rate_marriage    float64        0       5
age              float64        0       6
yrs_married      float64        0       7
children         float64        0       6
religious        float64        0       4
educ             float64        0       6
occupation       float64        0       6
occupation_husb  float64        0       6
affairs          float64        0      77

summary statistics:
                  count    mean    std   min   25%   50%     75%   max
rate_marriage    6366.0   4.110  0.961   1.0   4.0   4.0   5.000   5.0
age              6366.0  29.083  6.848  17.5  22.0  27.0  32.000  42.0
yrs_married      6366.0   9.009  7.280   0.5   2.5   6.0  16.500  23.0
children         6366.0   1.397  1.433   0.0   0.0   1.0   2.000   5.5
religious        6366.0   2.426  0.878   1.0   2.0   2.0   3.000   4.0
educ             6366.0  14.210  2.178   9.0  12.0  14.0  16.000  20.0
occupation       6366.0   3.424  0.942   1.0   3.0   3.0   4.000   6.0
occupation_husb  6366.0   3.850  1.346   1.0   3.0   4.0   5.000   6.0
affairs          6366.0   0.705  2.203   0.0   0.0   0.0   0.485  57.6


... (623 more characters)
```

**Tool `run_python`**

```python
y = (fair.affairs > 0).astype(int)
X = sm.add_constant(fair[['rate_marriage', 'age', 'yrs_married', 'children', 'religious', 'educ']])
result = float(np.exp(sm.Logit(y, X).fit(disp=0).params['rate_marriage']))
result if isinstance(result, str) else float(result)
```

```text
0.49201444082777496
```

## Final answer

The result is 0.49201444082777496

- **value:** 0.49201444082777496
- **method:** Reference computation.
- **caveats:** none stated
