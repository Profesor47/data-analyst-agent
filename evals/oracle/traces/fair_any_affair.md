# In the fair survey, what percentage of respondents reported any time in extramarital affairs (affairs greater than zero)?

**Status:** answered | **model:** `scripted` | **model turns:** 3 | **tool calls:** 3 (0 errors) | **time:** 0.09 s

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
result = 100 * (fair.affairs > 0).mean()
result if isinstance(result, str) else float(result)
```

```text
32.249450204209865
```

## Final answer

The result is 32.249450204209865

- **value:** 32.249450204209865
- **method:** Reference computation.
- **caveats:** none stated
