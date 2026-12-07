# For General Electric in the grunfeld table, what is the Pearson correlation between yearly gross investment and firm value?

**Status:** answered | **model:** `scripted` | **model turns:** 3 | **tool calls:** 3 (0 errors) | **time:** 0.04 s

**Tool `describe_table(table='grunfeld')`**

```text
grunfeld: 220 rows x 5 columns (one row per firm and year)
Grunfeld investment data, 11 large US firms, 1935-1954. invest is gross investment, value is the market value of the firm, capital is the stock of plant and equipment (all in millions of 1947 dollars).

columns:
           dtype  missing  unique
invest   float64        0     215
value    float64        0     218
capital  float64        0     219
firm      object        0      11
year       int64        0      20

summary statistics:
         count      mean       std       min       25%       50%       75%     max
invest   220.0   133.312   210.587     0.930    27.380    52.365    99.782  1486.7
value    220.0   988.578  1287.301    30.284   160.325   404.650  1605.925  6241.7
capital  220.0   257.109   293.228     0.800    67.100   180.100   344.500  2226.3
year     220.0  1944.500     5.779  1935.000  1939.750  1944.500  1949.250  1954.0

first rows:
   invest   value  capital            firm  year
0   317.6  3078.5      2.8  General Motors  1935
1   391.8  4661.7     52.6  General Motors  1936
2   410.6  5387.1    156.9  General Motors  1937
3   257.7  2792.2    209.2  General Motors  1938
4   330.8  4313.2    203.4  General Motors  1939
```

**Tool `run_python`**

```python
ge = grunfeld[grunfeld.firm == 'General Electric']
result = ge.invest.corr(ge.value)
result if isinstance(result, str) else float(result)
```

```text
0.31868824294376547
```

## Final answer

The result is 0.31868824294376547

- **value:** 0.31868824294376547
- **method:** Reference computation.
- **caveats:** none stated
