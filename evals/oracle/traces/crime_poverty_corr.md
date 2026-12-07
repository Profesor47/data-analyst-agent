# Across all 51 rows of statecrime (50 states and DC), what is the Pearson correlation between the poverty rate and the violent crime rate?

**Status:** answered | **model:** `scripted` | **model turns:** 3 | **tool calls:** 3 (0 errors) | **time:** 0.18 s

**Tool `describe_table(table='statecrime')`**

```text
statecrime: 51 rows x 7 columns (one row per state; the state name is the index)
US state crime and demographics, 2009. violent and murder are rates per 100,000 people; hs_grad, poverty, single, white and urban are percentages. Includes the District of Columbia.

columns:
           dtype  missing  unique
violent  float64        0      51
murder   float64        0      38
hs_grad  float64        0      42
poverty  float64        0      40
single   float64        0      41
white    float64        0      47
urban    float64        0      51

summary statistics:
         count     mean      std     min      25%     50%      75%     max
violent   51.0  411.482  208.017  119.90  263.350  366.40  507.400  1348.9
murder    51.0    4.900    3.646    0.90    2.650    4.70    6.150    24.2
hs_grad   51.0   86.878    3.378   79.90   84.050   87.40   89.800    91.8
poverty   51.0   13.855    3.111    8.50   11.500   14.20   16.400    21.9
single    51.0   25.186    4.787   17.90   22.100   25.50   27.300    48.0
white     51.0   77.969   13.553   26.90   70.600   80.00   87.750    95.8
urban     51.0   60.670   20.802   17.38   46.565   59.17   78.415   100.0

first rows:
            violent  murder  hs_grad  poverty  single  white  urban
state                                                              
Alabama       459.9     7.1     82.1     17.5    29.0   70.0  48.65
Alaska        632.6     3.2     91.4      9.0    25.5   68.3  44.46
Arizona       423.2     5.5     84.2     16.5    
... (154 more characters)
```

**Tool `run_python`**

```python
result = statecrime.poverty.corr(statecrime.violent)
result if isinstance(result, str) else float(result)
```

```text
0.36268324613128217
```

## Final answer

The result is 0.36268324613128217

- **value:** 0.36268324613128217
- **method:** Reference computation.
- **caveats:** none stated
