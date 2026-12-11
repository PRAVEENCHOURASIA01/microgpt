Passages: 262 from 4 test documents (400 characters each, 600 characters before).
Copy-free subset (no retrieved chunk shares 40+ characters with the passage): 248 passages.

## corpus-plain-20261211-084436

Mean bits per byte by condition:

| none | random | preceding | bm25 | dense | bm25+preceding | oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.519 | 2.660 | 2.546 | 2.612 | 2.606 | 2.531 | 2.595 |

Paired comparisons, all passages:

| A → B | Passages | A bits/byte | B bits/byte | Change (95% CI) | B better / worse | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none → random | 262 | 2.519 | 2.660 | +0.141 (+0.129 to +0.153) | 12 / 250 | 4.8e-59 |
| none → preceding | 262 | 2.519 | 2.546 | +0.027 (+0.019 to +0.034) | 77 / 185 | 2e-11 |
| none → bm25 | 262 | 2.519 | 2.612 | +0.093 (+0.083 to +0.103) | 26 / 236 | 1.6e-43 |
| none → dense | 262 | 2.519 | 2.606 | +0.087 (+0.077 to +0.097) | 25 / 237 | 1.7e-44 |
| random → bm25 | 262 | 2.660 | 2.612 | -0.048 (-0.063 to -0.034) | 176 / 86 | 2.8e-08 |
| random → dense | 262 | 2.660 | 2.606 | -0.055 (-0.069 to -0.041) | 186 / 75 | 4.7e-12 |
| preceding → bm25+preceding | 262 | 2.546 | 2.531 | -0.014 (-0.017 to -0.012) | 182 / 57 | 2.1e-16 |
| random → oracle | 262 | 2.660 | 2.595 | -0.065 (-0.080 to -0.051) | 183 / 79 | 1.1e-10 |

Paired comparisons, copy-free passages:

| A → B | Passages | A bits/byte | B bits/byte | Change (95% CI) | B better / worse | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none → random | 248 | 2.537 | 2.676 | +0.139 (+0.127 to +0.151) | 12 / 236 | 4e-55 |
| none → preceding | 248 | 2.537 | 2.565 | +0.029 (+0.021 to +0.036) | 72 / 176 | 3.2e-11 |
| none → bm25 | 248 | 2.537 | 2.634 | +0.097 (+0.087 to +0.107) | 22 / 226 | 7.9e-44 |
| none → dense | 248 | 2.537 | 2.627 | +0.091 (+0.081 to +0.100) | 20 / 228 | 7e-46 |
| random → bm25 | 248 | 2.676 | 2.634 | -0.042 (-0.056 to -0.027) | 164 / 84 | 4.2e-07 |
| random → dense | 248 | 2.676 | 2.627 | -0.048 (-0.062 to -0.035) | 173 / 74 | 2.6e-10 |
| preceding → bm25+preceding | 248 | 2.565 | 2.551 | -0.014 (-0.017 to -0.012) | 171 / 56 | 1e-14 |
| random → oracle | 248 | 2.676 | 2.619 | -0.057 (-0.071 to -0.043) | 170 / 78 | 5.1e-09 |

## corpus-retrieval-20261211-085152

Mean bits per byte by condition:

| none | random | preceding | bm25 | dense | bm25+preceding | oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.856 | 2.560 | 2.469 | 2.530 | 2.518 | 2.466 | 2.517 |

Paired comparisons, all passages:

| A → B | Passages | A bits/byte | B bits/byte | Change (95% CI) | B better / worse | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none → random | 262 | 2.856 | 2.560 | -0.295 (-0.318 to -0.272) | 242 / 20 | 1.3e-49 |
| none → preceding | 262 | 2.856 | 2.469 | -0.387 (-0.411 to -0.362) | 258 / 4 | 5.3e-71 |
| none → bm25 | 262 | 2.856 | 2.530 | -0.325 (-0.351 to -0.299) | 244 / 18 | 8.5e-52 |
| none → dense | 262 | 2.856 | 2.518 | -0.338 (-0.363 to -0.314) | 254 / 8 | 1.4e-64 |
| random → bm25 | 262 | 2.560 | 2.530 | -0.030 (-0.047 to -0.014) | 153 / 109 | 0.0078 |
| random → dense | 262 | 2.560 | 2.518 | -0.043 (-0.058 to -0.028) | 164 / 97 | 4e-05 |
| preceding → bm25+preceding | 262 | 2.469 | 2.466 | -0.003 (-0.006 to -0.000) | 137 / 102 | 0.028 |
| random → oracle | 262 | 2.560 | 2.517 | -0.043 (-0.059 to -0.027) | 173 / 89 | 2.3e-07 |

Paired comparisons, copy-free passages:

| A → B | Passages | A bits/byte | B bits/byte | Change (95% CI) | B better / worse | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none → random | 248 | 2.866 | 2.578 | -0.288 (-0.312 to -0.265) | 228 / 20 | 7e-46 |
| none → preceding | 248 | 2.866 | 2.490 | -0.377 (-0.401 to -0.352) | 244 / 4 | 6.9e-67 |
| none → bm25 | 248 | 2.866 | 2.552 | -0.314 (-0.339 to -0.288) | 230 / 18 | 5e-48 |
| none → dense | 248 | 2.866 | 2.539 | -0.328 (-0.352 to -0.303) | 240 / 8 | 1.4e-60 |
| random → bm25 | 248 | 2.578 | 2.552 | -0.026 (-0.042 to -0.009) | 144 / 104 | 0.013 |
| random → dense | 248 | 2.578 | 2.539 | -0.039 (-0.054 to -0.025) | 155 / 92 | 7.3e-05 |
| preceding → bm25+preceding | 248 | 2.490 | 2.487 | -0.003 (-0.006 to +0.000) | 129 / 98 | 0.046 |
| random → oracle | 248 | 2.578 | 2.540 | -0.037 (-0.053 to -0.023) | 162 / 86 | 1.6e-06 |

## corpus-plain-20261211-084436 → corpus-retrieval-20261211-085152, same condition

| A → B | Passages | A bits/byte | B bits/byte | Change (95% CI) | B better / worse | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 262 | 2.519 | 2.856 | +0.337 (+0.314 to +0.359) | 7 / 255 | 4.3e-66 |
| random | 262 | 2.660 | 2.560 | -0.100 (-0.115 to -0.086) | 213 / 49 | 1.5e-25 |
| preceding | 262 | 2.546 | 2.469 | -0.077 (-0.088 to -0.066) | 215 / 47 | 7.5e-27 |
| bm25 | 262 | 2.612 | 2.530 | -0.082 (-0.093 to -0.071) | 216 / 46 | 1.6e-27 |
| dense | 262 | 2.606 | 2.518 | -0.088 (-0.100 to -0.077) | 217 / 45 | 3.4e-28 |
| bm25+preceding | 262 | 2.531 | 2.466 | -0.066 (-0.076 to -0.055) | 207 / 55 | 6.5e-22 |
| oracle | 262 | 2.595 | 2.517 | -0.078 (-0.090 to -0.066) | 212 / 50 | 6.4e-25 |

