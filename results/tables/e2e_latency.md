End-to-end latency through the FastAPI service (HTTP on localhost, ONNX Runtime, 1 intra-op thread, 4 async workers; 4-core CPU container).

| model                              | paradigm               |   rest_p50_ms |   rest_p95_ms |   rest_p99_ms |   batch256_ms |   batch256_per_sample_ms |   concurrent32_p95_ms |   concurrent_throughput_rps |   ws_msgs |   ws_server_infer_p50_ms |   ws_server_infer_p95_ms |   ws_interarrival_p50_ms |   ws_target_interval_ms |
|:-----------------------------------|:-----------------------|--------------:|--------------:|--------------:|--------------:|-------------------------:|----------------------:|----------------------------:|----------:|-------------------------:|-------------------------:|-------------------------:|------------------------:|
| Random Forest (A)                  | Classical              |         2.374 |         3.262 |         4.145 |         12.64 |                   0.0494 |                52.014 |                       752.1 |       150 |                    0.685 |                    0.974 |                    5.988 |                       5 |
| XGBoost (A)                        | Classical              |         2.536 |         3.246 |         4.251 |         18.24 |                   0.0712 |               122.121 |                       646.3 |       150 |                    0.66  |                    1.131 |                    6.002 |                       5 |
| LightGBM (A+H)                     | Classical              |         2.656 |         3.17  |         4.219 |         20.92 |                   0.0817 |               153     |                       547.5 |       150 |                    0.694 |                    0.871 |                    5.613 |                       5 |
| SLDA (CL, no memory)               | Continual learning     |         2.446 |         3.198 |         9.871 |         14.16 |                   0.0553 |               148.05  |                       550.9 |       150 |                    0.51  |                    0.68  |                    6.017 |                       5 |
| Replay-LGBM (CL, M=200)            | Continual learning     |         2.626 |         3.297 |         3.572 |         24.11 |                   0.0942 |               112.946 |                       707.3 |       150 |                    0.62  |                    0.814 |                    5.994 |                       5 |
| Transformer (MTST, CE)             | Sequential DL          |         2.938 |         4.098 |         4.542 |         82.91 |                   0.3239 |                54.52  |                       787.5 |       150 |                    0.899 |                    1.3   |                    5.444 |                       5 |
| GRU (MTST tokens)                  | Sequential DL          |         2.773 |         4.041 |         4.71  |         66.92 |                   0.2614 |               187.581 |                       496.7 |       150 |                    0.711 |                    1.02  |                    5.552 |                       5 |
| LSTM (MTST tokens)                 | Sequential DL          |         3.277 |         3.561 |         4.833 |         68.3  |                   0.2668 |               187.647 |                       439   |       150 |                    0.658 |                    0.832 |                    6.026 |                       5 |
| 1D-CNN (spectrum)                  | Sequential DL          |         2.763 |         3.509 |         3.934 |         82.53 |                   0.3224 |               178.391 |                       490.8 |       150 |                    0.678 |                    0.924 |                    6.014 |                       5 |
| TEML encoder + ProtoNet (few-shot) | Few-shot meta-learning |         3.007 |         3.673 |         4.669 |         87.52 |                   0.3419 |               163.375 |                       480.2 |       nan |                  nan     |                  nan     |                  nan     |                     nan |

Server-side rolling metrics:

```json
{
 "Random Forest (A)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 1.4454284996645583,
  "p95_ms": 5.534831249633498,
  "p99_ms": 8.295753250467886
 },
 "XGBoost (A)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.6760199999007455,
  "p95_ms": 1.6420274998836248,
  "p99_ms": 3.9371690499592478
 },
 "LightGBM (A+H)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.6763505007256754,
  "p95_ms": 1.8374795001818711,
  "p99_ms": 5.982833000734885
 },
 "SLDA (CL, no memory)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.5379129997891141,
  "p95_ms": 1.5525084997989325,
  "p99_ms": 2.250123150224679
 },
 "Replay-LGBM (CL, M=200)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.6845995003459393,
  "p95_ms": 2.1805007502280205,
  "p99_ms": 7.250192200308435
 },
 "Transformer (MTST, CE)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 2.428999000130716,
  "p95_ms": 7.484470500003226,
  "p99_ms": 13.42428545017354
 },
 "GRU (MTST tokens)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.7632580000063172,
  "p95_ms": 3.0001720001564536,
  "p99_ms": 10.664601700000215
 },
 "LSTM (MTST tokens)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.7669574997635209,
  "p95_ms": 4.381095750431996,
  "p99_ms": 10.836163700650978
 },
 "1D-CNN (spectrum)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.7036829997559835,
  "p95_ms": 1.925337000102445,
  "p99_ms": 4.959260449959388
 },
 "TEML encoder + ProtoNet (few-shot)": {
  "requests": 506,
  "samples_served": 1782,
  "p50_ms": 0.927117499486485,
  "p95_ms": 2.4967140002445376,
  "p99_ms": 6.779423800344352
 }
}
```
