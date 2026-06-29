# Main Dynamic Run

Reference log:

- `logs/paper_audit/Ours_Dynamic_seed1234.out`

Epoch-180 summary:

| Dataset | Rank-1 | mAP |
|---|---:|---:|
| CUHK03 | 96.3 | 95.8 |
| Market-1501 | 96.6 | 92.7 |
| MSMT17 | 87.4 | 71.6 |
| Celebrity | 60.4 | 16.8 |
| PRCC | 59.0 | 70.5 |
| Occluded-Duke | 74.8 | 65.8 |
| SYSU-MM01 | 64.3 | 65.4 |
| UAVHuman | 71.4 | 73.1 |

AG-ReID.v2 cross-view results:

| Split | Rank-1 | mAP |
|---|---:|---:|
| A→C | 92.6 | 88.8 |
| A→W | 93.7 | 90.1 |
| C→A | 88.9 | 83.9 |
| W→A | 90.5 | 85.6 |
