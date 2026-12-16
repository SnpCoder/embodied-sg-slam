# TUM RGB-D 4-Stage Ablation Benchmark (Official `evo` SE(3) Aligned)

| Sequence | Method | ATE RMSE (m) | ATE Max (m) | RPE RMSE (m) | Keyframes | Loops | Mean FPS | Local BA (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fr1_xyz` | VO-PnP | **0.0450** | 0.0937 | 0.0080 | 96 | 0 | 82.2 | 0.00 |
| `fr1_xyz` | VO-PnP+ICP | **0.0529** | 0.1147 | 0.0091 | 97 | 0 | 55.9 | 0.00 |
| `fr1_xyz` | VO-ICP+LocalBA | **0.0278** | 0.0821 | 0.0093 | 97 | 0 | 32.1 | 52.83 |
| `fr1_xyz` | Full-SLAM (+DINOv2 Loop PGO) | **0.0255** | 0.0973 | 0.0099 | 97 | 20 | 22.5 | 31.59 |
| `fr1_desk` | VO-PnP | **0.0845** | 0.1823 | 0.0125 | 119 | 0 | 80.3 | 0.00 |
| `fr1_desk` | VO-PnP+ICP | **0.0908** | 0.1911 | 0.0128 | 120 | 0 | 53.5 | 0.00 |
| `fr1_desk` | VO-ICP+LocalBA | **0.0686** | 0.1333 | 0.0141 | 120 | 0 | 27.8 | 37.71 |
| `fr1_desk` | Full-SLAM (+DINOv2 Loop PGO) | **0.0593** | 0.1181 | 0.0141 | 120 | 10 | 16.9 | 29.51 |
| `fr1_room` | VO-PnP | **0.4275** | 0.7669 | 0.0166 | 287 | 0 | 88.2 | 0.00 |
| `fr1_room` | VO-PnP+ICP | **0.5355** | 0.8533 | 0.0171 | 292 | 0 | 59.2 | 0.00 |
| `fr1_room` | VO-ICP+LocalBA | **0.4416** | 0.7780 | 0.0168 | 292 | 0 | 29.0 | 39.69 |
| `fr1_room` | Full-SLAM (+DINOv2 Loop PGO) | **0.1084** | 0.2729 | 0.0164 | 292 | 15 | 15.8 | 35.00 |
