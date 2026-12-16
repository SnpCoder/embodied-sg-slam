# Closed-Loop Habitat-Sim ReplicaCAD Active ObjectNav Benchmark

| Method & Sensor Condition | Episodes | Success Rate (SR) | SPL | Mean SLAM ATE (m) | Mean Coverage ($m^2$) | Mean Steps |
|---|---:|---:|---:|---:|---:|---:|
| GT-Oracle (Clean) | 15 | **46.7%** | **0.456** | 0.0000 | 28.37 | 37.0 |
| VO-PnP (Clean) | 15 | **53.3%** | **0.452** | 0.1542 | 34.91 | 51.5 |
| Embodied-SG-SLAM (Clean) | 15 | **46.7%** | **0.456** | 0.0573 | 29.38 | 41.0 |
| VO-PnP (Corrupted) | 15 | **26.7%** | **0.195** | 0.4292 | 35.57 | 63.8 |
| Embodied-SG-SLAM (Corrupted) | 15 | **46.7%** | **0.375** | 0.3669 | 29.93 | 52.3 |
