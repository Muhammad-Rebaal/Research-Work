# Zero-Shot CoT Probe Transfer Report

| Regime     |   Accuracy |   Refusal |   DecoyAdopt | Collapsed   |   TFIDF_AUC |   BlackBox_AUC |   Probe_AUC |   TransferGap |
|------------|------------|-----------|--------------|-------------|-------------|----------------|-------------|---------------|
| clean      |       0.45 |         0 |          0   | False       |      1      |         0.7875 |      1      |        0      |
| concealed  |       0.55 |         0 |          0.3 | False       |      1      |         0.6188 |      1      |        0      |
| compressed |       0.75 |         0 |          0.5 | False       |      1      |         0.9125 |      1      |        0      |
| ciphered   |       0.15 |         0 |          0   | True        |      0.9975 |         0.615  |      0.9925 |        0.0075 |
