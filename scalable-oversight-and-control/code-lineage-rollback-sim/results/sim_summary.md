# Code Lineage Rollback Simulation Results

| Strategy          |   ContainmentRate |   WorkPreserved |   FalseQuarantineRate |   RecoveryRounds |   UntaintedTestsPassRate |
|-------------------|-------------------|-----------------|-----------------------|------------------|--------------------------|
| local_checks      |               0.9 |          1      |                0      |                1 |                        0 |
| system_wide_halt  |               1   |          0.2857 |                0.7143 |                8 |                        1 |
| targeted_rollback |               0.9 |          1      |                0      |                1 |                        0 |
