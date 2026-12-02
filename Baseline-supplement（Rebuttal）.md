# Supplementary Experiments and Revised §5.3

This document incorporates eight additional tool–DBMS experiments: Radar on MySQL, MariaDB, and TiDB; THANOS on MySQL, MariaDB, and Percona; and TLP and NoREC on DuckDB. Each configuration is tested for 24 hours. The revised §5.3 below integrates these results into the comparative analysis and Table 5, with added or revised table entries highlighted in red.

## 5.3 Comparative Study

To illustrate the effectiveness of our approach, we conduct our comparative study from two perspectives: tool level and oracle level. At the tool level, we compare DMLScope with eight representative logical bug detection approaches, including PQS, NoREC, TLP, DQE, PINOLO, EET, Radar, and THANOS, by running each evaluated tool–DBMS configuration for 24 hours. The comparison is restricted to the DBMSs jointly evaluated with DMLScope and each baseline. As shown in Table 5, DMLScope consistently outperforms the baselines in terms of triggered logical bugs, finding 5, 4, 2, 10, 7, 4, 7, and 11 more bugs than PQS, NoREC, TLP, DQE, PINOLO, EET, Radar, and THANOS, respectively, where each increment is computed only on the commonly evaluated DBMSs.

At the oracle level, we analyze the detected bugs and the observation mechanisms of the compared approaches. The results show that the 25 logical bugs detected by DMLScope are entirely disjoint from those triggered by all eight baseline tools. DMLScope reasons about DML state effects, including which rows are affected and how their values are modified. In contrast, query-centric approaches such as PQS, NoREC, TLP, PINOLO, and EET define correctness over returned query results. Although DQE targets DML statements, its oracle checks cross-statement row-access consistency, rather than value-level modifications. Radar compares query results across databases with identical data but different metadata, while THANOS compares execution results and final states across storage engines. DMLScope instead checks approximate relations between the effects of related DML statements executed from the same pre-state. These differences in oracle design, together with the disjoint bug sets, demonstrate the complementary detection capabilities of DMLScope and highlight the value of testing DML correctness through state-effect relations.

**Table 5. Number of logical bugs triggered in 24 hours.**

| DBMS | PQS | NoREC | TLP | DQE | PINOLO | EET | <span style="color: red;">Radar</span> | <span style="color: red;">THANOS</span> | DMLScope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MySQL | 0 | — | 4 | 0 | 2 | 3 | <span style="color: red;">2</span> | <span style="color: red;">1</span> | 5 |
| MariaDB | — | 0 | — | 0 | 1 | — | <span style="color: red;">0</span> | <span style="color: red;">0</span> | 3 |
| MonetDB | — | — | — | — | — | — | — | — | 9 |
| Percona | — | — | — | — | — | — | — | <span style="color: red;">1</span> | 5 |
| DuckDB | — | <span style="color: red;">0</span> | <span style="color: red;">0</span> | — | — | — | — | — | 1 |
| TiDB | — | — | 2 | 0 | 0 | 0 | <span style="color: red;">1</span> | — | 2 |
| **Total** | **0** | **0** | **6** | **0** | **3** | **3** | <span style="color: red;"><strong>3</strong></span> | <span style="color: red;"><strong>2</strong></span> | **25** |
| **Increment** | **5** | <span style="color: red;"><strong>4</strong></span> | <span style="color: red;"><strong>2</strong></span> | **10** | **7** | **4** | <span style="color: red;"><strong>7</strong></span> | <span style="color: red;"><strong>11</strong></span> | — |

**Note.** “—” indicates that no result is reported for the corresponding tool–DBMS configuration. “Increment” is computed on the commonly evaluated DBMSs between each baseline and DMLScope. Red entries mark added or revised results.
