# Literature Gap & Comparator Mapping (Gate A Reassessment)

*Review depth is explicitly recorded. No full-text claims are made for sources reviewed via metadata/existing project notes only.*

| Reference | Review Depth | Domain & Fault Assumption | Fault ID Required? | Multiple Hypotheses? | Uncertainty / Abstention | Difference vs ThermoTrust |
|---|---|---|---|---|---|---|
| **Tan et al. (2024)**, *Safety of Linear Systems under Severe Sensor Attacks* (`arXiv:2409.08413`) | Metadata / notes | Linear dynamical systems; adversarial sensor attacks | Avoided via set-based estimation | Implicit | Reachable-set safety bounds | ThermoTrust targets empirical nonlinear cooling plant telemetry under ambiguity & distribution shift. |
| **Kheradmandi & Down (2020)**, *Data Driven Fault Tolerant Thermal Management of Data Centers* (`ICNC2020`) | Metadata / notes | Data-centre thermal management | Fault-tolerant model switching | Limited | Model-based / empirical | Focuses on fault-tolerant thermal control rather than hypothesis-intersection abstention trade-offs. |
| **Data-driven FTPC for rack-based cooling (2021)** (`S0957415821001100`) | Metadata / notes | Rack-based data-centre cooling | Explicit fault detection/tolerance | No | Predictive control constraints | Different cooling architecture; does not evaluate omit-one hypothesis intersection. |
| **Oliveira et al. (2022)**, *Split Conformal Prediction and Non-Exchangeable Data* (`arXiv:2203.15885`) | Metadata / notes | Non-exchangeable time series | N/A | N/A | Weighted / non-exchangeable CP | Directly informs ThermoTrust's calibration limitations under Q1/Q2 → Q3 shift. |
| **Wabersich & Zeilinger (2018)**, *Predictive Safety Filter* (`arXiv:1812.05506`) | Metadata / notes | Constrained nonlinear systems | N/A | No | Safety filter + backup policy | Motivates ThermoTrust's fallback feasibility criterion (currently `BLOCKED`). |
| **AlphaDataCenterCooling (2024)** (`S030626192402484X`) | Repo README / metadata | Virtual DC cooling testbed | N/A | N/A | Simulator only | Plant testbed; reuse license remains `UNCONFIRMED`. |
| **Wang et al. (2001)**, *Validating BMS Sensors for Chiller Condition Monitoring* | Metadata / notes | Chiller BMS sensor validation | Explicit sensor validation | No | Residual thresholds | Commits to sensor fault identification prior to action. |

## Handbook Comparator Roles

- **`B5`**: Single reconstruction or single selected diagnosis before decision screening.
- **`B6`**: Equivalent worst-case interval-envelope comparator (mathematically equivalent when action sets, hypotheses, and interval bounds match identically — no superiority claimed over an equivalent baseline).
- **`B7`**: Pooled calibration vs grouped calibration.
