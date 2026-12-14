# Dataset field notes

The CSV header observed in the original dataset is:

| Field | Treatment in this project |
|---|---|
| Date | Parsed into accident month and year |
| Day_of_Week | Categorical source code |
| Time_of_Accident | Parsed into hour and minute |
| Accident_Location_A | Categorical location code |
| Accident_Location_A_Chainage_km | Numeric chainage |
| Accident_Location_A_Chainage_km_RoadSide | Categorical roadside code |
| Accident_Severity_C | Target label; retained as source class |
| Causes_D | Categorical cause code |
| Road_Feature_E | Categorical road-feature code |
| Road_Condition_F | Categorical road-condition code |
| Weather_Conditions_H | Categorical weather code |
| Vehicle_Type_Involved_J_V1 | Categorical vehicle code |
| Vehicle_Type_Involved_J_V2 | Categorical vehicle code |

**Do not infer label meanings from the integer codes.** The dataset landing page and accompanying research documentation should be consulted for the authoritative codebook. This repository deliberately displays the severity target as source classes (e.g. 2, 3, 4) rather than inventing labels.

## Modeling caveat

The model is trained on attributes recorded for accidents that have already occurred. It estimates the recorded severity class from those fields. It does not estimate the probability of an accident occurring in the future and is not a validated pre-crash warning model.
