# Live /predict tests

| # | Scenario | Inputs | Predicted Usage (kWh) |
|---|---|---|---|
| 1 | Sunday night, light load | Lagging_Reactive_kVarh=2.9, Leading_Reactive_kVarh=0, Lagging_PF=73.0, Leading_PF=100, NSM=900, Hour=0, Month=1, Day_of_week=Sunday, Load_Type=Light_Load | **3.3** |
| 2 | Wednesday midday, medium load | Lagging_Reactive_kVarh=12.0, Leading_Reactive_kVarh=0, Lagging_PF=85.0, Leading_PF=100, NSM=43200, Hour=12, Month=6, Day_of_week=Wednesday, Load_Type=Medium_Load | **24.48** |
| 3 | Thursday afternoon, maximum load | Lagging_Reactive_kVarh=25.0, Leading_Reactive_kVarh=0, Lagging_PF=92.0, Leading_PF=100, NSM=54000, Hour=15, Month=9, Day_of_week=Thursday, Load_Type=Maximum_Load | **58.82** |

Live URL: https://steel-industry-energy-consumption-cxhj.onrender.com · tested on 2026-12-18
