# ACCOUNT

Extending tensor-based constraint acquisition frameworks of ARNOLD and COUNT-CP. Paper to follow.

ARNOLD: https://github.com/mohitKULeuven/arnold
https://doi.org/10.24963/ijcai.2019/158
COUNT-CP: https://github.com/ML-KULeuven/COUNT-CP
https://doi.org/10.4230/LIPIcs.CP.2022.29
Benchmark tests: https://doi.org/10.5281/zenodo.5155465

CPMpy benchmark tests (and COUNT-CP ablation test) were run on Intel Core Ultra 7 165U CPU with 12 cores, up to 1.70GHz and 32GB RAM
Ablation study (except COUNT-CP) tests were run on Intel Xeon Gold 6438M CPU with cores, up to 2.20 GHz and 128GB RAM, Windows 11


# CPMpy tests:

timeout_wrapper calls CPMpy_master_script which runs ARNOLD, COUNT-CP, and ACCOUNT on the tests completed by COUNT-CP

This requires installation of scripts from their repositories (linked above) with slight adjustments (importing "my_fit" and "my_ground" from ACCOUNT_cpmpy_tests, an adjustment of COUNT-CP's script to handle >2 dimensions).

# Motivating example tests:

These were run on confidential data; synthetic example data to follow.

ACCOUNT_ablation_learner and countcp_arnold_on_csv called to run these programs on csv. csv_to_arnold_instance and csv_to_count_cp instance convert the input to a format suitable to be run on the original scripts. Again this requires installation of scripts from their repositories (linked above)



# Paper link and more details to follow. 
