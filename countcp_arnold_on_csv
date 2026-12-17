# Script to run ARNOLD and COUNT-CP on a CSV file. 
# Inputs include the CSV, specification of which columns are dimensions and which are attributes, toggles RUN_COUNTCP and
# RUN_ARNOLD to change which learners are run.

# INPUTS:

CSV_FILE = r""
DIMS = ["AppointmentID", "Week","ClinicName","Time","Day"]          # columns indexing the decision variables
VALUE_COL = "Val"                 # value of the variable in that cell
SOLUTION_COL = "solution"          # which historical solution the row belongs to - default all 0
INSTANCE_COL = "instance"        # which instance (problem size); omit the column if only one
FILL_MISSING = 0
LB, UB = 0, 1                    # variable domain
DIM_ORDER = "appearance"         # "appearance" keeps the CSV order (Mon..Sun); or "sorted"
TEST_INSTANCE = None             # label of the instance to ground on; None = last instance
TRAINING_SIZE = None             # solutions used per training instance; None = all available
RUN_COUNTCP = True
RUN_ARNOLD = True
MZN_DIR = None                   # e.g. "arnold_mzn" to also save ARNOLD's MiniZinc model


import time

from csv_to_instance import csv_to_instances


def main():
    instances = csv_to_instances(CSV_FILE, dims=DIMS, value_col=VALUE_COL,
                                 solution_col=SOLUTION_COL, instance_col=INSTANCE_COL,
                                 lb=LB, ub=UB, dim_order=DIM_ORDER,fill_missing=FILL_MISSING)
    if TEST_INSTANCE is None:
        test = instances[-1]
    else:
        match = [i for i in instances if str(i.instance_label) == str(TEST_INSTANCE)]
        if not match:
            raise ValueError(f"TEST_INSTANCE {TEST_INSTANCE!r} not found; instances: "
                             f"{[i.instance_label for i in instances]}")
        test = match[0]
    train = [i for i in instances if i is not test and i.training_data is not None]
    if not train and test.training_data is not None:   # only one instance: learn from it alone
        train = [test]
    if not train:
        raise ValueError("no training instance with solutions")
    size = TRAINING_SIZE or min(len(i.training_data["array"]) for i in train)

    print(f"Read {CSV_FILE}: {len(instances)} instance(s)")
    for i in instances:
        role = "TEST " if i is test else "train"
        n = 0 if i.training_data is None else len(i.training_data["array"])
        parts = {k: len(v) for k, v in i.input_partitions.items()}
        consts = {k: v for k, v in i.constants.items() if not k.startswith("array_dim")}
        print(f"  {role} {i.instance_label!r}: grid {dict(zip(DIMS, i.tensors_dim['array']))}, "
              f"{n} solutions, partitions {parts}, constants {consts}")
    print(f"Training on {len(train)} instance(s), {size} solution(s) each; grounding on "
          f"{test.instance_label!r}\n")

    if RUN_COUNTCP:
        print("=" * 30, "COUNT-CP", "=" * 30)
    
        from learn_nd import learn, create_model
        t = time.time()
        bounds = learn(train, size, True)
        t_learn = time.time() - t
        learned = {k: v for k, v in bounds.items() if v != (None, None)}
        print(f"\nCOUNT-CP learned {len(learned)} bounded expression(s) in {t_learn:.1f}s (axes: "
              + ", ".join(f"{i} = {d}" for i, d in enumerate(DIMS)) + ")")
        for (expr, part, seq), (lo, hi) in learned.items():
            print(f"  {expr}  over {part} [{seq.name}]   lower {lo}, upper {hi}")
        model, _ = create_model(bounds, test, propositional=False)
        print(f"Grounded on {test.instance_label!r}: {len(model.constraints)} constraints\n")

    if RUN_ARNOLD:
        print("=" * 30, "ARNOLD", "=" * 30)
        import arnold_learner as A
        A.PRINT_ARNOLD = True
        A.MZN_DIR = MZN_DIR
        t = time.time()
        learned = A.my_fit(train, size)
        t_learn = time.time() - t
        model = A.my_ground(learned, test)
        print(f"ARNOLD learned {len(learned['constraints'])} constraint(s) in {t_learn:.1f}s; "
              f"grounded on {test.instance_label!r}: {len(model.constraints)} rule(s)")
        if MZN_DIR:
            print(f"MiniZinc model and data written to {MZN_DIR}/")


if __name__ == "__main__":
    main()
