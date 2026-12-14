"""
Constraint-level precision and recall, by entailment (instead of sampling solutions).

For one instance, with learned model L and target model T:
  precision = share of learned constraints c with  T |= c   (T and not c has no solution)
  recall    = share of target constraints t with   L |= t   (L and not t has no solution)

So a learned constraint is correct if every true solution satisfies it (true-but-redundant
constraints count as correct), and a target constraint is recovered if the learned model forces it.

Two levels are reported:
  ground : every ground constraint counts once
  rule   : each top-level entry of model.constraints counts once, and is correct only if
           all of its ground constraints are. A learner that adds one list per learned rule
           (m += [groundings of rule]) therefore gets rule-level scores per learned rule.
"""
from cpmpy import SolverLookup
from cpmpy.transformations.normalize import toplevel_list


def _ground(entry):
    """All ground constraints in one model entry (an expression or a nested list)."""
    return [c for c in toplevel_list(entry, merge_and=False) if not isinstance(c, bool)]


def _entailed(model_constraints, c, time_limit):
    """True if every solution of model_constraints satisfies c, False if not,
    None if the solver ran out of time before deciding."""
    s = SolverLookup.get("ortools")
    s += model_constraints
    s += ~c
    found = s.solve(time_limit=time_limit)
    if found:
        return False
    if s.status().exitstatus.name == "UNKNOWN":
        return None
    return True


def _satisfiable(model_constraints, time_limit):
    s = SolverLookup.get("ortools")
    s += model_constraints
    return bool(s.solve(time_limit=time_limit))


def constraint_scores(learned_model, target_model, time_limit=60):
    """time_limit: seconds per entailment check. A check that times out counts as NOT
    entailed (conservative) and is reported in n_timeouts, so it can be rerun with more time."""
    L_rules = [_ground(e) for e in learned_model.constraints]
    T_rules = [_ground(e) for e in target_model.constraints]
    L_all = [c for r in L_rules for c in r]
    T_all = [c for r in T_rules for c in r]

    learned_consistent = _satisfiable(L_all, time_limit)

    # precision: learned constraints implied by the target
    L_ok = [[_entailed(T_all, c, time_limit) for c in r] for r in L_rules]
    # recall: target constraints implied by the learned model
    T_ok = [[_entailed(L_all, t, time_limit) for t in r] for r in T_rules]

    n_timeouts = sum(x is None for r in L_ok + T_ok for x in r)
    L_ok = [[x is True for x in r] for r in L_ok]
    T_ok = [[x is True for x in r] for r in T_ok]

    def share(flags):
        return 100.0 * sum(flags) / len(flags) if flags else 100.0

    return {
        "ground_precision": share([x for r in L_ok for x in r]),
        "ground_recall": share([x for r in T_ok for x in r]),
        "rule_precision": share([all(r) for r in L_ok if r]),
        "rule_recall": share([all(r) for r in T_ok if r]),
        "n_learned_ground": len(L_all),
        "n_target_ground": len(T_all),
        "n_learned_rules": sum(1 for r in L_rules if r),
        "n_target_rules": sum(1 for r in T_rules if r),
        # if the learned model has no solutions it implies everything, so its recall is meaningless
        "learned_consistent": learned_consistent,
        # entailment checks that hit time_limit (counted as not entailed above)
        "n_timeouts": n_timeouts,
    }
