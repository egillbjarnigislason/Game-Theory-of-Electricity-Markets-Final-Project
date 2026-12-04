import argparse
import time
import random
random.seed(10)
import threading

from read_ieee_case import read_case
from market_constraints import build_constraints
from golden_search import golden_search
import discrete_bid_model as dbm
import market_clear as mc
import finite_LP as flp
import separation_oracle as so


# usage: python main.py [case file] [time limit in seconds] [--discrete]   (defaults below are used if not given)
parser = argparse.ArgumentParser()
parser.add_argument("case_file", nargs="?", default="ieee data/pglib_opf_case30_ieee.m")
parser.add_argument("time_limit", nargs="?", type=float, default=200)
parser.add_argument("--discrete", "--cce", dest="discrete", action="store_true",
                    help="also run the discrete bid space version (CCE LP); default: skipped, only the continuous bid space PoA bound runs")
parser.add_argument("--subset-size", dest="starting_H_subset_size", type=int, default=10,
                    help="number of random joint bids in the initial finite set H (default 10)")
args = parser.parse_args()

ieee_file = args.case_file
max_time_in_seconds = args.time_limit
include_discrete_bid_model = args.discrete
accuracy = 10**-2
# starting_H_subset_size = 10 
starting_H_subset_size = args.starting_H_subset_size
minimum_bid_val = 10**-3
max_coefficient_for_bid = 10
num_steps_for_discrete_bid = 5


case = read_case(ieee_file) 

players = [g for g, gen in enumerate(case.gen) if gen.Pmax > 0]
min_a = minimum_bid_val
max_a = max(0.7, max_coefficient_for_bid * max([case.gencost[g].params[-3] for g in players]))
min_b = minimum_bid_val
max_b = max(120, max_coefficient_for_bid * max([case.gencost[g].params[-2] for g in players]))

#print(case)

print("Case loaded: ", case.name)

m = build_constraints(case)

#m.pprint()

# Each action is a tuple of (a, b) where a and b are the coefficients of the quadratic cost function for each generator.
# A joint action is a tuple of actions for all generators. For example, if there are 3 generators, a joint action could be ((a1, b1), (a2, b2), (a3, b3)).

social_cost_cache = {}
losses_cache = {}

def C(a):
    if a in social_cost_cache:
        return social_cost_cache[a]
    else:
        cleared_market = mc.clear_market(case, m, a)
        social_cost = mc.get_social_cost(case, cleared_market)
        social_cost_cache[a] = social_cost
        losses = mc.get_losses(case, cleared_market)
        losses_cache[a] = losses

        return social_cost

def c(a, i):
    if a in losses_cache:
        return losses_cache[a][i]
    else:
        cleared_market = mc.clear_market(case, m, a)
        losses = mc.get_losses(case, cleared_market)
        losses_cache[a] = losses
        social_cost = mc.get_social_cost(case, cleared_market)
        social_cost_cache[a] = social_cost
        return losses[i]

# calculate the lower bound for omega such that omega multiplied with all the true coefficients of the generators is still an allowed bid
# omega_left * min(a) = min_a => omega_left = min_a / min(a)
# omega_left = max(min_a / min([case.gencost[g].params[-3] for g in players]), min_b / min([case.gencost[g].params[-2] for g in players]))
omega_left = min_b / min([case.gencost[g].params[-2] for g in players if case.gencost[g].params[-2] > 0])


# calculate the upper bound for omega such that omega multiplied with all the true coefficients of the generators is still an allowed bid
# omega_right * max(a) = max_a => omega_right = max_a / max(a)
#omega_right = min(max_a / max([case.gencost[g].params[-3] for g in players]), max_b / max([case.gencost[g].params[-2] for g in players]))
omega_right = max_b / max([case.gencost[g].params[-2] for g in players if case.gencost[g].params[-2] > 0])


# one bid per GENERATOR (bid number g belongs to generator g); SYNC units get (min_a, min_b), which the market ignores
H_subset = set([tuple([(random.uniform(min_a, max_a), random.uniform(min_b, max_b)) if g in players else (min_a, min_b) for g in range(len(case.gen))]) for i in range(starting_H_subset_size)])
a_star = tuple([tuple([case.gencost[g].params[-3], case.gencost[g].params[-2]]) for g in range(len(case.gen))])
print("C(a_star): ", C(a_star))
epsilon = accuracy * C(a_star)
print("epsilon: ", epsilon)
val = float('inf')
k = 0
p = 1
v = 1
flpModel = flp.create_finite_LP(case, a_star, C, c, H_subset)
separation_oracle_model = so.create_separation_oracle(case, min_a, max_a, min_b, max_b, a_star, C, c)
poa_bound = float('inf')
start_time = time.time()

# per-iteration bounds, written next to result.txt (the HPC job runs inside the run folder)
bounds_file = "iteration_bounds.csv"
with open(bounds_file, "w") as f:
    f.write("iteration,elapsed_s,omega,lower_bound_p,val,oracle_bound,iteration_upper_bound,best_upper_bound\n")

certified = False
while time.time() - start_time < max_time_in_seconds:
    k += 1
    print("Iteration: ", k)

    rho_of_omega = lambda x: flp.solve_finite_LP(flpModel, x)[0]

    section_start_time = time.time()
    (w, p) = golden_search(rho_of_omega, omega_left, omega_right)
    print("Golden search finished in ", time.time() - section_start_time, " seconds")
    print("Optimal omega: ", w, "Optimal p: ", p)

    (p, v) = flp.solve_finite_LP(flpModel, w)

    section_start_time = time.time()
    (new_a, val, objective_upper_bound) = so.separation_oracle(
        separation_oracle_model, p, v, w, epsilon
    )
    print("Separation oracle finished in ", time.time() - section_start_time, " seconds")
    print("Val: ", val, "Objective upper bound: ", objective_upper_bound)
    print("POA bound from iteration: ", p + objective_upper_bound / C(a_star))
    poa_bound = min(poa_bound, p + objective_upper_bound / C(a_star))
    print("Current best POA bound: ", poa_bound)
    with open(bounds_file, "a") as f:
        f.write(f"{k},{time.time() - start_time:.1f},{w},{p},{val},{objective_upper_bound},{p + objective_upper_bound / C(a_star)},{poa_bound}\n")

    if objective_upper_bound <= epsilon:
        certified = True
        break

    H_subset.add(new_a)
    flp.add_action_to_LP(flpModel, new_a, C, c, a_star)

if certified:
    poa_bound = p + epsilon / C(a_star)
    print("poa_bound (using epsilon): ", poa_bound)
    poa_bound = p + objective_upper_bound / C(a_star)
    print("poa_bound (using oracle upper bound): ", poa_bound)
else:
    print("Time limit reached before convergence; no PoA bound is certified.")

print("Iterations: ", k)
print("Main algorithm finished in ", time.time() - start_time, " seconds")


def run_discrete_bid_model():
    full_set_of_actions = dbm.create_full_set_of_actions(
        case, num_steps_for_discrete_bid, min_a, max_a, min_b, max_b
    )
    print("Number of joint actions in the discrete bid set: ", len(full_set_of_actions))

    p = dbm.create_discrete_cce_lp(
        case, full_set_of_actions, a_star, C, c
    )
    print("CCE poa_bound (under discrete bid set): ", p)

if include_discrete_bid_model:
    start_time = time.time()
    dbm_thread = threading.Thread(target=run_discrete_bid_model, daemon=True)
    dbm_thread.start()
    dbm_thread.join(max_time_in_seconds)
    print("Discrete bid model finished in ", time.time() - start_time, " seconds")
else:
    print("Discrete bid space version (CCE) skipped (pass --discrete to include it).")
