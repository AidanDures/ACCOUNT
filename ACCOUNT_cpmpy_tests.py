# Script to run ACCOUNT on CPMpy tests. Inputs at the top include boolean VALUE_PAIRS so that searching for constraints 
# of the shape S1 may be toggled on/off, scale types of attributes for the CPMpy problems (e.g. "minurses" for nurse 
# rostering)

#INPUTS:

# Optional definition of scale types. If not defnined, default is nominal dimensions, ratio attributes (change?)
DIM_SCALE_TYPES = {}
# Invalid (label, value) combinations: cells with a given label in a grid or partition
# dimension (e.g. ward = A) that never take a given value (e.g. shift = 2), although given how
# often that value occurs overall it would be expected there at least VALUE_PAIR_MIN_EXPECTED
# times. Grounded as X[cell] != value for every cell with that label.
VALUE_PAIRS = False
VALUE_PAIR_DIMS = None              # dimensions to check; None = all grid columns and partitions
VALUE_PAIR_CUT_OFF = 0.01           # flag if observed / expected count is at most this
VALUE_PAIR_MIN_EXPECTED = 10        # ... and at least this many were expected (so absence means something)

# Scale types for each of the problems in CPMpy library:
ATTR_SCALE_TYPES = {"minNurses": "interval", "maxNurses": "interval",
                    "size": "nominal", "board_dim0": "nominal", "board_dim1": "nominal",
                    "array_dim0": "nominal", "array_dim1": "nominal",
                    "square_dim0": "nominal", "square_dim1": "nominal",
                    "list_dim0": "nominal"}

import time

start=time.perf_counter()

from itertools import combinations, chain, product

import numpy as np

import pandas as pd

import math

import matplotlib.pyplot as plt

from collections import Counter

def partition_memberships(inst, name):
    """
    For each custom partition provided, this works out the groups each row (hence corresponding tensor element) belongs to.
    This is neccessary for when the custom partitions allows each row to be in multiple custom partitions.
    """
    memberships = {}
    for key, groups in inst.input_partitions.items():
        cell_groups = {idx: [] for idx in np.ndindex(inst.tensors_dim[name])}
        for g, group in enumerate(groups):
            for (t, *cell) in group:
                if t == name:
                    cell_groups[tuple(cell)].append(g)
        memberships[key] = cell_groups
    return memberships


def training_to_df(train_instances, training_size):
    frames = []
    offset = 0                                           # running count of examples so far
    partition_keys = []                                  # custom partition columns
    constant_keys = []                                   # provided attribute columns
    for inst in train_instances:
        name = list(inst.training_data)[0]               # single tensor per problem
        data = inst.training_data[name][:training_size]  # The instances solutions, taking only the first training_size rows

      
        idx = np.indices(data.shape).reshape(data.ndim, -1)   # all index combinations flattened into one row 

        df = pd.DataFrame({"count": idx[0] + offset})    # unique label per training example
        for d in range(1, data.ndim):
            df[f"col{d}"] = idx[d]                  # Create a label for each dimension column
        df["value"] = data.ravel()                  # Add a column of values taken from the input data 
        df["value_lb"] = int(inst.var_lbs[name].min())   # Find lower and upper bounds on values
        df["value_ub"] = int(inst.var_ubs[name].max())   

        memberships = partition_memberships(inst, name) # Find the membership groups using above-defined function
        cells = list(zip(*idx[1:]))                      # grid position of each row - idx[0] is example number
        for key, cell_groups in memberships.items():
            df[key] = [list(cell_groups[c]) for c in cells]
            if key not in partition_keys:
                partition_keys.append(key)

        for key, v in inst.constants.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                df[key] = v
                if key not in constant_keys:
                    constant_keys.append(key)

        frames.append(df)

        offset += data.shape[0]                          # next instance continues the numbering

    out = pd.concat(frames, ignore_index=True)

    list_cols = []
    for key in partition_keys:
        if out[key].map(len).eq(1).all():
            out[key] = out[key].map(lambda l: l[0])
        else:
            list_cols.append(key)

    out.astype({c: str for c in list_cols}).to_excel("Review.xlsx")   # lists written as text
    return out.reset_index(), partition_keys, list_cols, constant_keys   # 'index' column + partition/constant info





def my_fit(train_instances, training_size):
    global df
    df, partition_keys, list_cols, constant_keys = training_to_df(train_instances, training_size)   # Get the dataframe, custom partitions, columns, and constants (attributes) from the input array
 
    
    def Input(df, dim_cols, attr_cols):   # CSV file, list of indcies, list of indices
        #print(df)
        missing = [c for c in list(dim_cols) + list(attr_cols) if c not in df.columns]

        if missing:

            raise KeyError(f"Columns not found in CSV: {missing}")

        dims_df = df[list(dim_cols)]

        attrs_df = df[list(attr_cols)]
        

        return dim_cols, attr_cols, dims_df, attrs_df, df   #These will become global variables

    

    # INPUTS, TO BE CHANGED:

    grid_cols = [c for c in df.columns if c.startswith("col") and c[3:].isdigit()]   # We collect the column names as defined in training_to_df
    dims=["index","count"] + grid_cols + ["value"] + partition_keys   # Builds the list of dimensions from the grid columns, the values decision variables take, and the custom partitions

    MULTI_VALUE_DIMENSION = False

    MULTI_DIM = dims[-1]

    key_index=0

    attrs=list(constant_keys) # These are attributes given as input (e.g. min Nurses)

    dim_scale_types={d: DIM_SCALE_TYPES.get(d, "nominal") for d in dims}  # We can define the scale types of dimensions  
    attr_scale_types={a: ATTR_SCALE_TYPES.get(a, "ratio") for a in attrs} # We can also define the scale types of attributes 

    dim_scale_intervals={}  # The magnitude of a single 'step' increase in a dimension - e.g. time goes up in 0.25 hour steps

    attr_scale_intervals={} # As above

    
    global dim_cols,attr_cols,dims_df_attrs_df
    dim_cols, attr_cols, dims_df, attrs_df, df=Input(df,dims,attrs)

    # Define the table to use when fixing each of the columns in cols
    def frame_for(cols):
        frame = df  # Start from default of full table
        for c in cols:
            if c in list_cols:
                frame = frame.explode(c).dropna(subset=[c]) # For column where entries can be a list of values, we want to create a   row for each such value
                frame[c] = frame[c].astype(int)  # To ensure that grouping works
        return frame
    

    # We will use 0 and 1 as candidate bounds later.

    attrs_df['zeros']=0

    attrs_df['ones']=1

    attr_partial_order=[]

    

    # Collect all the unique values for each dimension and attribute - we have to make a function to do this when the column takes list values

    def unique_dim_values():

        dim_values={}

        for dim in dim_cols:

            if dim in list_cols:   # alues of a list column = every group number appearing in any list
                dim_values[dim]=sorted(set(chain.from_iterable(df[dim])))
                continue

            dim_values[dim]=sorted(df[dim].unique())

        return dim_values

    dim_values=unique_dim_values()

    

    def unique_attr_values():

        attr_values={}

        for attr in attr_cols:

            attr_values[attr]=sorted(df[attr].unique())

        return attr_values

    attr_values=unique_attr_values

    

    # We find a partial ordering of attribute columns, where col1<=col2 if for all rows the value at col1<= value at col2

    # This will be used to check whether one constraint is entailed by another since the values summed over in one constraint are always

    # <= the values summed over in another.

    

    def encode(df,cols,order=None):

        sub=df[cols]

        if order is None:

            vals=pd.unique(sub.to_numpy().ravel())

            vals= [v for v in vals if not pd.isna(v)]

            order=sorted(vals,key=lambda v: (isinstance(v,str),v))

        rank={v: r for r,v in enumerate(order)}

        codes = sub.apply(lambda s: s.map(rank))

        return codes.to_numpy(dtype=float)

    

    def order_matrix(df,cols=None, order=None, chunk=100_000):

        cols=list(df.columns if cols is None else cols)

        A=encode(df,cols,order)

        n,k=A.shape

        L=np.ones((k,k), dtype=bool)

        for s in range(0,n,chunk):

            B=A[s:s+chunk]

            for i in range(k):

                L[i] &= (B[:, [i]] <= B).all(axis=0)

            if not L.any():

                break

        E= L & L.T

        S= L & ~E

        return cols,L,E,S

    

    def preorder_pairs(cols,L):

        L=L.copy()

        np.fill_diagonal(L, False)

        return [(cols[i],cols[j]) for i,j in zip(*np.nonzero(L))]

    

    def hasse_matrix(L):

        """Transitive reduction of a strict partial order (a DAG)."""

        Lf = L.astype(np.float32)

        two_step = (Lf @ Lf) > 0                 # i < m < j for some m

        return L & ~two_step

    

    cols, L, E, S = order_matrix(attrs_df,order=['low','medium','high'])   # E = L & L.T, includes diagonal

    H = hasse_matrix(S)

    

    def closure(H):

        C = H.copy()

        while True:

            Cf = C.astype(np.float32)

              = C | ((Cf @ Cf) > 0)      # add paths of length 2 between existing relations

            if (  == C).all():

                return C

            C =  

    C = closure(H)                     # strict order, rebuilt from H

    Cf = C.astype(np.float32)

    Ef = E.astype(np.float32)

    # a < b and b ~ c  =>  a < c ;  a ~ b and b < c  =>  a < c

    full = C | ((Cf @ Ef) > 0) | ((Ef @ Cf) > 0)

    full |= E                          # add the ties themselves

    np.fill_diagonal(full, False)

    partial_order_pairs = [(cols[i], cols[j]) for i, j in zip(*np.nonzero(full))]

    

    # Define the subsets of dimensions of our tensor which will be used to form the default partitions

    def powerset(n):

        s = range(n)

        return list(chain.from_iterable(combinations(s, r) for r in range(n + 1)))

    

    no_dimensions=len(dim_cols)

    dimensions_subsets=powerset(no_dimensions)

    dimensions_subsets.remove(())

    

    # AFTER RECEIVING THE TABLE, WE DISCOVER FUNCTIONAL DEPENDENCIES BETWEEN ATTRIBUTES AND DIMENSIONS USING TANE METHOD OF DISCOVERING FUNCITONAL DEPENDENCIES

    def Discover_dependencies():

        # First check if an attribute is constant, then if it's determined by one dimensions, then two dimensions, etc.

        # This process follows the TANE algorithm

        """

        For each column in `attrs`, find the minimal subsets of `dims` columns that

        functionally determine it.

        dims, attrs : DataFrames (or anything pd.DataFrame accepts, e.g. a dict of

                    lists). Must have the same number of rows; column counts are

                    independent. Column names must be unique across each frame.

        Returns {attr: [tuple_of_dim_names, ...]} listing every minimal determinant,

        where

        - [()]  means the attr is constant (determined by the empty set),

        - None  means even all of `dims` together don't determine it.

        """

        #dims, attrs = pd.DataFrame(dims), pd.DataFrame(attrs)

        if len(dims_df) != len(attrs_df):

            raise ValueError("dims and attrs must have the same number of rows")

    

        dim_names = dim_cols.copy()

        #dim_names.remove("AppointmentID")

        attrs_names=attr_cols

        # Factorize every column to int codes (works for any hashable dtype;

        # use_na_sentinel=False makes NaN/None an ordinary value, not "missing")

        def codes(s):

            return pd.factorize(s, use_na_sentinel=False)[0].astype(np.int64)

        dcodes = {c: codes(dims_df[c].map(tuple) if c in list_cols else dims_df[c]) for c in dim_names} # Deals with list inputs 

        acodes = {c: codes(attrs_df[c]) for c in attrs_names}

    

        def combine(a, b):

    

            """Merge two code arrays into one (group ids, number of groups)."""

            nb = int(b.max()) + 1 if len(b) else 1

            merged, uniques = pd.factorize(a * nb + b)   # stays <= n * nb: no overflow

            return merged.astype(np.int64), len(uniques)

    

        # cache: tuple of dim names -> (group ids, number of groups)

        cache = {}

    

        def groups(X):

            if X not in cache:

                if len(X) == 1:

                    c = dcodes[X[0]]

                    cache[X] = (c, int(c.max()) + 1 if len(c) else 0)

                else:

                    cache[X] = combine(groups(X[:-1])[0], dcodes[X[-1]])

            return cache[X]

    

        def determines(X, y_codes):

            gX, nX = groups(X)

            return combine(gX, y_codes)[1] == nX   # same count with y added => X -> y

        dependencies = {}

    

        for y, ycodes in acodes.items():

            # Constant column: determined by the empty set

            if len(ycodes) == 0 or ycodes.max() == 0:

                dependencies[y] = [()]

                continue

            # Top-level prune: if all dims together fail, no subset can succeed

            if not determines(tuple(dim_names), ycodes):

                dependencies[y] = None

                continue

            # Bottom-up: smallest subsets first, skipping supersets of any success

            found = []

            for k in range(1, 3): # Previously was 'len(dim_names) + 1' instead of 3 - but this caused found too many false dependencies

                for X in combinations(dim_names, k):

                    Xs = set(X)

                    if any(set(f) <= Xs for f in found):

                        continue

                    if determines(X, ycodes):

                        found.append(X)

            dependencies[y] = found

        return dependencies     # Global dictionary

    dependencies=Discover_dependencies()

    #  : dependency rules for the pair checks.
    # Key dimensions (a different value on every row, e.g. 'index') trivially determine every
    # attribute, so they are ignored when deciding whether two columns share a determinant.
    key_dims = {d for d in dim_cols if df[d].map(lambda x: tuple(x) if isinstance(x, list) else x).nunique() == len(df)}

    def single_determinants(attr):
        """The single dimensions (other than keys) that on their own determine attr."""
        deps = dependencies.get(attr)
        if deps is None:
            return set()
        return {X[0] for X in deps if len(X) == 1 and X[0] not in key_dims}

    def skip_attr_pair(attr1, attr2):
        """Skip two attributes if both are constant or one dimension determines both."""
        if dependencies.get(attr1) == [()] and dependencies.get(attr2) == [()]:
            return True
        return bool(single_determinants(attr1) & single_determinants(attr2))

    def skip_dim_attr_pair(dim, attr):
        """Skip a dimension/attribute pair if the attribute depends on that dimension alone."""
        return dim in key_dims or dim in single_determinants(attr)   # a key determines everything

    #print("dependencies:",dependencies)

    initial_cut_off=0.99

    

    def Discover_initial_vars():

        # We need to check for each valid combination of attributes whether a constraint holds.

        # Only makes sense to check attributes which have don't have the same dependencies.

    

        # We can split what we need to check by the scale type of the attributes. For nominal, we just need to check valid comibinations

        # (e.g. room type vs room requirement). For ordinal, we also need ot look at whether one is always = or <= another. For intervals,

        # we need to check limits when we add two together.

    

        # All inclusive case (including nominal) - check valid combinations:

    

        candidate_attr_pairs=[]

        candidate_attr_pairs_ordinal=[]

        for index1 in range (0,len(attr_cols)):

            attr1=attr_cols[index1]

            for index2 in range(index1+1,len(attr_cols)):

                attr2=attr_cols[index2]

                if skip_attr_pair(attr1, attr2):   # CHANGED: was "identical non-empty dependency lists"

                    continue

                #if attr_scale_types[attr1]!=attr_scale_types[attr2]:

                # continue

                if attr_scale_types[attr1]!="nominal" and attr_scale_types[attr2]!="nominal":

                    candidate_attr_pairs_ordinal.append((attr1,attr2))

            # if attr_scale_types[attr1]=="nominal" and attr_scale_types[attr2]=="nominal":

                candidate_attr_pairs.append((attr1,attr2))

    

        initial_const_pairs=[]

        # Find how often each pair of constraints hodls

        def Determine_rarity(col1,col2):

            val_1_counts=df[col1].value_counts().to_dict()

            val_2_counts=df[col2].value_counts().to_dict()

            both_value_counts=df.groupby([col1,col2]).size().to_dict()

    

            def Find_ratio(val1,val2):

                val_1_fixed=(both_value_counts.get((val1,val2),0) * df[col2].nunique())/val_1_counts[val1]

                val_2_fixed=(both_value_counts.get((val1,val2),0) * df[col1].nunique())/val_2_counts[val2]

                return max(val_1_fixed,val_2_fixed)

    

            return Find_ratio

    

        reject_pairs=[]

        reject_cut_off=0.01

        for (attr1,attr2) in candidate_attr_pairs:

            Find_ratio=Determine_rarity(attr1,attr2)

            for val1,val2 in product(df[attr1].unique(),df[attr2].unique()):

                ratio=Find_ratio(val1,val2)

                if ratio<reject_cut_off:

                    reject_pairs.append((attr1,attr2,val1,val2,ratio))

    

        initial_const_pairs_ordinal=[]

        for (attr1, attr2) in candidate_attr_pairs_ordinal:

            positive=0

            negative=0

            total=0

            equals=0

            for i in range (0,len(attrs_df)):

                if attrs_df[attr1][i]<=attrs_df[attr2][i]:

                    positive+=1

                if attrs_df[attr2][i]<=attrs_df[attr1][i]:

                    negative+=1

                if attrs_df[attr1][i]==attrs_df[attr2][i]:

                    equals+=1

                total+=1

            positive_rate= positive/total

            negative_rate=negative/total

            equals_rate=equals/total

            if equals/total>=initial_cut_off:

                initial_const_pairs_ordinal.append((attr1,attr2,"equality",equals_rate))

            elif positive_rate>=initial_cut_off and negative_rate<initial_cut_off:

                initial_const_pairs_ordinal.append((attr1,attr2,"leq",positive_rate))

            elif negative_rate>=initial_cut_off and positive_rate<initial_cut_off:

                initial_const_pairs_ordinal.append((attr2,attr1,"leq",negative_rate))

    

        # Interval and Ratio only: check whether variables plus attributes must lie in variable domain space

        cand_dim_attr_pairs=[]

    

        for attr in attr_scale_types:

            if attr_scale_types[attr]=="interval" or attr_scale_types[attr]=="ratio":

                for dim in dim_scale_types:

                    if skip_dim_attr_pair(dim, attr):   # FIXED: the old 'break' never skipped anything
                        continue

                    if dim_scale_types[dim]=="interval" or dim_scale_types[dim]=="ratio":   # Or should they have the same scale type?

                        cand_dim_attr_pairs.append((dim,attr))

        dim_attr_pairs=[]

        for (dim,attr) in cand_dim_attr_pairs:

            positive=0

            total=0

            for idx,row in df.iterrows():

                total+=1

                positive+=1

                for k in range (1,1+math.floor(row.loc[attr]/attr_scale_intervals[attr])):

                    if row.loc[dim]+k*attr_scale_intervals[attr] not in dim_values[dim]:

                        positive-=1

                        break

            ratio=positive/total

            if ratio>=initial_cut_off:

                dim_attr_pairs.append((dim,attr,ratio))

        return reject_pairs,initial_const_pairs_ordinal,dim_attr_pairs

    

    Initial_constraint_pairs,Initial_constraint_pairs_ordinal,Initial_dim_attr_pairs=Discover_initial_vars()

     _initial_constraint_pairs_ordinal=(Initial_constraint_pairs_ordinal.copy())

    

    def State_initial_consts():

        for constraint in Initial_constraint_pairs:

            attr1,attr2,val1,val2,ratio=constraint

            percent=ratio*100

            #print(attr1, "equals", val1, "and",attr2, "equals",val2, "is an invalid combination. Rarity rating: ",ratio)

        for constraint in  _initial_constraint_pairs_ordinal:

            attr1,attr2,operation,rate=constraint

            percent=rate*100

            if operation=="equality":

                print(attr1, "is equal to", attr2, percent, "% of the time")

            if operation == "leq":

                print(attr1, "is less than or equal to", attr2, percent, "% of the time")

        for constraint in Initial_dim_attr_pairs:

            dim,attr,ratio=constraint

            print("For each appointment, the interval [",dim,",",dim,"+",attr,"] must never be outside the domain of ",dim)

    

    # IF NOT PROVIDED BY USER, ALSO DISCOVER THE SCALE TYPE OF ATTRIBUTE?

    

    def Discover_scale_types():

        return scale_types      # Global dictionary

    

    # NEXT, DISCOVER CONSTRAINTS ON INDIVIDUAL ASSIGNMENTS SO WE CAN AVOID EVEN HAVING TO DEFINE CERTAIN VARIABLES

    # BUILD TENSORS (NOT SURE IF THIS IS BETTER THOUGHT OF AS A CONCEPTUAL STEP...). Probably shouldn't include appointment IDs in the tensor

    # DECIDE WHICH PARTITIONS OF THE TENSOR WE WANT TO SEARCH OVER. FOR EACH PARTITION, DECIDE WHAT EXPRESSIONS AND BOUNDS WE WANT TO CHECK

    initial_partitions=powerset(no_dimensions)

    

    count_index=dims.index("count")   #  : position of 'count' among the dimensions

    def Choose_partitions():

        initial_partitions.remove(())

        partitions=[]

        for partition in initial_partitions:

            if (key_index in partition and len(partition)>1) or len(partition)>=5:

                continue

            #  : every constraint must fix 'count' (i.e. hold within each training solution separately).
            # The one exception is 'index' alone, which fixes a single cell and so already lies within one solution.
            if count_index not in partition and partition != (key_index,):

                continue

            partitions.append(partition)

        return partitions

    partitions=Choose_partitions()

    

    def build_expression(attr):

        def attr_exp(row):

            return row[attr]

        attr_exp.__name__=f"exp_{attr}"

        attr_exp.__qualname__=f"exp_{attr}"

        return attr_exp

    

    def Choose_expressions(partition):

        expressions={'just_var':just_var}

        # CHANGE BELOW IF WANT TO ONLY DEFINE FOR SPECIFIC ATTRIBUTES DEPENDENT ON DIMENSIONS:

    

        for attr in attrs:

            if attr_scale_types[attr]=="interval" or attr_scale_types[attr]=="ratio":

                expressions[attr]=build_expression(attr)

        return expressions

    

    SUM_VALUES = set(pd.unique(df["value"])) <= {0, 1}  # Checks whether problem involves binary decision variables. This changes the structure slightly: in binary case, we want to assign just assign 1 to each element of the tensor which corresponds to a row in the input, 0 otherwise. 
    # In other cases, we may be provided the value of the assignement variable as a column 'value' - e.g sudoku. 

    def just_var(row):   # For when we want to just sum over the assignment of a single chocie. In binary case, each row should be assigned 1 whenever it appears as a value; otherwise a row should just be assigned 1 when it appears. 

        if SUM_VALUES:

            return row.get("value", 1)

        return 1

    

    def expression_description(key):

        if key==0:

            return ""

        else:

            string=key+" of"

            return string

    

    def base_fn(x,dims):

        sum=0

        for i in x:

            sum+=i

        return sum

    

    #def bound_on_fixed_dim

    def zero(x,dims):

        return 0

    

    def one(x,dims):

        return 1

    

    def attr_bound(attr):   # Finds the value of an attr for a fixed group

        def attr_by_fixed_dims(values,dims_input):

                dims_list=[]

                for numerical_dim in dims_input:

                    dims_list.append(dims[numerical_dim])

                frame=frame_for(dims_list)  # If a list column is fixed, need to look up in the exploded table. Otherwose, look up from the full table

                mask=(frame[dims_list]==values).all(axis=1) # Collect the rows mathcing on every fixed dimension

                if not mask.any() and "count" in dims_list: # If no row matches, check if it matches for every single row in training data (i.e. on column 'count')

                    mask=frame["count"]==values[dims_list.index("count")]

                if not mask.any():

                    return np.nan    # no rows to read the bound from: comparison fails

                return frame.loc[mask,attr].iloc[0]    # Should all be the same

        attr_by_fixed_dims.__name__=f"attr_by_fixed_dims_{attr}"

        attr_by_fixed_dims.__qualname__=f"attr_by_fixed_dims_{attr}"

        return attr_by_fixed_dims

    attr_bound_dict={}

    

    for attr in attrs:

        attr_bound_dict['zeros']=zero

        attr_bound_dict['ones']=one

        attr_bound_dict['base_fn']=base_fn

        attr_bound_dict[attr]=attr_bound(attr)

    

    def Choose_bounds(partition, expression, relevant_attrs, key):

        bounds = [
            ("zeros", zero),
            ("ones", one)
        ]

        if key_index in partition:
            return bounds

        for attr in relevant_attrs:

            if attr_scale_types[attr] == "nominal" or attr_scale_types[attr]=="ordinal":
                continue

            # (not an attribute). Any non-nominal attribute (ordinal, interval, ratio) can bound a sum.
            if (
                attr != key
                and attr_scale_types[attr] in ("ordinal", "interval", "ratio")
            ):
                bounds.append((attr, attr_bound_dict[attr]))

        return bounds

    

    def bound_description(bound):

    

        if bound==base_fn:

            return "the sum over the fixed dimensions"

        if bound==zero:

            return "0"

        if bound==one:

            return "1"

        for attr in attrs:

            if bound==attr_bound_dict[attr]:

                return attr

    

    # DETERMINE DEPENDENCIES BETWEEN PARTITIONS, EXPRESSIONS, AND BOUNDS SO THAT WE CAN FILTER OUT CONSTRAINTS IMPLIED BY TRIVIAL ENTAILMENT

    # ITERATE OVER EACH PARTITION, EXPRESSION, AND BOUND IN REDUCING ORDER OF GENERALITY. IF IMPLIED BY ALREADY DISCOVERED BOUND, DON'T SEARCH.

    # RETURN EXAMPLES ACROSS THE TENSORS WHICH SATISFY THESE CONSTRAINTS OVER A CERTAIN FRACTION OF THE TIME

    

    def all_groups(frame, fixed_dims):
        """

        """
        def labels(sub, dim):
            if dim == "value":
                return range(int(sub["value_lb"].min()), int(sub["value_ub"].max()) + 1)
            return sorted(sub[dim].unique())

        other = [d for d in fixed_dims if d != "count"]
        if "count" in fixed_dims:
            keys = []
            for c, sub in frame.groupby("count"):
                for combo in product(*(labels(sub, d) for d in other)):
                    full = dict(zip(other, combo)); full["count"] = c
                    keys.append(tuple(full[d] for d in fixed_dims))
            return keys
        return list(product(*(labels(frame, d) for d in fixed_dims)))

    def sum_over_free_dims_no_tensor(partition,expression,bound,include_empty=False):



        fixed_dims=[]

        for element in partition:

            fixed_dims.append(dim_cols[element])



        frame=frame_for(fixed_dims)  

        row_vals=pd.Series([expression(row) for _, row in frame.iterrows()], index=frame.index)

        pd_sums=row_vals.groupby(

            [frame[c] for c in fixed_dims], sort=False, dropna=False

        ).sum()

        if include_empty:  
            full_index = all_groups(frame, fixed_dims)
            if len(fixed_dims) == 1:
                pd_sums = pd_sums.reindex([k[0] for k in full_index], fill_value=0)
            else:
                pd_sums = pd_sums.reindex(pd.MultiIndex.from_tuples(full_index, names=fixed_dims), fill_value=0)

        sums=pd_sums.tolist()

    

        if len(fixed_dims) == 1:

            keys= [(k,) for k in pd_sums.index]

        else:

            keys=list(pd_sums.index)

        bounds=[bound(k,partition) for k in keys]

        c = Counter(sums)

        xs = sorted(c)

        ys= [c[x] for x in xs]

        #print("PARTITION,EXPRESSION,BOUND:",partition,expression,bound)

        #for i in range(0,len(xs)):

        # print(xs[i],ys[i])

        return sums, bounds

    

    def count_agree_except(fixed_dims, dim_to_exclude):

        fixed_dims = list(fixed_dims)

        if dim_to_exclude in fixed_dims:

            raise ValueError("dim_to_exclude must not be in fixed_dims")

        frame = frame_for(fixed_dims)   #Exploded copy if a list column is fixed (otherwise df itself)

        ones = pd.Series(1, index=frame.index)

        # rows agreeing with this row on every column in fixed_dims (includes the row itself)

        n_fixed = ones.groupby([frame[c] for c in fixed_dims], dropna=False).transform("sum")



        # rows agreeing on fixed_dims and also on dim_to_exclude

        n_both = ones.groupby([frame[c] for c in fixed_dims + [dim_to_exclude]], dropna=False).transform("sum")

        result=(n_fixed-n_both).where(n_fixed!=1,-1)

        return result.to_list()

    

    def count_in_window(fixed_dims, window_col: str, window_attr: str) -> list:

        """

        For each row i, count the rows j that

        - agree with row i on every column in fixed_dims, and

        - satisfy A[col1][i] <= A[col1][j] <= A[col1][i] + A[col2][i].

    

        Row i is counted in its own total when col2[i] >= 0. If col2[i] < 0 the

        interval is empty, so the count is 0.

        Runs in O(n log n) rather than O(n^2).

        """

        fixed_dims = list(fixed_dims)

        n = len(df)

        x = df[window_col].to_numpy()

        w = df[window_attr].to_numpy()

    

        # Integer id for each row's combination of fixed_dims values

        group_ids = df.groupby(fixed_dims, sort=False, dropna=False).ngroup().to_numpy()

    

        # Split row positions by group

        order = np.argsort(group_ids, kind="stable")

        boundaries = np.flatnonzero(np.diff(group_ids[order])) + 1

        result = np.zeros(n, dtype=np.int64)

    

        for pos in np.split(order, boundaries):

            vals = np.sort(x[pos])

            lo = np.searchsorted(vals, x[pos], side="left")             # first value >= a

            hi = np.searchsorted(vals, x[pos] + w[pos], side="left")   # first value >= a+b

            window_count=np.maximum((hi-lo)-1,0)

            non_trivial=(len(vals)-lo)>=2

            result[pos] = np.where(non_trivial,window_count,-1)

        return result.tolist()

    

    def Check_constraint(partition,expression=lambda x:x,bound=lambda x:5*x,sign="leq"):

 
        sums,bounds=sum_over_free_dims_no_tensor(partition,expression,bound,include_empty=(sign=="geq"))

        positive=0

        total=0

        for i in range(0,len(sums)):

            if sums[i]>0 or sign=="geq":  
                total+=1

                if sign=="leq":

                    if sums[i]<=bounds[i]:

                        positive+=1

                if sign=="geq" :

                    if sums[i]>=bounds[i]:

                        positive+=1

        if total>=1:

            success_rate=positive/total

        else:

            success_rate=0   # Could change to None

        return success_rate

    
    

    # WHEN PRESENTING TO THE USER, IF THEY REJECT A CERTAIN CONSTRAINT, RETURN WEAKER CONSTRAINTS NOT PREVIOUSLY SEARCHED FOR.

    # NOW LOOK FOR NUMERICAL RATHER THAN SYMBOLIC BOUNDS. THIS SHOULD INVOLVE LOOKING AT THE DISTRIBUTION OF POINTS FOR EACH CANDIDATE SUM

    # AND DECIDING WHETHER THERE IS REASON TO BELEIVE THERE IS A GENIUNE BOUND ON THE SUM OR WHETHER THE POINTS ARE 'NATURALLY' TRAILING OFF.

    dimension_labels={}

    expression_labels={}

    bound_labels={}

    

    def State_constraint(constraint):

        (partition,key,expression,bound,success_rate,attr,sign)=constraint

        columns=""

        for i in partition:

            columns+=(dim_cols[i]+", ")

        columns+=","

        percentage=round(100*success_rate,1)

        if sign=="leq":

            print("For each fixed assignment of", columns,"the sum over",expression_description(key), "all variables with this assignment is less than or equal" \

            " to", bound_description(bound), percentage,"% of the time")

        if sign=="geq":

            print("For each fixed assignment of", columns,"the sum over",expression_description(key), "all variables with this assignment is greater than or equal" \

            " to", bound_description(bound), percentage,"% of the time")

    def determine_trivial_entailment(constraint):

        # Need to see if there is a constraint which is stronger in the partial orders of partitions, expressions, and constraints

        (partition,key,expression,bound,attr,sign)=constraint

    

        if key==attr:

            return "entailed"

        if sign=="leq":

            for other_constraint in constraints:

                (other_partition, other_key,other_expression,other_bound,other_success_rate,other_attr,other_sign)=other_constraint

                if other_sign=="geq":

                    continue

                if set(other_partition).issubset(partition) and other_key=="just_var" and other_attr=="ones":    # I.e. each fixing yeilds only one element so anything interesting should be picked up in initial constraint search

                    return "entailed"

                if set(other_partition).issubset(partition) and ((key,other_key) in partial_order_pairs or other_key==key) and ((other_attr,attr) in partial_order_pairs or other_attr==attr):

                    return "entailed"

        if sign=="geq":

            for other_constraint in constraints:

                (other_partition, other_key,other_expression,other_bound,other_success_rate,other_attr,other_sign)=other_constraint

                if other_sign=="leq":

                    continue

                if set(other_partition).issubset(partition) and ((key,other_key) in partial_order_pairs or other_key==key) and ((other_attr,attr) in partial_order_pairs or other_attr==attr):

                    #print("REMOVE:",other_constraint)

                    #print(len(constraints))

                    constraints.remove(other_constraint)

                    #print(len(constraints))      

    

    constraints=[]

    interval_constraints=[]

    exclusion_constraints=[]

    cut_off=0.99

    interval_cut_off=0.99

    exclusion_cut_off=0.99

    

    for partition in partitions:

        fixed_dims=[]

        for element in partition:

            fixed_dims.append(dim_cols[element])

    

        set_fixed_dims=set(fixed_dims)

    

        free_dims=[dim for dim in dim_cols if dim not in set_fixed_dims]

    

        cand_attrs=[]

        cand_dims=[]

        for attr in attr_scale_types:

            if attr_scale_types[attr]=="interval" or attr_scale_types[attr]=="ratio":

                cand_attrs.append(attr)

    

        for dim in dim_scale_types:

            if dim in free_dims:

                if dim_scale_types[dim]=="interval" or dim_scale_types[dim]=="ratio":

                    cand_dims.append(dim)

    

    

        for dim in cand_dims:

    

            for attr in cand_attrs:

                entailed=False

                for constraint in interval_constraints:

    

                    if set(constraint[0]).issubset(fixed_dims) and dim==constraint[1] and attr==constraint[2]:

                        entailed=True

    

                if not entailed:

                    sum_values=count_in_window(fixed_dims,dim,attr)

                    pos=0

                    total=0

    

                    for val in sum_values:

                        if val==-1:

                            continue

                        total+=1

                        if val==0:

                            pos+=1

                    if total==0:

                        continue

                    if pos/total>=interval_cut_off:

                        percent=100*pos/total

                        interval_constraints.append((fixed_dims,dim,attr,percent))

    

        candidate_constraints2=[]

        for dim in free_dims:

            if dim in list_cols:   # "At most one group per fixing" isn't defined when a row has several groups, so skip
                continue

            entailed=False

            for constraint in exclusion_constraints:

                if set(constraint[0]).issubset (fixed_dims) and constraint[1]==dim:

                    entailed=True

                    #(constraint,fixed_dims,dim,"exclusion entailed")

            if not entailed:

                 _sum_values=count_agree_except(fixed_dims,dim)

                pos=0

                total=0

                for val in  _sum_values:

                    if val==-1:

                        continue

                    total+=1

                    if val==0:

                        pos+=1

                if total==0:

                    continue

                if pos/total>=exclusion_cut_off:

                    percent=100*pos/total

                    exclusion_constraints.append((fixed_dims,dim,percent))

        relevant_attrs=[]

    

        for attribute in dependencies:

            if dependencies[attribute] is not None:

                for dimensions in dependencies[attribute]:

                    dep_dims=tuple(dims.index(dimension) for dimension in dimensions)

                    if set(dep_dims).issubset(partition) and attribute not in relevant_attrs:

                        relevant_attrs.append(attribute)

        expressions=Choose_expressions(partition)

        #print("partition, expressions:",partition,expressions)

        for key in expressions:

            expression=expressions[key]

            bounds=Choose_bounds(partition,expression,relevant_attrs,key)

            #print("BOUNDS:",bounds)

            for attr,bound in bounds:
                #print("test")

                signs=["leq","geq"]

                for sign in signs:


                    if sign=="geq" and bound==zero:

                        continue

                    constraint_so_far=(partition,key,expression,bound,attr,sign)

                    #print(constraint_so_far)

                    check=determine_trivial_entailment(constraint_so_far) if sign=="leq" else None

                    if check=="entailed":

                        continue

                    success_rate=Check_constraint(partition,expression,bound,sign)        

                    if success_rate>=cut_off and sign=="leq":

                        constraint=(partition,key,expression,bound,success_rate,attr,sign)

                         _initial_constraint_pairs_ordinal = [
                            pair
                            for pair in  _initial_constraint_pairs_ordinal
                            if not (key == pair[0] and attr == pair[1])
                        ]

                        constraints.append(constraint)

                    if success_rate>=cut_off and sign=="geq":

                        constraint=(partition,key,expression,bound,success_rate,attr,sign)

                        determine_trivial_entailment((partition,key,expression,bound,attr,sign))

                        constraints.append(constraint)

    #  : find (dimension label, value) combinations that never occur although they would be expected
    def Discover_value_pairs():
        if not VALUE_PAIRS:
            return []
        sizes = [len(inst.training_data[list(inst.training_data)[0]][:training_size]) for inst in train_instances]
        instance_of_count = np.repeat(np.arange(len(sizes)), sizes)        # 'count' -> training instance
        check_dims = VALUE_PAIR_DIMS if VALUE_PAIR_DIMS is not None else grid_cols + partition_keys
        found = []
        for d in check_dims:
            frame = frame_for([d])[["count", d, "value"]].copy()           # list-valued labels: one row per label
            frame["_inst"] = instance_of_count[frame["count"].to_numpy()]
            plain = df[["count", "value"]].copy()
            plain["_inst"] = instance_of_count[plain["count"].to_numpy()]
            share = plain.groupby("_inst")["value"].value_counts(normalize=True)   # how common each value is, per instance
            n_label = frame.groupby(["_inst", d]).size()                   # rows with this label, per instance
            n_pair = frame.groupby(["_inst", d, "value"]).size()           # rows with this label and value
            labels_per_inst = [set(n_label.loc[k].index) if k in n_label.index.get_level_values(0) else set()
                               for k in range(len(sizes))]
            common_labels = set.intersection(*labels_per_inst)             # label must exist in every training instance
            if frame.groupby(d)["value"].nunique().max() <= 1:            # value depends on d alone: skip
                continue
            for L in sorted(common_labels):
                for v in sorted(pd.unique(plain["value"])):
                    observed = expected = 0.0
                    for k in range(len(sizes)):
                        observed += n_pair.get((k, L, v), 0)
                        expected += n_label.get((k, L), 0) * share.get((k, v), 0.0)
                    if expected >= VALUE_PAIR_MIN_EXPECTED and observed <= VALUE_PAIR_CUT_OFF * expected:
                        found.append((d, L, v, int(observed), round(expected, 1)))
        return found

    Value_pairs = Discover_value_pairs()

    State_initial_consts()
    for (d, L, v, observed, expected) in Value_pairs:
        print("Cells with", d, "=", L, "never take value", v,
              f"(observed {observed} times, {expected} expected)")

    

    for constraint in constraints:

        State_constraint(constraint)

    

    for (fixed_dims,dim,attr,percent) in interval_constraints:

        print("For each fixed",fixed_dims,percent,"% of the time, there are no appts whose",dim,"has value between the value of", dim, "" \

        "at the appointment and the value of",dim,"plus the value of",attr)

    

    for (fixed_dims,dim,percent) in exclusion_constraints:

        print("For each fixed",fixed_dims,percent,"% of the time, there is at most one",dim)

    # The above covers the search for symbolic constraints. Next step is to assume we have some columns missing and derive

    # numerical bounds on sums over expressions where we suspect there should be a bound

    script_runtime=time.perf_counter()-start

    print("Script Runtime:",script_runtime," seconds")

    learned=Initial_constraint_pairs, _initial_constraint_pairs_ordinal,Initial_dim_attr_pairs,constraints,interval_constraints,exclusion_constraints,dims,SUM_VALUES,Value_pairs
    return learned

from cpmpy import *
from cpmpy import Model
from collections import defaultdict


def my_ground(learned,instance):

    Initial_constraint_pairs, _initial_constraint_pairs_ordinal,Initial_dim_attr_pairs,constraints,interval_constraints,exclusion_constraints,dims,SUM_VALUES,Value_pairs=learned
    name = list(instance.cp_vars)[0]
    X = instance.cp_vars[name]
    m=Model()

    # What each cell of THIS instance looks like as a row of the training table (except count/value):
    # its grid position (col1..colD) and the groups it belongs to in each partition type.
    cells = list(np.ndindex(X.shape))
    grid_dims = [d for d in dims if d.startswith("col") and d[3:].isdigit()]
    memberships = partition_memberships(instance, name)          # {partition_key: {cell: [group, ...]}}

    def cell_labels(cell, dim):
        """All labels a cell has in a dimension (a list, since a cell can be in several groups)."""
        if dim in grid_dims:
            return [cell[grid_dims.index(dim)]]
        return memberships.get(dim, {}).get(cell, [])          # partition dimension

    lb = int(instance.var_lbs[name].min())
    ub = int(instance.var_ubs[name].max())
    value_domain = range(lb, ub + 1)

    added_constraints = []

    for (partition, key, expression_fn, bound_fn, success_rate, attr, sign) in constraints:

        fixed = [dims[i] for i in partition]

        # 'index' fixes a single cell: only bounds one variable, already implied by its domain
        if "index" in fixed:
            continue

        if sign == "geq" and "count" not in fixed:
            continue

        attr_expression = key != "just_var"
        if attr_expression and key not in instance.constants:
            raise NotImplementedError(f"No per-cell values for attribute expression '{key}' in this instance")

        # 'count' fixes one training example; the grounded model describes one solution, so it is always fixed
        cell_dims = [d for d in fixed if d not in ("count", "value")]
        if any(d not in grid_dims and d not in memberships for d in cell_dims):
            continue                                            # a dimension this instance doesn't have

        value_fixed = "value" in fixed

        # In count mode, a sum with value not fixed counts cells: a constant, not a constraint on X
        if not SUM_VALUES and not value_fixed:
            continue

        # Group the cells by their labels in the fixed dimensions (a cell in several groups joins each)
        groups = defaultdict(list)
        for cell in cells:
            for labels in product(*(cell_labels(cell, d) for d in cell_dims)):
                groups[labels].append(cell)

        rhs = instance.constants[attr] if attr in instance.constants else bound_fn(None, partition)

        if attr_expression and not value_fixed:
            continue

        coefficient = expression_fn({}) if not attr_expression else None   # 1 for just_var

        rule = []                                       #  : all groundings of this learned rule

        for selected_cells in groups.values():
            for k in (value_domain if value_fixed else [None]):

                if attr_expression:                            
                    terms = [instance.constants[key] * (X[c] == k) for c in selected_cells]
                elif k is None:                                 # sum of values
                    terms = [coefficient * X[c] for c in selected_cells]
                elif SUM_VALUES:                                # sum of values equal to k
                    terms = [coefficient * k * (X[c] == k) for c in selected_cells]
                else:                                           # number of cells with value k
                    terms = [coefficient * (X[c] == k) for c in selected_cells]

                if sign == "leq":
                    rule.append(sum(terms) <= rhs)
                else:
                    rule.append(sum(terms) >= rhs)

        if rule:
            added_constraints.append(rule)              #  : one group per learned rule

    for rule in added_constraints:                      #  : one model entry per learned rule
        m += rule                                       # (constraint-level scores count rules this way)

    # Invalid attribute pairs (attr1 = val1 together with attr2 = val2). FIXED: the pairs are
    # 5-tuples (attr1, attr2, val1, val2, ratio) and the per-cell feature table F was never
    # defined. A pair can only constrain X when both attributes have a value per cell (grid or
    # partition labels); instance constants have one value for the whole instance, so such pairs
    # are skipped. In the binary case the cells carrying both values are set to 0.
    def per_cell(f):
        return f in grid_dims or f in memberships
    rule_cells = set()
    for (attr1, attr2, val1, val2, _ratio) in Initial_constraint_pairs:
        if SUM_VALUES and per_cell(attr1) and per_cell(attr2):
            rule_cells.update(c for c in cells
                              if val1 in cell_labels(c, attr1) and val2 in cell_labels(c, attr2))
    if rule_cells:
        m += [[X[c] == 0 for c in sorted(rule_cells)]]

    #  : invalid (label, value) combinations: cells with that label never take that value
    for (d, L, v, _observed, _expected) in Value_pairs:
        if d not in grid_dims and d not in memberships:
            continue                                            # dimension this instance doesn't have
        if not lb <= v <= ub:
            continue                                            # value outside this instance's domain
        rule = [X[c] != v for c in cells if L in cell_labels(c, d)]
        if rule:
            m += [rule]                                         # one model entry per learned rule

    return m
