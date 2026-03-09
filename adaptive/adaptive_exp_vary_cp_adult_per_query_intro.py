import concurrent.futures
import csv
import math
import os
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter

import plot
import utility_metric
import utility_metric as UM
import generate_query as GenQuery
#import query_gen_ng as GenQueryNG
import random
import HDG
import felip
import dpae_on_felip
import parameter_setting as para
import datetime
from generate_query import AttrType
from frequency_oracle import FOProtocol
from baseline.baseline_HDG import BaselineHDG
from baseline.baseline_TDG import BaselineTDG
from ng.hbs import HBS
from ng.privmdc import PrivMDC
from adahdp import ADAHDP
import warnings
from random import shuffle
import time
from multiprocessing import Lock
from privNUD.privnud import PrivNud
import file_helper as fh
import copy
from ng.workload_generator.wl_gen import WorkloadDist
import matplotlib.pyplot as plt
from training import AlphaPredictor
import seaborn as sns

warnings.filterwarnings("ignore")
kFELIP = "FELIP"
kFELIP_default = "HDG_default"
kFELIP_default_not_consistent = "HDG_default_not_consistent"
kTDG_not_consistent = "TDG_default_not_consistent"
kB_HDG = "HDG"
kB_TDG = "TDG"
kPrivMDC = "PrivMDC"
kDP_flat = "DP-flat"
kAllLDP = "LDP-only"
kDPAE = "DPAE"
kHBS = "HBS"
kPrivNud = "PrivNUD"
kAdaHDP_flat = "AdaHDP-flat"  # felip based
kAdaHDP_general = "Adaptive"  # felip based
kDP_geometric = "DP-geometric"
kAdaHDP_geometric = "AdaHDP-geometric"
ADD_NUM_BASELINE = False
# DATA_TYPE = "mixed"
DATA_TYPE = "num"

kAdaHDP_general_10 = "Adaptive cp=0.1Q"
kAdaHDP_general_20 = "Adaptive cp=0.2Q"
kAdaHDP_general_30 = "Adaptive cp=0.3Q"
kAdaHDP_general_40 = "Adaptive cp=0.4Q"
kAdaHDP_general_50 = "Adaptive cp=0.5Q"
kAdaHDP_general_60 = "Adaptive cp=0.6Q"
kAdaHDP_general_70 = "Adaptive cp=0.7Q"
kAdaHDP_general_80 = "Adaptive cp=0.8Q"
kAdaHDP_general_90 = "Adaptive cp=0.9Q"

ATTRS = 12
USER_NUM = 32000
DATASET = "adult32k"
TXT_DATASET_PATH = "../test_dataset/adult32k.txt"

kTimeCount = False

kSelectivities = [0.75] * ATTRS

df_lock = Lock()

WORKLOAD = "X"    # E[X] = 120
EXPECTED_QNUM = {
    "A": 50,
    "B": 100,
    "C": 150,
    "D": 50,
    "E": 127,
    "F": 310,
    "G": 250
}

class ExpResult:
    def __init__(self, dp_maes, ldp_maes, hy_maes, exp_dataframe):
        self.dp_maes = dp_maes
        self.ldp_maes = ldp_maes
        self.hy_maes = hy_maes
        self.exp_dataframe = exp_dataframe

def setup_args(args=None):
    args.user_num = USER_NUM
    args.global_user_num = USER_NUM
    args.n_code = "1m"
    args.attr_num = ATTRS

    args.beta = 0.3
    args.epsilon = 0.1
    args.dimension_query_volume = 0.9
    args.rx = args.dimension_query_volume
    args.ry = args.dimension_query_volume
    args.query_dimension = 3
    args.selectivity = True
    args.split_ratio = 0.1
    args.bn_degree = 2
    args.dataset = DATASET
    args.data_type = DATA_TYPE
    args.smart_post = False
    args.kd = True
    args.consist = True
    args.optimize_udist = True
    args.dp_eps_ratio = 0.5
    dp_size = int(args.user_num * args.split_ratio)
    ldp_size = USER_NUM - dp_size
    um = UM.UtilityMetric(args=args)

    args.batch_size = 1

def load_dataset(txt_dataset_path=None):
    user_record = []
    domains_list = []
    read_domain = False
    read_attr_types = True
    attr_types_list = []
    with open(txt_dataset_path, "r") as fr:
        for line in fr:
            line = line.strip()
            line = line.split()
            if read_attr_types:
                attr_types_list_tmp = list(map(str, line))
                for t in attr_types_list_tmp:
                    if t == "c":
                        attr_types_list.append(AttrType.categorical)
                    elif t == "n":
                        attr_types_list.append(AttrType.numerical)
                    else:
                        raise Exception("load_dataset: Invalid attr type in the dataset file")
                read_attr_types = False
                read_domain = True
                continue
            if read_domain:
                domains_list = list(map(int, line))
                read_domain = False
            else:
                user_record.append(list(map(int, line)))

    sample_ids = np.random.choice(len(user_record), size=USER_NUM, replace=False)
    samples = [user_record[i] for i in sample_ids]
    return samples, domains_list, attr_types_list


def generate_phase_one_csv(user_record, args, r=0, force=True):
    phase_one_csv_path = './test_dataset/tmp/{}_ep{}_t{}_sr{}_d{}_dp_eps_r{}.csv'.format(DATASET, args.epsilon, DATA_TYPE,
                                                                        args.split_ratio, args.attr_num, args.dp_eps_ratio)
    if not os.path.exists(phase_one_csv_path) or force:
        with open(phase_one_csv_path, 'w', newline='') as file:
            writer = csv.writer(file)

            #decimal_a = 97
            #header = []
            #for i in range(args.attr_num):
            #    header.append(chr(decimal_a))
            #    decimal_a += 1
            header = [f'a{i}' for i in range(args.attr_num)]
            writer.writerow(header)
            for ur in user_record:
                writer.writerow(ur)
    return phase_one_csv_path


def sys_test(qnum, algo, repeat, user_record, domains_list, attr_type_list):
    phi = 0.03
    progress = 0
    #print("Executing {} {}".format(algo, epsilon))
    args = para.generate_args()  # define the parameters
    setup_args(args=args)  # setup the parameters


    def chunkIt(seq, num):
        avg = len(seq) / float(num)
        out = []
        last = 0.0

        while last < len(seq):
            out.append(seq[int(last):int(last + avg)])
            last += avg

        return out

    dp_mae_list = []
    ldp_mae_list = []
    hy_mae_list = []

    #exp_dataframe = pd.DataFrame()
    exp_log_list = []
    args.algorithm_name = algo
    ds_name = "invalid"

    error_repeat_dp = np.zeros(repeat)
    error_repeat_ldp = np.zeros(repeat)
    error_repeat_hybrid = np.zeros(repeat)

    for r in range(0, repeat):
        estimate_acc = 0
        queries_to_gen = qnum
        query_list = generate_workload(args, user_record, domains_list, attr_type_list, queries_to_gen)
        query_num = len(query_list.query_list)
        normal_query_list = copy.deepcopy(query_list)
        query_batches = []
        query_list_batches = []
        query_list_batches = chunkIt(query_list.query_list, args.batch_size)
        for z in range(args.batch_size):
            dp_query_list_b1 = copy.deepcopy(query_list)
            dp_query_list_b1.query_list = query_list_batches[z]
            dp_query_list_b1.real_answer_list = []
            query_batches.append(dp_query_list_b1)

        ldp_records = user_record
        args.user_num = USER_NUM
        args.dp_e1 = args.epsilon * args.dp_eps_ratio
        args.dp_e2 = args.epsilon * (1-args.dp_eps_ratio)


        if args.selectivity:
            args.rx = args.dimension_query_volume
            args.ry = args.dimension_query_volume
        else:
            args.phi_1 = 0.5
            args.phi_2 = 0.5

        if r == 0:
            args.log_g = False
        else:
            args.log_g = False

        if args.algorithm_name == kFELIP:
            aa = felip.FELIP(domain_list=domains_list,
                             attr_type_list=attr_type_list,
                             args=args, protocol=FOProtocol.ADAPTIVE,
                             alpha1=0.7, alpha2=phi, default=False)

        elif args.algorithm_name == kAllLDP:
            aa = felip.FELIP(domain_list=domains_list,
                             attr_type_list=attr_type_list,
                             args=args, protocol=FOProtocol.ADAPTIVE,
                             alpha1=0.7, alpha2=phi, default=False)

        elif args.algorithm_name in [kAdaHDP_flat, kAdaHDP_geometric] or kAdaHDP_general in args.algorithm_name:
            aa = ahahdp.ADAHDP(domain_list=domains_list,
                                               attr_type_list=attr_type_list,
                                               args=args, protocol=FOProtocol.ADAPTIVE,
                                               alpha1=0.7, alpha2=0.034, default=False)

            random_seed = 1
            random.seed(random_seed)
            np.random.seed(seed=random_seed)
            if args.split_ratio > 0:
                rn_array = np.random.choice(args.user_num-1, size=int(args.user_num * args.split_ratio), replace=False)
                phase_one_dataset = []
                phase_two_dataset = []
                for idx in range(args.user_num):
                    if idx in rn_array:
                        phase_one_dataset.append(user_record[idx])
                    else:
                        phase_two_dataset.append(user_record[idx])

                args.user_num = len(phase_two_dataset)
                ldp_records = phase_two_dataset

            ok = True
            while ok:

                def chunkIt(seq, num):
                    avg = len(seq) / float(num)
                    out = []
                    last = 0.0

                    while last < len(seq):
                        out.append(seq[int(last):int(last + avg)])
                        last += avg

                    return out

                user_batches = []
                user_batches = chunkIt(phase_one_dataset, args.batch_size)

                for z in range(args.batch_size):
                    query_batches[z].real_answer_list = []
                    ok = query_batches[z].generate_real_answer_list(user_batches[z])

                    if ok:
                        query_num -= 1
                        query_list.query_num = query_num
                        if query_num == 0:
                            raise Exception("DP ZERO NUMBER OF QUERIES")


        elif args.algorithm_name == kHBS:
            aa = HBS(domain_list=domains_list, attr_type_list=attr_type_list,
                                               args=args, protocol=FOProtocol.ADAPTIVE,
                                               alpha1=0.7, alpha2=phi, default=False)

        elif args.algorithm_name == kPrivNud:
            if "adult" in DATASET or "ipums12b" in DATASET or "loan" in DATASET or "ipums" in DATASET or "bfive" in DATASET:
                args.domain_size = 64

            args.user_alpha = 0.8
            aa = PrivNud(args=args)

        elif kDPAE in args.algorithm_name:
            random_seed = 1
            random.seed(random_seed)
            np.random.seed(seed=random_seed)
            if args.split_ratio > 0:
                rn_array = np.random.choice(args.user_num-1, size=int(args.user_num * args.split_ratio), replace=False)
                phase_one_dataset = []
                phase_two_dataset = []
                for idx in range(args.user_num):
                    if idx in rn_array:
                        phase_one_dataset.append(user_record[idx])
                    else:
                        phase_two_dataset.append(user_record[idx])

                ds_name = generate_phase_one_csv(phase_one_dataset, args)
                ok = True
                while ok:

                    def chunkIt(seq, num):
                        avg = len(seq) / float(num)
                        out = []
                        last = 0.0

                        while last < len(seq):
                            out.append(seq[int(last):int(last + avg)])
                            last += avg

                        return out

                    user_batches = []
                    user_batches = chunkIt(phase_one_dataset, args.batch_size)

                    for z in range(args.batch_size):
                        query_batches[z].real_answer_list = []
                        ok = query_batches[z].generate_real_answer_list(user_batches[z])

                        if ok:
                            query_num -= 1
                            query_list.query_num = query_num
                            if query_num == 0:
                                raise Exception("DP ZERO NUMBER OF QUERIES")

                args.user_num = len(phase_two_dataset)
                aa = DPAE_ON_PRIVMDC(args, phase_one_dataset_path=ds_name, domain_list=domains_list,
                             attr_type_list=attr_type_list, selectivities=kSelectivities)

                ldp_records = phase_two_dataset


        elif args.algorithm_name == kPrivMDC:
            random_seed = 1
            random.seed(random_seed)
            np.random.seed(seed=random_seed)
            if args.split_ratio > 0:
                rn_array = np.random.choice(args.user_num-1, size=int(args.user_num * args.split_ratio), replace=False)
                phase_one_dataset = []
                phase_two_dataset = []
                for idx in range(args.user_num):
                    if idx in rn_array:
                        phase_one_dataset.append(user_record[idx])
                    else:
                        phase_two_dataset.append(user_record[idx])

                ds_name = generate_phase_one_csv(phase_one_dataset, args)


                ok = normal_query_list.generate_real_answer_list(user_record)
                args.user_num = len(phase_two_dataset)
                aa = PrivMDC(args, phase_one_dataset_path=ds_name, domain_list=domains_list,
                             attr_type_list=attr_type_list, selectivities=kSelectivities)
                ldp_records = phase_two_dataset

        elif args.algorithm_name in [kDP_flat, kDP_geometric]:
            random_seed = 1
            random.seed(random_seed)
            np.random.seed(seed=random_seed)
            if args.split_ratio > 0:
                rn_array = np.random.choice(args.user_num - 1, size=int(args.user_num * args.split_ratio),
                                            replace=False)
                phase_one_dataset = []

                for idx in range(args.user_num):
                    if idx in rn_array:
                        phase_one_dataset.append(user_record[idx])

                ok = True
                while ok:

                    def chunkIt(seq, num):
                        avg = len(seq) / float(num)
                        out = []
                        last = 0.0

                        while last < len(seq):
                            out.append(seq[int(last):int(last + avg)])
                            last += avg

                        return out

                    user_batches = []
                    user_batches = chunkIt(phase_one_dataset, args.batch_size)

                    for z in range(args.batch_size):
                        query_batches[z].real_answer_list = []
                        ok = query_batches[z].generate_real_answer_list(user_batches[z])

                        if ok:
                            query_num -= 1
                            query_list.query_num = query_num
                            if query_num == 0:
                                raise Exception("DP ZERO NUMBER OF QUERIES")

        elif args.algorithm_name == kB_HDG:
            if "adult" in DATASET or "ipums12b" in DATASET or "loan" in DATASET or "ipums" in DATASET or "bfive" in DATASET:
                args.domain_size = 64

            aa = BaselineHDG(args=args)

        allstart = time.time()

        def get_dp_answers(cp):

            random_seed = 1
            random.seed(random_seed)
            np.random.seed(seed=random_seed)

            dp_ans = []
            big_b = 0
            for qb in query_batches:
                for i in range(len(qb.real_answer_list)):

                    if args.algorithm_name in [kDP_geometric, kAdaHDP_geometric]:
                        # geometric budget

                        if not hasattr(get_dp_answers, "eps_rem"):
                            get_dp_answers.eps_rem = args.epsilon
                        big_b = args.beta * get_dp_answers.eps_rem
                        get_dp_answers.eps_rem -= big_b

                    # flat budget (existing behavior)
                    elif args.algorithm_name == kDP_flat:
                        big_b = args.epsilon / query_num

                    elif args.algorithm_name == kAdaHDP_flat or kAdaHDP_general in args.algorithm_name:
                        big_b = args.epsilon / cp

                    pb = big_b
                    if args.batch_size > 1:
                        dp_size = USER_NUM * args.split_ratio
                        dp_size_per_batch = dp_size / args.batch_size
                        pb = math.log(1 + (dp_size / dp_size_per_batch) * (math.exp(big_b) - 1))
                    dp_ans.append(((qb.real_answer_list[i] + np.random.laplace(loc=0, scale=1 / pb)) / int(
                        USER_NUM * (args.split_ratio / args.batch_size))) * USER_NUM)
                    # dp_ans.append(real_answer_list[i] + np.random.laplace(loc=0, scale=1 / pb))
            return dp_ans



        all_groups = None
        correlation_index = None
        per_query_error = []

        if (args.algorithm_name == kDPAE  or \
            args.algorithm_name == kPrivMDC or args.algorithm_name == kPrivNud or \
            args.algorithm_name == kB_HDG or args.algorithm_name == kFELIP or \
                args.algorithm_name == kAllLDP or args.algorithm_name == kAdaHDP_flat or \
                args.algorithm_name == kAdaHDP_geometric or kAdaHDP_general in args.algorithm_name):

            if args.algorithm_name == kDPAE :
                all_groups, correlation_index = aa.generate_attr_group()
            else:
                all_groups = aa.generate_attr_group()
            end = time.time()
            if kTimeCount:
                print("generate_attr_group: {}".format(end - allstart))

            if (args.algorithm_name == kPrivMDC or args.algorithm_name == kDPAE ):
                aa.calculate_grids_weights(query_list.query_list)

            start = time.time()
            aa.construct_grid_set()
            end = time.time()

            if kTimeCount:
                print("construct_grid_set: {}".format(end - start))

            start = time.time()
            shuffle(user_record)
            end = time.time()

            if kTimeCount:
                print("shuffle: {}".format(end - start))

            if (args.algorithm_name == kPrivMDC or args.algorithm_name == kDPAE):
                start = time.time()
                aa.define_user_mapping()
                end = time.time()
                if kTimeCount:
                    print("define_user_mapping: {}".format(end - start))

            start = time.time()
            aa.run_ldp(ldp_records)
            end = time.time()
            if kTimeCount:
                print("run_ldp: {}".format(end - start))

            if (args.kd and (args.algorithm_name == kPrivMDC or
                            args.algorithm_name == kDPAE)
                    and args.split_ratio > 0):
                start = time.time()
                aa.extract_grids()
                end = time.time()
                if kTimeCount:
                    print("extract_grids: {}".format(end - start))

            start = time.time()
            aa.get_consistent_grid_set()
            end = time.time()

            if kTimeCount:
                print("get_consistent_grid_set: {}".format(end - start))

            if args.algorithm_name == kFELIP or \
                    args.algorithm_name == kAllLDP or \
                    args.algorithm_name == kFELIP_default or \
                    args.algorithm_name == kFELIP_default_not_consistent or \
                    args.algorithm_name == kPrivMDC or \
                    args.algorithm_name == kDPAE or \
                    args.algorithm_name == kPrivNud or \
                    args.algorithm_name == kAdaHDP_flat or \
                    args.algorithm_name == kAdaHDP_geometric or kAdaHDP_general in args.algorithm_name:
                start = time.time()
                aa.get_wu_for_2_way_group()
                end = time.time()
                if kTimeCount:
                    print("get_wu_for_2_way_group: {}".format(end - start))

            if args.algorithm_name == kB_HDG:
                aa.get_weight_update_for_2_way_group()

            start = time.time()
            aa.answer_query_list(query_list.query_list)
            all_end = time.time()

            if kTimeCount:
                print("answer_query_list: {}".format(all_end - start))

            um = UM.UtilityMetric(args=args)
            if kAdaHDP_general in args.algorithm_name:

                dp_size = USER_NUM * args.split_ratio
                ldp_size = USER_NUM - dp_size

                plan_for = len(query_list.real_answer_list)

                cp_used = 0
                if args.algorithm_name == kAdaHDP_general_10:
                    cp_used = 0.1 * plan_for
                elif args.algorithm_name == kAdaHDP_general_20:
                    cp_used = 0.2 * plan_for
                elif args.algorithm_name == kAdaHDP_general_30:
                    cp_used = 0.3 * plan_for
                elif args.algorithm_name == kAdaHDP_general_40:
                    cp_used = 0.4 * plan_for
                elif args.algorithm_name == kAdaHDP_general_50:
                    cp_used = 0.5 * plan_for
                elif args.algorithm_name == kAdaHDP_general_60:
                    cp_used = 0.6 * plan_for
                elif args.algorithm_name == kAdaHDP_general_70:
                    cp_used = 0.7 * plan_for
                elif args.algorithm_name == kAdaHDP_general_80:
                    cp_used = 0.8 * plan_for
                elif args.algorithm_name == kAdaHDP_general_90:
                    cp_used = 0.9 * plan_for
                else:
                    raise Exception("Invalid general algo")

                per_query_error = um.MAE_ADA_CUSTOM_NORM_CUMULATIVE_PER_QUERY_ARRAY(real_list=query_list.real_answer_list,
                                                  ldp_est_list=aa.weighted_update_answer_list,
                                                  dp_blend_est=get_dp_answers(cp_used),
                                                  cp_used=cp_used)


            else:
                per_query_error = um.MAE_CUSTOM_NORM_CUMULATIVE_PER_QUERY_ARRAY(real_list=query_list.real_answer_list,
                                           est_list=aa.weighted_update_answer_list)

        elif args.algorithm_name in [kDP_flat, kDP_geometric]:
            um = UM.UtilityMetric(args=args)
            per_query_error = um.MAE_CUSTOM_NORM_CUMULATIVE_PER_QUERY_ARRAY(real_list=query_list.real_answer_list,
                                       est_list=get_dp_answers(len(query_list.real_answer_list)))



        mae_error = np.cumsum(per_query_error)
        for qi, cum_err in enumerate(mae_error, start=1):
            exp_log_list.append([
                cum_err,  # cumulative MAE up to query qi
                qi,  # query index
                args.algorithm_name,
                estimate_acc
            ])

    hy_mae_list.append(np.mean(error_repeat_hybrid))

    res = ExpResult([], ldp_mae_list, hy_mae_list, exp_dataframe=exp_log_list)
    return res


def generate_workload(args, g_user_records, g_domains_list, g_attr_types_list, queries_to_gen):

    random.seed()
    np.random.seed()



    query_list = GenQuery.QueryList(
        query_dimension=args.query_dimension,
        attr_num=args.attr_num,
        query_num=queries_to_gen,
        dimension_query_volume_list=kSelectivities,
        domains_list=g_domains_list,
        attr_types_list=g_attr_types_list,
        args=args)

    ok = True
    query_list.generate_query_list()
    while ok:
        ok = query_list.generate_real_answer_list(g_user_records)
        if ok:
            queries_to_gen -= 1
            query_list.query_num = queries_to_gen
            if queries_to_gen == 0:
                raise Exception("ZERO NUMBER OF QUERIES")


    txt_file_path = "../e_exp_output/queries/query_" + DATASET + "_wl=" + WORKLOAD + "_" + DATA_TYPE + ".txt"
    with open(txt_file_path, "w") as txt_fr_out:
        query_list.print_query_list(txt_fr_out)

    txt_file_path = "../e_exp_output/answers/answers_" + DATASET + "_lambda=" + str(args.query_dimension) + "_type=" + DATA_TYPE + ".txt"
    with open(txt_file_path, "w") as txt_fr_out:
        query_list.print_query_answers(txt_fr_out)

    np.random.shuffle(g_user_records)
    return query_list


if __name__ == '__main__':

    times_r = 20
    q_num = 50

    algo_l = [
        kAdaHDP_general_10,
        kAdaHDP_general_20,
        kAdaHDP_general_30,
        kAdaHDP_general_40,
        kAdaHDP_general_50,
        kAdaHDP_general_60,
        kAdaHDP_general_70,
        kAdaHDP_general_80,
        kAdaHDP_general_90,
        kAllLDP
    ]

    qnum_l = [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)
    qnum_l += [q_num] * len(algo_l)


    plot_args = para.generate_args()
    setup_args(args=plot_args)

    user_record, domains_list, attr_types_list = load_dataset(
        txt_dataset_path=TXT_DATASET_PATH
    )

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(
                sys_test,
                qnum,
                algo,
                times_r,
                user_record,
                domains_list,
                attr_types_list
            ): (algo, qnum)
            for algo, qnum in zip(algo_l, qnum_l)
        }

        for future in concurrent.futures.as_completed(futures):
            algo, qnum = futures[future]
            try:
                res = future.result()
                results.append(((algo, qnum), res.exp_dataframe))
                print(f"Algo: {algo} qnum: {qnum} done. MAE={np.mean(res.hy_maes):.4f}")
            except Exception as e:
                print(f"Algo: {algo} qnum: {qnum} failed with error: {e}")


    all_exp_data = []
    for (algo, qnum), exp_df in results:
        df_tmp = pd.DataFrame(
            exp_df,
            columns=["MAE", "qnum", "Algorithm", "EstimateAcc"]
        )
        all_exp_data.append(df_tmp)

    exp_dataframe = pd.concat(all_exp_data, ignore_index=True)
    exp_dataframe = exp_dataframe.rename(columns={"MAE": "Cumulative MAE"})
