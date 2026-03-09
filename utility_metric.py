import math
import numpy as np


class UtilityMetric:
    def __init__(self, args=None):
        self.args = args

    def var_oue_nd(self, ldp_size, rx_vec, l_vec, eps, nualpha):
        ee = math.exp(eps)
        sum_rl = 0
        for i in range(len(rx_vec)):
            sum_rl += rx_vec[i] * l_vec[i]

        prod_rl = rx_vec[0] * l_vec[0]
        for i in range(1, len(rx_vec)):
            prod_rl *= rx_vec[i] * l_vec[i]

        prod_l = l_vec[0]
        for i in range(1, len(rx_vec)):
            prod_l *= l_vec[i]

        return ((len(rx_vec) * nualpha * (sum_rl)) / (prod_l)) ** 2 + ((4 * prod_rl * ee) / (((ee - 1) ** 2) * ldp_size))

    def oue_var(self, ep, ldp_size, nualpha):
        return self.var_oue_nd(ldp_size, [0.9, 0.9, 0.9], [2, 2, 2], ep, nualpha)

    def CM_error(self, ep, dp_size):
        n = dp_size
        delta_q = (2 / n) * np.log((n + 1) / 2) + (n - 1) / n * np.log(n + 1 / n - 1)
        output_space_size = math.comb(self.args.attr_num - 1, self.args.bn_degree)
        log_output_size = np.log(100)
        expected_utility_loss = (2 * delta_q / ep) * log_output_size
        return expected_utility_loss

    def dp_sampling_var(self, ep, dp_size, batches):
        var = 0
        if batches > 1:
            dp_amp_eps = math.log(1 + batches * (math.exp(ep) - 1))
            if dp_amp_eps == 0:
                var = (2. / ((ep ** 2) * (dp_size ** 2)))
            else:
                p1 = (1 - ((ep ** 2) / (dp_amp_eps ** 2)))
                p2 = (2. / ((ep ** 2) * (dp_size ** 2)))
                p3 = (2. / ((dp_amp_eps ** 2) * ((dp_size / batches) ** 2)))
                sampling_var = p1 * p2
                var = (p1 * p2 + p3)
        else:
            var = (2. / ((ep ** 2) * (dp_size ** 2)))
        return var

    def find_cp_point(self, q_num, eps, ldp_size, dp_qa_eps, dp_size, batches):
        cp = q_num
        for i in range(1, q_num):
            vars_dp = self.dp_sampling_var(dp_qa_eps/i, dp_size, batches)
            oue_vars = self.oue_var(eps, ldp_size)
            if vars_dp > oue_vars:
                cp = i + self.args.bcp
                break
        return cp

    def opt_find_cp_point(self, q_num, eps, ldp_size, dp_qa_eps, dp_size, nualpha):
        a = (dp_size * dp_qa_eps)
        b = math.sqrt(self.oue_var(eps, ldp_size, nualpha) / 6)
        return min(int(a * b), q_num)

    def opt_find_geo_cp_point(self, q_num, eps, ldp_size, dp_qa_eps, dp_size, nualpha):
        var_ldp = self.oue_var(eps, ldp_size, nualpha)
        r = (1 - self.args.beta) ** -2

        c_p = int(np.clip(
            np.log(
                1 + (var_ldp * dp_size ** 2 * self.args.beta ** 2 * self.args.epsilon ** 2 / 2) * (r - 1)
            ) / np.log(r),
            1, q_num
        ))
        return c_p

    def find_optimum_cp(self, q_num, eps, ldp_size, dp_qa_eps, dp_size, batches):
        cp = self.find_cp_point(q_num, eps, ldp_size, dp_qa_eps, dp_size, batches)
        best_cost = np.inf
        best_b = cp
        for b in range(1, cp):
            dp_cost = b * self.dp_sampling_var(dp_qa_eps/b, dp_size, batches)
            ldp_cost = (q_num - b) * self.oue_var(eps, ldp_size)
            total_cost = dp_cost + ldp_cost
            if best_cost > total_cost:
                best_cost = total_cost
                best_b = b
        return best_b


    def find_optimal_batch_size(self, q_num, eps, ldp_size, dp_qa_eps, dp_size):
        best_bs = 2
        best_var = np.inf
        for i in range(1, 20):
            var = self.dp_sampling_var(dp_qa_eps / (q_num / i), dp_size, i)
            if var <= best_var:
                best_var = var
                best_bs = i
        print("best_bs: {}".format(best_bs))
        return best_bs

    def find_opt_cp_bs(self, q_num, eps, ldp_size, dp_qa_eps, dp_size):
        best_bs = self.find_optimal_batch_size(q_num, eps, ldp_size, dp_qa_eps, dp_size)
        best_q = self.find_optimum_cp(q_num, eps, ldp_size, dp_qa_eps, dp_size, best_bs)
        print("best_q: {}\nbest_bs: {}".format(best_q, best_bs))
        return best_q, best_bs

    def correlation_model_error(self, bn_degree, dp_size, epsilon, attr_num):
        candidate_set_size = math.comb(attr_num - 1, bn_degree)
        return math.log2(candidate_set_size) / ((epsilon/attr_num) * dp_size)

    def var_ldp_v2(self, ep, ldp_size, dp_size, cm_ep, nua=0.03):

        def cm_var(cm_ep, dp_size):
            def delta_q(user_n):
                term1 = (2 / user_n) * np.log((user_n + 1) / 2)
                term2 = ((user_n - 1) / user_n) * np.log((user_n + 1) / (user_n - 1))
                return term1 + term2

            return (2 / cm_ep) * delta_q(dp_size) * np.log(100)

        def var_oue_nd(ldp_size, rx_vec, l_vec, eps, nua=0.03):
            ee = math.exp(eps)
            sum_rl = sum(rx * l for rx, l in zip(rx_vec, l_vec))
            prod_rl = np.prod([rx * l for rx, l in zip(rx_vec, l_vec)])
            prod_l = np.prod(l_vec)

            return ((len(rx_vec) * nua * sum_rl) / prod_l) ** 2 + (
                    (4 * prod_rl * ee) / (((ee - 1) ** 2) * ldp_size)
            )

        return var_oue_nd(ldp_size, [0.9, 0.9, 0.9], [2, 2, 2], ep, nua) + cm_var(cm_ep, dp_size)

    def var_dp_v2(self, ep, dp_size):
        return (2. / ((ep ** 2) * (dp_size ** 2)))

    def find_cp_point_v2(self, q_num, eps, ldp_size, dp_qa_eps, dp_size, cm_ep):
        cp = q_num
        for i in range(1, q_num):
            vars_dp = self.var_dp_v2(dp_qa_eps / i, dp_size)
            oue_vars = self.var_ldp_v2(eps, ldp_size, dp_size, cm_ep)
            if vars_dp > oue_vars:
                cp = i
                break
        print("CP: {}".format(cp))
        return cp

    def find_optimum_cp_v2(self, q_num, eps, ldp_size, dp_qa_eps, dp_size, cm_ep):
        cp = self.find_cp_point_v2(q_num, eps, ldp_size, dp_qa_eps, dp_size, cm_ep)
        best_cost = np.inf
        best_q = cp
        for q in range(1, cp):
            dp_cost = q * self.var_dp_v2(dp_qa_eps / q, dp_size)
            ldp_cost = (q_num - q) * self.var_ldp_v2(eps, ldp_size, dp_size, cm_ep)
            total_cost = dp_cost + ldp_cost
            if best_cost > total_cost:
                best_cost = total_cost
                best_q = q
        print("best_q: {}".format(best_q))
        return best_q

    def MAE_CUSTOM(self, real_list, ldp_est_list, dp_blend_est, dp_est, N, batches, hybrid=True):
        assert len(real_list) == len(ldp_est_list)

        q_num = len(real_list)
        cp = self.find_blend_point(q_num, self.args.dp_e2, N, batches)
        print("ep: {} cp: {}".format(self.args.epsilon, cp))


        tans = 0
        for i in range(len(real_list)):
            if i >= cp:
                tans += (abs(ldp_est_list[i] - real_list[i]) * 1.0)
            else:
                tans += (abs(dp_blend_est[i] - real_list[i]) * 1.0)
        adaptive_ans = tans / len(real_list)

        dp_tans = 0
        for i in range(len(real_list)):
            dp_tans += (abs(dp_est[i] - real_list[i]) * 1.0)
        dp_ans = dp_tans / len(real_list)

        ldp_tans = 0
        for i in range(len(real_list)):
            ldp_tans += (abs(ldp_est_list[i] - real_list[i]) * 1.0)
        ldp_ans = ldp_tans / len(real_list)

        if hybrid:
            return adaptive_ans, ldp_ans, dp_ans
        if ldp_ans < dp_ans:
            return ldp_ans
        return dp_ans

    def MAE_CUSTOM_PER_QUERY_OPT(self, real_list, ldp_est_list, dp_blend_est, dp_est, optimal_cp, hybrid=True):
        assert len(real_list) == len(ldp_est_list)

        error_per_query_ldp = []
        error_per_query_adaptive = []
        print("ep: {} optimal_cp: {}".format(self.args.epsilon, optimal_cp))



        for i in range(len(real_list)):
            if i >= optimal_cp:
                error_per_query_adaptive.append((abs(ldp_est_list[i] - real_list[i]) * 1.0))
            else:
                error_per_query_adaptive.append((abs(dp_blend_est[i] - real_list[i]) * 1.0))


        for i in range(len(real_list)):
            error_per_query_ldp.append((abs(ldp_est_list[i] - real_list[i]) * 1.0))


        return error_per_query_adaptive, error_per_query_ldp

    def MAE_CUSTOM_PER_QUERY(self, real_list, ldp_est_list, dp_blend_est, dp_est, cp_used, ldp_size, dp_size, batches,
                             hybrid=True):
        assert len(real_list) == len(ldp_est_list)

        q_num = len(real_list)
        error_per_query_ldp = []
        error_per_query_adaptive = []

        for i in range(len(real_list)):
            if i >= cp_used:
                error_per_query_adaptive.append((abs(ldp_est_list[i] - real_list[i]) * 1.0))
            else:
                error_per_query_adaptive.append((abs(dp_blend_est[i] - real_list[i]) * 1.0))

        for i in range(len(real_list)):
            error_per_query_ldp.append((abs(ldp_est_list[i] - real_list[i]) * 1.0))

        return error_per_query_adaptive, error_per_query_ldp


    def MAE_CUSTOM_ACCUMULATED_PER_QUERY(self, real_list, ldp_est_list, dp_blend_est, cp_used):
        assert len(real_list) == len(ldp_est_list)

        error_per_query_ldp = []
        error_per_query_adaptive = []

        error_adaptive = 0
        for i in range(len(real_list)):
            if i >= cp_used:
                error_adaptive += (abs(ldp_est_list[i] - real_list[i]) * 1.0)
            else:
                error_adaptive += (abs(dp_blend_est[i] - real_list[i]) * 1.0)
            error_per_query_adaptive.append(error_adaptive)

        error_ldp = 0
        for i in range(len(real_list)):
            error_ldp += (abs(ldp_est_list[i] - real_list[i]) * 1.0)
            error_per_query_ldp.append(error_ldp)

        return error_per_query_adaptive, error_per_query_ldp


    def MAE_CUSTOM_ACCUMULATED_PER_QUERY(self, real_list, ldp_est_list, dp_blend_est, cp_used):
        assert len(real_list) == len(ldp_est_list)

        error_per_query_ldp = []
        error_per_query_adaptive = []

        error_adaptive = 0
        for i in range(len(real_list)):
            if i >= cp_used:
                error_adaptive += (abs(ldp_est_list[i] - real_list[i]) * 1.0)
            else:
                error_adaptive += (abs(dp_blend_est[i] - real_list[i]) * 1.0)
            error_per_query_adaptive.append(error_adaptive)

        error_ldp = 0
        for i in range(len(real_list)):
            error_ldp += (abs(ldp_est_list[i] - real_list[i]) * 1.0)
            error_per_query_ldp.append(error_ldp)

        return error_per_query_adaptive, error_per_query_ldp

    def DEFAULT_MAE(self, real_list, est_list, population):
        assert len(real_list) == len(est_list)
        tans = 0
        for i in range(len(real_list)):
            tans += (abs(est_list[i] - real_list[i]) * 1.0 / population)
        ans = tans / len(real_list)
        return ans

    def MAE_CUSTOM_DEFAULT(self, real_list, ldp_est_list, dp_blend_est, cp_used, population):
        assert len(real_list) == len(ldp_est_list)

        error_adaptive = 0

        for i in range(len(real_list)):
            if i >= cp_used:
                error_adaptive += (abs(ldp_est_list[i] - real_list[i]) * 1.0 / population)
            else:
                error_adaptive += (abs(dp_blend_est[i] - real_list[i]) * 1.0 / population)

        return error_adaptive / len(real_list)

    def MAE_ADA_CUSTOM_NORM_CUMULATIVE_PER_QUERY(self, real_list, ldp_est_list, dp_blend_est, cp_used):
        assert len(real_list) == len(ldp_est_list)
        assert len(real_list) == len(dp_blend_est)

        n = len(real_list)
        error_per_query_adaptive = 0.0

        for i in range(n):
            if i >= cp_used:
                est = ldp_est_list[i]
            else:
                est = dp_blend_est[i]

            error_per_query_adaptive += abs(est - real_list[i]) / max(1.0, real_list[i])

        return error_per_query_adaptive / n

    def MAE_CUSTOM_NORM_CUMULATIVE_PER_QUERY(self, real_list, est_list):
        assert len(real_list) == len(est_list)

        n = len(real_list)
        nce = 0.0

        for real, est in zip(real_list, est_list):
            nce += abs(real - est) / max(1.0, real)

        return nce / n


    def MAE_ADA_CUSTOM_NORM_CUMULATIVE_PER_QUERY_ARRAY(self, real_list, ldp_est_list, dp_blend_est, cp_used):
        assert len(real_list) == len(ldp_est_list)
        assert len(real_list) == len(dp_blend_est)

        n = len(real_list)
        error_per_query_adaptive = np.zeros(len(real_list))

        for i in range(n):
            if i > cp_used:
                est = ldp_est_list[i]
            else:
                est = dp_blend_est[i]

            error_per_query_adaptive[i] = (abs(est - real_list[i]) / max(1.0, real_list[i]))

        return error_per_query_adaptive

    def MAE_CUSTOM_NORM_CUMULATIVE_PER_QUERY_ARRAY(self, real_list, est_list):
        assert len(real_list) == len(est_list)

        n = len(real_list)
        nce = np.zeros(len(real_list))

        for i in range(n):
            real = real_list[i]
            est = est_list[i]
            nce[i] = abs(real - est) / max(1.0, real)

        return nce


    def RAW_ERROR(self, real_list, ldp_est_list, dp_est, N, n, hybrid=True):
        assert len(real_list) == len(ldp_est_list)
        tans = 0
        hybrid_ans = 0

        var_dp = self.sampling_var(self.args.dp_e2 / len(real_list), n, N)
        var_ldp = self.oue_var(self.args.epsilon, n, N)
        dp_w = 1-(var_dp / (var_dp+var_ldp))
        ldp_w = 1 - (var_ldp / (var_dp+var_ldp))
        cp = self.find_blend_point(len(real_list), self.args.dp_e2, n, N)
        dp_w = 1.0
        ldp_w = 0
        for i in range(len(real_list)):
            tans += real_list[i]
        hybrid_ans = tans / len(real_list)

        dp_tans = 0
        for i in range(len(real_list)):
            dp_tans += dp_est[i]
        dp_ans = dp_tans / len(real_list)

        ldp_tans = 0
        for i in range(len(real_list)):
            ldp_tans += ldp_est_list[i]
        ldp_ans = ldp_tans / len(real_list)

        if hybrid:
            return hybrid_ans, ldp_ans, dp_ans
        if ldp_ans < dp_ans:
            return ldp_ans
        return dp_ans


    def RAW_ERROR_2(self, real_list, ldp_est_list, dp_est, N, n, hybrid=True):
        assert len(real_list) == len(ldp_est_list)
        tans = 0
        hybrid_ans = 0

        var_dp = self.sampling_var(self.args.dp_e2 / len(real_list), n, N)
        var_ldp = self.oue_var(self.args.epsilon, n, N)
        dp_w = 1-(var_dp / (var_dp+var_ldp))
        ldp_w = 1 - (var_ldp / (var_dp+var_ldp))
        cp = self.find_blend_point(len(real_list), self.args.dp_e2, n, N)
        dp_w = 1.0
        ldp_w = 0
        for i in range(len(real_list)):
            tans += real_list[i]
        hybrid_ans = real_list

        dp_tans = 0
        for i in range(len(real_list)):
            dp_tans += dp_est[i]
        dp_ans = dp_est

        ldp_tans = 0
        for i in range(len(real_list)):
            ldp_tans += ldp_est_list[i]
        ldp_ans = ldp_est_list

        if hybrid:
            return hybrid_ans, ldp_ans, dp_ans
        if ldp_ans < dp_ans:
            return ldp_ans
        return dp_ans

    def RAW_ERROR_2_AVG(self, real_list, ldp_est_list, dp_est, N, n, hybrid=True):
        assert len(real_list) == len(ldp_est_list)
        tans = 0
        hybrid_ans = 0

        var_dp = self.sampling_var(self.args.dp_e2 / len(real_list), n, N)
        var_ldp = self.oue_var(self.args.epsilon, n, N)
        dp_w = 1-(var_dp / (var_dp+var_ldp))
        ldp_w = 1 - (var_ldp / (var_dp+var_ldp))
        cp = self.find_blend_point(len(real_list), self.args.dp_e2, n, N)
        dp_w = 1.0
        ldp_w = 0
        for i in range(len(real_list)):
            tans += real_list[i]
        hybrid_ans = tans / len(real_list)

        dp_tans = 0
        for i in range(len(real_list)):
            dp_tans += dp_est[i]
        dp_ans = dp_tans / len(real_list)

        ldp_tans = 0
        for i in range(len(real_list)):
            ldp_tans += ldp_est_list[i]
        ldp_ans = ldp_tans / len(real_list)

        if hybrid:
            return hybrid_ans, ldp_ans, dp_ans
        if ldp_ans < dp_ans:
            return ldp_ans
        return dp_ans

    def MAE_Personalized(self, real_list, ldp_est_list, w_ldp, converted_dp_est, w_dp_converted, hybrid=False):
        assert len(real_list) == len(ldp_est_list)
        tans = 0
        hybrid_ans = 0
        for i in range(len(real_list)):
            tans += (abs((w_ldp*ldp_est_list[i] + w_dp_converted*converted_dp_est[i]) - real_list[i]) * 1.0 / self.args.user_num)
        hybrid_ans = tans / len(real_list)

        dp_tans = 0
        for i in range(len(real_list)):
            dp_tans += (abs(converted_dp_est[i] - real_list[i]) * 1.0 / self.args.user_num)
        dp_ans = dp_tans / len(real_list)

        ldp_tans = 0
        for i in range(len(real_list)):
            ldp_tans += (abs(ldp_est_list[i] - real_list[i]) * 1.0 / self.args.user_num)
        ldp_ans = ldp_tans / len(real_list)

        if hybrid:
            return hybrid_ans, ldp_ans, dp_ans
        if ldp_ans < dp_ans:
            return ldp_ans
        return dp_ans


    def MSE(self, real_list, est_list):
        assert len(real_list) == len(est_list)
        tans = 0
        for i in range(len(real_list)):
            tans += (((est_list[i] - real_list[i])**2) / self.args.user_num)
        ans = tans / len(real_list)
        return ans

    def MSE(self, real_list, ldp_est_list, dp_est):
        assert len(real_list) == len(ldp_est_list)
        tans = 0
        for i in range(len(real_list)):
            tans += (((((ldp_est_list[i] + dp_est[i]) / 2) - real_list[i])**2) / self.args.user_num)
        ans = tans / len(real_list)
        return ans